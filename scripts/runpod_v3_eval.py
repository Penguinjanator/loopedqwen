#!/usr/bin/env python3
"""Run HumanEval+ Direct, HumanEval+ Think, and optional AIME 2024 (T=1,2,3)
evaluation for a v3 checkpoint on a RunPod 80GB GPU pod (either newly provisioned
or attached to an existing eval pod), copying JSONL results back locally and
unconditionally terminating the pod via dual pod-side + local kill-switches.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runpod_lifecycle import RUN_TAG, LIMIT_NOTE, JobWatch, PodGuard, exit_trap, pod_cutoff
from runpod_v3_smoke import (
    read_gh_token,
    read_hf_token,
    read_runpod_key,
    ssh_run,
    wait_for_ssh,
)
from runpod_v3_train import create_train_pod, pod_is_alive


def scp_to(host: str, port: int, src: str, dst: str) -> int:
    return subprocess.call([
        "scp",
        "-4",
        "-i", str(Path.home() / ".ssh/id_ed25519"),
        "-P", str(port),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        src,
        f"root@{host}:{dst}",
    ])


def scp_from(host: str, port: int, src: str, dst: str) -> int:
    return subprocess.call([
        "scp",
        "-r",
        "-i", str(Path.home() / ".ssh/id_ed25519"),
        "-P", str(port),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        f"root@{host}:{src}",
        dst,
    ])


# Runs at the start of a new eval on an attached pod, once its own exit trap is set. The earlier
# run is killed with SIGKILL, or its exit trap would terminate the pod; only the eval itself gets
# SIGTERM and 20 s, so that the JSONL it writes stays whole. The .taken_over file tells the launcher of
# the earlier run, if it still watches, not to terminate the pod.
STOP_EARLIER_RUN = r"""
mine=$(ps -o pgid= -p $$ | tr -d ' ')
for old in $(pgrep -f '^(timeout .* )?bash /workspace/run_eval' || true); do
  group=$(ps -o pgid= -p "$old" | tr -d ' ' || true)
  if [ -z "$group" ] || [ "$group" = "$mine" ]; then continue; fi
  old_job=$(ps -o args= -p "$old" | sed -n 's|.*/run_\(eval[a-z0-9_]*\)[.]sh.*|\1|p' || true)
  [ -z "$old_job" ] || touch "/workspace/$old_job.taken_over"
  for p in $(pgrep -g "$group" || true); do
    case "$(ps -o args= -p "$p" || true)" in
      *eval_public_coding.py*) kill -TERM "$p" 2>/dev/null || true ;;
      *) kill -KILL "$p" 2>/dev/null || true ;;
    esac
  done
done
for _ in $(seq 20); do
  pgrep -f '^[^ ]*python[^ ]* .*eval_public_coding[.]py' >/dev/null || break
  sleep 1
done
# The pattern must not match the ssh shell that launches this script: it has the whole text in its arguments.
pkill -KILL -f '^[^ ]*python[^ ]* .*eval_public_coding[.]py' || true
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-repo", default="sliderforthewin/loopedqwen-v3-staging")
    ap.add_argument("--ckpt-hf-prefix", default="v3_runs/stage1a_2k")
    ap.add_argument("--ckpt-name", default="ckpt_600")
    ap.add_argument("--passes", default="1,2")
    ap.add_argument("--include-aime", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-mins", type=int, default=90, help="Time limit of the evals on the pod. " + LIMIT_NOTE)
    ap.add_argument("--local-out", default="runs/v3_bugopt/eval_stage1a_600")
    ap.add_argument("--attach-pod-id", default=None)
    ap.add_argument("--attach-host", default=None)
    ap.add_argument("--attach-port", type=int, default=0)
    args = ap.parse_args()

    api_key = read_runpod_key()
    hf_token = read_hf_token()
    gh_token = read_gh_token()
    ssh_pub = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip()

    candidates = [
        ("NVIDIA A100-SXM4-80GB", "COMMUNITY"),
        ("NVIDIA A100 80GB PCIe", "COMMUNITY"),
        ("NVIDIA H100 80GB HBM3", "COMMUNITY"),
        ("NVIDIA A100-SXM4-80GB", "ALL"),
        ("NVIDIA H100 80GB HBM3", "ALL"),
    ]

    pod_id = args.attach_pod_id
    host = args.attach_host or ""
    port = int(args.attach_port or 0)
    rc = 1
    local_out = Path(args.local_out)
    local_out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pods = PodGuard(api_key)
    job = f"eval_{RUN_TAG}"  # own file names, so that nothing of an earlier run on the pod is read
    launched = False

    try:
        if not pod_id:
            for gpu_type, cloud_type in candidates:
                try:
                    cand_id = create_train_pod(
                        api_key,
                        gpu_type=gpu_type,
                        image="jasontitus/loopedqwen-v3:cu128",
                        cloud_type=cloud_type,
                        hf_token=hf_token,
                        gh_token=gh_token,
                        ssh_pub=ssh_pub,
                    )
                except RuntimeError as exc:
                    if "SUPPLY_CONSTRAINT" in str(exc):
                        print(f"[eval] Supply constraint on {gpu_type} ({cloud_type}), trying next...", flush=True)
                        continue
                    raise

                pods.add(cand_id)
                print(f"[eval] Probing MLX-CUDA on {cand_id} ({gpu_type}, {cloud_type})...", flush=True)
                try:
                    cand_host, cand_port = wait_for_ssh(api_key, cand_id, timeout_s=300)
                    ok = False
                    for _ in range(15):
                        if ssh_run(
                            cand_host,
                            cand_port,
                            pod_cutoff() + "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
                            "python3 -c 'import mlx.core as mx; assert mx.cuda.is_available(); print(\"MLX_CUDA_OK\", mx.__version__)'",
                            timeout_s=45,
                        ) == 0:
                            ok = True
                            break
                        time.sleep(5)
                    if ok:
                        pod_id, host, port = cand_id, cand_host, cand_port
                        break
                    pods.terminate(cand_id)
                except Exception as exc:
                    print(f"[eval] Preflight failed on {cand_id}: {exc}", flush=True)
                    pods.terminate(cand_id)

            if not pod_id:
                raise RuntimeError("No healthy 80GB GPU available for eval")
            pods.tidy(pod_id)

            prep_cmd = """set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi
REPO_URL="https://x-access-token:${GITHUB_TOKEN}@github.com/jasontitus/loopedqwen.git"
rm -rf /workspace/loopedqwen
git clone --branch feat/v3-bugopt --single-branch "$REPO_URL" /workspace/loopedqwen
mkdir -p /workspace/loopedqwen/data/public_benchmarks /workspace/loopedqwen/runs/v3_bugopt/eval_ckpt /workspace/loopedqwen/runs/v3_bugopt/eval_out
"""
            assert ssh_run(host, port, prep_cmd, timeout_s=120) == 0
            assert scp_to(
                host,
                port,
                "data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet",
                "/workspace/loopedqwen/data/public_benchmarks/test-00000-of-00001-5973903632b82d40.parquet",
            ) == 0
            if args.include_aime and Path("/tmp/aime_2024.parquet").exists():
                assert scp_to(host, port, "/tmp/aime_2024.parquet", "/workspace/loopedqwen/data/aime.parquet") == 0
        else:
            print(f"[eval] Attaching to existing eval pod {pod_id} ({host}:{port}); the new run stops any earlier one and resumes its JSONL...", flush=True)

        aime_block = ""
        if args.include_aime:
            aime_block = f"""
echo "================ AIME 2024 (n=30, passes=1,2,3, 4k cap, medium) ================"
python3 -u scripts/eval_public_coding.py \\
  --model Qwen/Qwen3.8-27B \\
  --checkpoint runs/v3_bugopt/eval_ckpt/{args.ckpt_name}.safetensors \\
  --benchmarks aime --n-aime 30 --passes 1,2,3 \\
  --thinking --effort medium \\
  --batch-size {args.batch_size} --block-size 30 \\
  --out runs/v3_bugopt/eval_out/aime_2024
"""

        max_secs = args.max_mins * 60
        end_of_job = exit_trap(
            job,
            max_secs=max_secs,
            label="eval-pod",
            hf_repo=args.hf_repo,
            uploads=[("runs/v3_bugopt/eval_out", f"v3_runs/eval_{args.ckpt_name}", "**/*.jsonl")],
            log_dest=f"v3_runs/eval_{args.ckpt_name}/eval_pod.log",
        )
        remote_script = f"""#!/usr/bin/env bash
set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
export HF_HUB_ENABLE_HF_TRANSFER=1
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi

{end_of_job}
{STOP_EARLIER_RUN if args.attach_pod_id else ""}
cd /workspace/loopedqwen
if [ ! -f runs/v3_bugopt/eval_ckpt/{args.ckpt_name}.safetensors ]; then
  python3 -c "
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download('Qwen/Qwen3.8-27B')
for ext in ('.safetensors', '.json'):
    hf_hub_download(repo_id='{args.hf_repo}', filename='{args.ckpt_hf_prefix}/{args.ckpt_name}' + ext, local_dir='runs/v3_bugopt/eval_ckpt')
"
  mv runs/v3_bugopt/eval_ckpt/{args.ckpt_hf_prefix}/* runs/v3_bugopt/eval_ckpt/
fi

echo "================ HUMANEVAL+ DIRECT (n=164, passes={args.passes}) ================"
python3 -u scripts/eval_public_coding.py \\
  --model Qwen/Qwen3.8-27B \\
  --checkpoint runs/v3_bugopt/eval_ckpt/{args.ckpt_name}.safetensors \\
  --benchmarks humaneval_plus --passes {args.passes} \\
  --batch-size {args.batch_size} --block-size 32 \\
  --out runs/v3_bugopt/eval_out/he_direct

echo "================ HUMANEVAL+ THINK (n=164, passes={args.passes}, medium) ================"
python3 -u scripts/eval_public_coding.py \\
  --model Qwen/Qwen3.8-27B \\
  --checkpoint runs/v3_bugopt/eval_ckpt/{args.ckpt_name}.safetensors \\
  --benchmarks humaneval_plus --passes {args.passes} \\
  --thinking --effort medium \\
  --batch-size {args.batch_size} --block-size 32 \\
  --out runs/v3_bugopt/eval_out/he_think
{aime_block}
echo "================ ALL EVALS COMPLETE ================"
"""
        wrapper = (
            f"cat <<'EOF_V3_EVAL' > /workspace/run_{job}.sh\n{remote_script}\nEOF_V3_EVAL\n"
            f"chmod +x /workspace/run_{job}.sh\n"
            f"nohup timeout --signal=TERM {max_secs} bash /workspace/run_{job}.sh > /workspace/{job}.log 2>&1 < /dev/null &\n"
            f"sleep 2 && ps aux | grep run_{job}.sh | grep -v grep\n"
        )
        assert ssh_run(host, port, wrapper, timeout_s=60) == 0, f"Failed to launch run_{job}.sh"
        launched = True
        pods.add(pod_id)  # an attached pod is ours to terminate only from here on
        print(f"[eval] Detached eval suite started on pod {pod_id} (dual kill-switch, cap={args.max_mins}m). Polling every 60s...", flush=True)

        watch = JobWatch(pods, pod_id, host, port, job=job, max_secs=max_secs)
        for _ in watch.polls(60):
            if not pod_is_alive(api_key, pod_id):
                print(f"[eval-poll {(time.time()-t0)/60:.1f}m] Pod {pod_id} no longer exists.", flush=True)
                rc = watch.gone()
                break
            try:
                out = subprocess.check_output(
                    [
                        "ssh",
                        "-i", str(Path.home() / ".ssh/id_ed25519"),
                        "-p", str(port),
                        "-o", "StrictHostKeyChecking=no",
                        "-o", "UserKnownHostsFile=/dev/null",
                        "-o", "ConnectTimeout=15",
                        f"root@{host}",
                        watch.command + f"tail -n 8 /workspace/{job}.log 2>/dev/null || true",
                    ],
                    text=True,
                    timeout=30,
                )
            except Exception as exc:
                print(f"[eval-poll {(time.time()-t0)/60:.1f}m] Transient SSH error ({exc}); retrying...", flush=True)
                continue
            lines = [ln for ln in out.splitlines() if ln.strip()]
            done_rc = watch.read(out)
            tail = " | ".join(ln for ln in lines if not ln.startswith(("DONE:", "UPLOAD_FAILED:", "TAKEN_OVER:")))[-280:]
            print(f"[eval-poll {(time.time()-t0)/60:.1f}m] {tail}", flush=True)
            if done_rc is not None:
                rc = done_rc
                break
    finally:
        pods.close()
        if args.attach_pod_id and not launched:
            print(
                f"[CRITICAL] The new eval did not start on pod {pod_id}, which holds earlier results. "
                "It was not terminated: if nothing runs on it, it is still running and billing until you do.",
                flush=True,
            )

    # Pull all eval JSONLs & log from HF AFTER pod termination
    subprocess.call([
        sys.executable, "-c",
        f"from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id='{args.hf_repo}', allow_patterns=['v3_runs/eval_{args.ckpt_name}/*'], local_dir='{local_out}')"
    ])
    sys.exit(pods.exit_code(rc))


if __name__ == "__main__":
    main()
