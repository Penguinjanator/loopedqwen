"""Shared pod life cycle for the RunPod launchers: no pod is billed unnoticed, no result is lost."""
from __future__ import annotations

import contextlib
import itertools
import json
import re
import secrets
import signal
import sys
import time

from runpod_v3_smoke import RunPodUnreachable, gql, terminate_pod

# Every pod this process creates carries this tag in its name, so it can be found again
# even when RunPod's reply with the pod id never arrived.
RUN_TAG = "r" + secrets.token_hex(4)
_serial = itertools.count(1)
_unconfirmed: set[str] = set()  # names of pods that RunPod may still be creating


class PodCreateUnknown(Exception):
    """A pod may have been created, but RunPod could not be asked. Not a RuntimeError on
    purpose: the launchers treat that as "no capacity" and would go on to create another."""


def base_pod_name(name: str) -> str:
    """The name a pod was asked for, without the per-pod suffix added by create_pod_once()."""
    return re.sub(r"-r[0-9a-f]{8}-\d+$", "", name)


def list_pods(api_key: str) -> list[dict]:
    query = "query { myself { pods { id name desiredStatus imageName costPerHr } } }"
    pods = gql(api_key, query)["myself"]["pods"] or []
    return [p for p in pods if p.get("desiredStatus") != "TERMINATED"]


def create_pod_once(api_key: str, mutation: str, variables: dict) -> dict:
    """Send podFindAndDeployOnDemand so that a lost reply never leaves an unknown pod.

    The pod gets a unique name. When the reply is lost, that name is looked up before the
    request is sent again: a pod that exists is adopted, and any double is terminated.
    """
    name = f"{variables['input']['name']}-{RUN_TAG}-{next(_serial)}"
    variables = {**variables, "input": {**variables["input"], "name": name}}
    error: Exception | None = None
    _unconfirmed.add(name)
    for _ in range(3):
        try:
            pod = gql(api_key, mutation, variables, attempts=1)["podFindAndDeployOnDemand"]
            _unconfirmed.discard(name)
            return pod
        except RunPodUnreachable as exc:
            error = exc
        except RuntimeError:
            _unconfirmed.discard(name)
            raise
        print(f"[runpod] No usable reply to the creation of {name} ({error}); looking for the pod...", flush=True)
        for wait in (2, 10, 20):
            time.sleep(wait)
            try:
                found = [p for p in list_pods(api_key) if p.get("name") == name]
            except Exception as exc:
                raise PodCreateUnknown(
                    f"[CRITICAL] Pod {name} may be running and billing: RunPod did not confirm its creation "
                    f"and cannot be reached now ({exc}). Check https://console.runpod.io/pods"
                ) from exc
            if found:
                for double in found[1:]:
                    terminate_pod(api_key, double["id"])
                print(f"[runpod] Found {name} as pod {found[0]['id']}; using it.", flush=True)
                _unconfirmed.discard(name)
                return found[0]
    _unconfirmed.discard(name)
    raise RuntimeError(f"RunPod did not create {name}: {error}")


class _LastingOutput:
    """A sys.stdout whose reader may disappear: after Ctrl-C in `launcher | tee log`, or in a closed
    terminal, print() would raise before the pod is terminated."""

    def __init__(self, stream) -> None:
        self._stream = stream

    def write(self, text: str) -> int:
        with contextlib.suppress(OSError, ValueError):
            self._stream.write(text)
        return len(text)

    def flush(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            self._stream.flush()

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


class PodGuard:
    """Knows every pod a launcher created, from the moment of creation.

    A pod leaves the guard only when RunPod confirmed that it is gone. close() belongs in the
    launcher's outer `finally:` and terminates whatever is left, also after Ctrl-C.

    SIGTERM and SIGHUP (a closed terminal) end the launcher through that `finally:` too, but leave
    a pod alone whose job is running: it terminates itself. Under nohup SIGHUP stays ignored.
    """

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.pods: list[str] = []
        self.held: dict[str, str] = {}  # pods that are left alone on purpose, and why
        self.running: dict[str, str] = {}  # pods with a job, and what it does without this launcher
        self.handed_over: set[str] = set()  # pods that another launcher looks after now
        self._stopped_by = ""
        self._warned = False
        self._handlers: dict[int, object] = {}
        if not isinstance(sys.stdout, _LastingOutput):
            sys.stdout = _LastingOutput(sys.stdout)
        for signum in (signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(signum) == signal.SIG_DFL:
                self._handle(signum, self._stop)

    def _handle(self, signum: int, handler) -> None:
        with contextlib.suppress(ValueError):  # not in the main thread
            old = signal.signal(signum, handler)
            self._handlers.setdefault(signum, old)

    def _stop(self, signum: int, _frame) -> None:
        for each in (signal.SIGTERM, signal.SIGHUP):  # a closed terminal sends SIGHUP more than once
            self._handle(each, signal.SIG_IGN)
        self._stopped_by = signal.Signals(signum).name
        raise SystemExit(128 + signum)

    def _ctrl_c_while_closing(self, _signum: int, _frame) -> None:
        if self._warned:
            raise KeyboardInterrupt
        self._warned = True
        print("[runpod] Still terminating pods. Ctrl-C again gives up, and they go on billing.", flush=True)

    def add(self, pod_id: str) -> None:
        if pod_id not in self.pods:
            self.pods.append(pod_id)

    def forget(self, pod_id: str) -> None:
        self.running.pop(pod_id, None)
        if pod_id in self.pods:
            self.pods.remove(pod_id)

    def hand_over(self, pod_id: str) -> None:
        """Never touch this pod again: another launcher has attached to it."""
        self.release(pod_id)
        self.forget(pod_id)
        self.handed_over.add(pod_id)

    def hold(self, pod_id: str, why: str) -> None:
        """Leave a pod that terminates itself later alone, also in close(), and say why."""
        print(why, flush=True)
        self.held[pod_id] = why

    def release(self, pod_id: str) -> None:
        self.held.pop(pod_id, None)

    def terminate(self, pod_id: str) -> bool:
        """Terminate a pod; a failure is reported and tried again by tidy() and close()."""
        if self.running.pop(pod_id, None):
            print(f"[WARNING] The job on pod {pod_id} was still running: what it had not saved yet is lost.", flush=True)
        try:
            terminate_pod(self.api_key, pod_id)
        except Exception as exc:
            print(f"[CRITICAL] Could not terminate pod {pod_id} yet, it is still billing: {exc}", flush=True)
            return False
        self.forget(pod_id)
        return True

    def _add_strays(self) -> None:
        """Pick up pods of this run whose id never reached the launcher."""
        for pod in list_pods(self.api_key):
            if f"-{RUN_TAG}-" in (pod.get("name") or "") and pod["id"] not in self.handed_over:
                self.add(pod["id"])
                _unconfirmed.discard(pod["name"])

    def tidy(self, *in_use: str) -> None:
        """Terminate every pod of this run except those in use."""
        try:
            self._add_strays()
        except Exception as exc:
            print(f"[runpod] Could not list pods ({exc}); will look again at the end.", flush=True)
        for pod_id in [p for p in self.pods if p not in in_use and p not in self.held]:
            self.terminate(pod_id)

    def close(self) -> None:
        """Terminate every pod of this run that is not on hold, check that they are gone, and
        say so if one is not."""
        self._handle(signal.SIGINT, self._ctrl_c_while_closing)
        for signum in (signal.SIGTERM, signal.SIGHUP):
            self._handle(signum, signal.SIG_IGN)
        if self._stopped_by:
            for pod_id, job in self.running.items():
                if pod_id in self.held:
                    continue
                self.hold(
                    pod_id,
                    f"[WARNING] This launcher was stopped by {self._stopped_by}, but pod {pod_id} goes on and is "
                    f"billing. {job} To stop it now: https://console.runpod.io/pods",
                )
        try:
            # A creation that was cut off may take RunPod a while yet: look for that pod longer.
            for wait in (4, 10, 20) if _unconfirmed else (4, 4, 4):
                for pod_id in [p for p in self.pods if p not in self.held]:
                    self.terminate(pod_id)
                time.sleep(wait)
                try:
                    self._add_strays()
                except Exception as exc:
                    print(f"[CRITICAL] Could not check that no pod of this run is left: {exc}", flush=True)
                    continue
                if not _unconfirmed and all(p in self.held for p in self.pods):
                    break
            else:  # what the last look has found
                for pod_id in [p for p in self.pods if p not in self.held]:
                    self.terminate(pod_id)
            for name in sorted(_unconfirmed):
                print(f"[runpod] The creation of {name} was cut off, and no such pod has appeared so far.", flush=True)
            _unconfirmed.clear()
        finally:
            self.report()
            while self._handlers:
                signal.signal(*self._handlers.popitem())

    def report(self) -> None:
        for pod_id in self.pods:
            if pod_id in self.held:
                print(self.held[pod_id], flush=True)
                continue
            print(
                f"[CRITICAL] Pod {pod_id} is STILL RUNNING AND BILLING. "
                "Terminate it by hand: https://console.runpod.io/pods",
                flush=True,
            )

    def exit_code(self, rc: int) -> int:
        """Call last: repeats the warning below all other output and never reports success over it."""
        self.report()
        return (rc or 5) if self.pods else rc


# ---------------------------------------------------------------------------
# The end of a job on the pod: upload, then the done marker, then termination.
# ---------------------------------------------------------------------------

UPLOAD_SECS = 45 * 60  # time for the first upload attempts after the job has ended
HOLD_SECS = 2 * 3600  # how long a pod whose upload failed is kept, still retrying
READ_SECS = 180  # how long the pod waits so that the launcher can read the exit code
# For the --help of the time limits; no percent signs (argparse).
LIMIT_NOTE = (
    f"This limits the job, not the bill: saving the results can add up to {UPLOAD_SECS // 60} minutes, and "
    f"{HOLD_SECS // 3600} more hours if they cannot be uploaded (the launcher says so)"
)
SLACK_SECS = 900  # includes the time the pod gives a job that ignores its time limit

RC_NOT_SAVED = 4  # the job ended well, but its results could not be uploaded
RC_UNKNOWN = 3  # the pod was gone before its exit code could be read
RC_TAKEN_OVER = 6  # another launcher has attached to the pod and stopped this job

_TERMINATE = r"""
lq_terminate() {
  local pause=15
  until @PYTHON@ - <<'LQ_TERMINATE_PY'
import json, os, urllib.request
query = 'mutation($id: String!) { podTerminate(input: {podId: $id}) }'
req = urllib.request.Request(
    'https://api.runpod.io/graphql?api_key=' + os.environ['RUNPOD_API_KEY'],
    data=json.dumps({'query': query, 'variables': {'id': os.environ['RUNPOD_POD_ID']}}).encode(),
    headers={'Content-Type': 'application/json', 'User-Agent': 'loopedqwen-self-terminate'},
)
reply = json.loads(urllib.request.urlopen(req, timeout=20).read())
if reply.get('errors'):
    raise SystemExit(f"[pod] self-terminate refused: {reply['errors']}")
LQ_TERMINATE_PY
  do
    echo "CRITICAL: pod ${RUNPOD_POD_ID:-unknown} could not terminate itself and is STILL BILLING. Next try in $pause s."
    sleep $pause
    [ $pause -ge 300 ] || pause=$(( pause * 2 ))
  done
}
"""

# Needs a bash function self_terminate that ends with lq_terminate. The script is started by
# `timeout`, which sends one SIGTERM at the time limit: bash acts on it only when its current child
# has ended, and a bash that is killed (out of memory) runs no exit trap at all.
_KILL_SWITCH = _TERMINATE + r"""
lq_watchdog() {  # $1: the shell that runs the job
  set +eu
  trap '' TERM INT
  local limit=$(( $(date +%s) + @MAX_SECS@ + 300 )) p
  while kill -0 $1 2>/dev/null; do
    case "$(ps -o stat= -p $1)" in Z*) break ;; esac  # dead, but nobody has collected it
    sleep 30
    [ $(date +%s) -ge $limit ] || continue
    if [ $(date +%s) -ge $(( limit + 300 )) ]; then kill -KILL $1; break; fi
    for p in $(pgrep -P $1); do
      [ $p = $BASHPID ] || kill -KILL $p
    done
  done
  echo "CRITICAL: the job's shell was killed; its watchdog takes over."
  lq_watchdog_pid=
  (exit 137)
  self_terminate
}

lq_ending() {  # first command of self_terminate, after it has saved $?
  set +eu
  trap '' TERM INT
  [ -z "$lq_watchdog_pid" ] || kill -KILL $lq_watchdog_pid 2>/dev/null
}
"""

# Goes directly before the traps, after self_terminate. From here on the job ends the pod, not pod_cutoff().
START_WATCHDOG = """lq_watchdog $$ &
lq_watchdog_pid=$!
disown
if [ -f /tmp/lq_cutoff.pid ]; then kill -KILL "$(cat /tmp/lq_cutoff.pid)" 2>/dev/null || true; rm -f /tmp/lq_cutoff.pid; fi
"""

_CUTOFF = r"""
if ! kill -0 "$(cat /tmp/lq_cutoff.pid 2>/dev/null)" 2>/dev/null; then
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
if [ -r /proc/1/environ ]; then
  eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^(RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi
[ -n "${RUNPOD_API_KEY:-}" ] || echo "[WARNING] No RUNPOD_API_KEY on this pod: it cannot terminate itself if this launcher dies."
cat <<'LQ_CUTOFF' > /tmp/lq_cutoff.sh
echo $$ > /tmp/lq_cutoff.pid
@TERMINATE@
sleep @SECS@
lq_terminate
LQ_CUTOFF
nohup bash /tmp/lq_cutoff.sh > /tmp/lq_cutoff.log 2>&1 < /dev/null &
fi
"""


def pod_cutoff(secs: int = 2 * 3600) -> str:
    """Put this before the first command on a new pod: after `secs` the pod terminates itself unless a
    job has started by then. For a launcher that ends without any clean-up (SIGKILL, power failure)."""
    return _CUTOFF.replace("@TERMINATE@", _TERMINATE).replace("@PYTHON@", "python3").replace("@SECS@", str(secs))


def kill_switch(max_secs: int, python: str = "python3") -> str:
    """Bash functions that end a pod also when its job hangs or its shell is killed."""
    return _KILL_SWITCH.replace("@PYTHON@", python).replace("@MAX_SECS@", str(max_secs))


_EXIT_TRAP = r"""
lq_upload() {
  timeout -s KILL "$1" @PYTHON@ - <<'LQ_UPLOAD_PY'
import json, sys
from pathlib import Path

failed = 0
for folder, dest, pattern in json.loads(r'''@UPLOADS@'''):
    folder = Path(folder)
    if not any(p.is_file() for p in folder.rglob('*')):
        continue  # the job ended before it produced anything
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        if pattern is None:
            api.upload_folder(
                folder_path=str(folder), path_in_repo=dest, repo_id='@REPO@',
                ignore_patterns=['_*', '*_bench_cache*', '*_tmp_vllm*'],
            )
            continue
        files = [p for p in sorted(folder.glob(pattern)) if p.is_file()]
    except Exception as exc:
        print('[upload] FAILED', folder, exc, flush=True)
        failed += 1
        continue
    for p in files:
        try:
            api.upload_file(path_or_fileobj=str(p), path_in_repo=f'{dest}/{p.relative_to(folder)}', repo_id='@REPO@')
        except Exception as exc:
            print('[upload] FAILED', p, exc, flush=True)
            failed += 1
sys.exit(1 if failed else 0)
LQ_UPLOAD_PY
}

lq_put() { echo "$2" > "$1.tmp" && mv -f "$1.tmp" "$1"; }

self_terminate() {
  local ec=$? saved=no left end pause
  lq_ending
  rm -f /workspace/.lq_reserve
  echo "[@LABEL@] Exiting ($ec). Uploading results, then self-terminating pod ${RUNPOD_POD_ID:-unknown}..."
  end=$(( $(date +%s) + @UPLOAD_SECS@ ))
  for pause in 0 20 60; do
    sleep $pause
    left=$(( end - $(date +%s) ))
    [ $left -gt 0 ] || break
    if lq_upload $left; then saved=yes; break; fi
  done
  if [ $saved = no ]; then
    end=$(( $(date +%s) + @HOLD_SECS@ ))
    lq_put /workspace/@JOB@.upload_failed $end
    echo "[@LABEL@] CRITICAL: the results are NOT uploaded. Keeping this pod @HOLD_MINS@ minutes and retrying."
    while sleep 120; left=$(( end - $(date +%s) )); [ $left -gt 0 ]; do
      if lq_upload $left; then saved=yes; rm -f /workspace/@JOB@.upload_failed; break; fi
    done
  fi
  echo "[@LABEL@] Results uploaded: $saved"
  timeout -s KILL 300 @PYTHON@ - <<'LQ_LOG_PY'
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj='/workspace/@JOB@.log', path_in_repo='@LOG_DEST@', repo_id='@REPO@')
LQ_LOG_PY
  # The launcher terminates the pod as soon as it sees this file: nothing may be left to upload.
  lq_put /workspace/@JOB@.rc $ec
  sleep @READ_SECS@
  lq_terminate
}
# A job that fills the disk must not keep the log, the marker files and the upload from being written.
head -c 256M /dev/urandom > /workspace/.lq_reserve || true
@START_WATCHDOG@trap 'exit 143' TERM INT
trap self_terminate EXIT
"""


def exit_trap(
    job: str,
    *,
    max_secs: int,
    label: str,
    hf_repo: str,
    uploads: list[tuple[str, str, str | None]],
    log_dest: str,
    python: str = "python3",
) -> str:
    """Bash that ends a pod job: upload the results, write /workspace/<job>.rc, terminate the pod.

    `uploads` lists (folder under /workspace/loopedqwen, path in the HF repo, glob); without a
    glob the whole folder is uploaded, except caches and names starting with "_". The job must
    write its log to /workspace/<job>.log. If the upload fails, the pod stays for HOLD_SECS,
    keeps retrying and says so in /workspace/<job>.upload_failed.

    `max_secs` is the time limit that `timeout` enforces on the script. What still runs 5 minutes
    after it is killed, and a watchdog does all of the above if the script's shell itself was killed.
    """
    specs = [[f"/workspace/loopedqwen/{folder}", dest, pattern] for folder, dest, pattern in uploads]
    text = kill_switch(max_secs, python) + _EXIT_TRAP
    for key, value in {
        "START_WATCHDOG": START_WATCHDOG,
        "UPLOADS": json.dumps(specs),
        "PYTHON": python,
        "REPO": hf_repo,
        "LABEL": label,
        "JOB": job,
        "LOG_DEST": log_dest,
        "UPLOAD_SECS": UPLOAD_SECS,
        "HOLD_SECS": HOLD_SECS,
        "HOLD_MINS": HOLD_SECS // 60,
        "READ_SECS": READ_SECS,
    }.items():
        text = text.replace(f"@{key}@", str(value))
    return text


class JobWatch:
    """The launcher's view of a pod job that ends with exit_trap().

    for _ in watch.polls(60):  run watch.command on the pod, pass its output to watch.read()
    """

    def __init__(
        self,
        pods: PodGuard,
        pod_id: str,
        host: str,
        port: int,
        *,
        job: str,
        max_secs: int,
        results: tuple[str, ...] = ("runs",),  # folders to name in the advice to copy them by hand
    ) -> None:
        self.results = results
        self.pods, self.pod_id, self.host, self.port, self.job = pods, pod_id, host, port, job
        # Counted from the launch, like the pod's own `timeout`, not from the search for a GPU.
        self.deadline = time.time() + max_secs + UPLOAD_SECS + READ_SECS + SLACK_SECS
        self.late_since: float | None = None  # when the first poll after the deadline was
        self.late_looks = 0
        self.holding = False
        pods.running[pod_id] = f"The pod uploads the results of {job} to Hugging Face and then terminates itself."

    def polls(self, every: int):
        """Sleep and yield until the job is overdue, then let go of the pod."""
        while not self.overdue():
            time.sleep(every)
            yield
        self.give_up()

    def overdue(self) -> bool:
        """Past the deadline, and still not finished in 3 more looks at the pod: a laptop that slept
        through the deadline must not terminate it unseen. A pod that cannot be reached may be
        keeping results it could not upload, so it gets the time that it would keep them."""
        now = time.time()
        if now < self.deadline:
            return False
        if self.late_since is None:
            self.late_since = now
        return self.late_looks >= 3 or now - self.late_since > HOLD_SECS

    def give_up(self) -> None:
        """Call when overdue: the pod may be terminated now."""
        print(f"[CRITICAL] Pod {self.pod_id} did not finish {self.job} in time; terminating it.", flush=True)
        self.pods.release(self.pod_id)

    @property
    def command(self) -> str:
        """Remote shell command that prints the state for read()."""
        base = f"/workspace/{self.job}"
        return (
            f"if [ -f {base}.taken_over ]; then echo TAKEN_OVER:1; fi; "
            f"if [ -f {base}.rc ]; then echo DONE:$(cat {base}.rc); fi; "
            f"if [ -f {base}.upload_failed ]; then "
            f"echo UPLOAD_FAILED:$(( $(cat {base}.upload_failed) - $(date +%s) )); fi; "
        )

    def read(self, out: str) -> int | None:
        """The job's exit code once the pod may be terminated, else None."""
        state = dict(re.findall(r"^(DONE|UPLOAD_FAILED|TAKEN_OVER):(-?\d+)\s*$", out, re.M))
        if "TAKEN_OVER" in state:
            print(
                f"[WARNING] Another launcher has attached to pod {self.pod_id} and stopped {self.job}. "
                "The pod is left to it.",
                flush=True,
            )
            self.pods.hand_over(self.pod_id)
            return RC_TAKEN_OVER
        rc = int(state["DONE"]) if "DONE" in state else None
        if self.late_since is not None:
            self.late_looks += 1
        if rc is not None:
            self.pods.running.pop(self.pod_id, None)
        if "UPLOAD_FAILED" not in state:
            if self.holding:
                print(f"[runpod] Pod {self.pod_id} has uploaded its results after all.", flush=True)
                self.holding = False
                self.pods.release(self.pod_id)
            return rc
        if rc is not None:
            print(
                f"[CRITICAL] Pod {self.pod_id} could not upload its results within {HOLD_SECS // 60} minutes. "
                "What was not copied by hand is lost.",
                flush=True,
            )
            self.pods.release(self.pod_id)
            return rc or RC_NOT_SAVED
        if not self.holding:
            self.holding, self.late_since, self.late_looks = True, None, 0
            left = max(0, int(state["UPLOAD_FAILED"]))
            self.deadline = max(self.deadline, time.time() + left + READ_SECS + SLACK_SECS)
            sources = " ".join(f"root@{self.host}:/workspace/loopedqwen/{folder}" for folder in self.results)
            self.pods.hold(
                self.pod_id,
                f"[CRITICAL] The results of {self.job} are NOT uploaded and exist only on pod {self.pod_id}. "
                f"The pod keeps retrying and billing for {left // 60} more minutes, then terminates itself. "
                f"Copy them now: scp -r -P {self.port} {sources} . "
                "(Ctrl-C ends this launcher, not the pod.)",
            )
        return None

    def gone(self) -> int:
        """The pod no longer exists and no exit code was read."""
        self.pods.release(self.pod_id)
        self.pods.forget(self.pod_id)
        print(
            f"[WARNING] Pod {self.pod_id} is gone and its exit code was never read (did this machine sleep?). "
            f"Check the {self.job} log and the results on Hugging Face.",
            flush=True,
        )
        return RC_UNKNOWN
