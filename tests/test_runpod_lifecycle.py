"""Pod life-cycle tests for the RunPod launchers (`scripts/runpod_*.py`).

Nothing real is contacted: `FakeCloud` replaces `curl` (RunPod GraphQL), `ssh`, `scp`
and the clock, and refuses any other command. The launchers run through their own
`main()`.
"""
from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import runpod_v3_smoke as smoke  # noqa: E402

API_KEY = "rpa_FAKEKEYFAKEKEYFAKEKEYFAKEKEY"
HF_TOKEN = "hf_FAKETOKEN"


class FakeCloud:
    """An in-memory RunPod account with the ssh/scp side of its pods."""

    def __init__(self) -> None:
        self.now = 1_000_000.0
        self.pods: dict[str, dict] = {}
        self.created: list[str] = []
        self.commands: list[str] = []  # every ssh command, in order
        self.create_faults: list[str] = []  # "lost": pod is created but the reply never arrives
        self.terminate_faults = 0  # number of podTerminate calls that fail
        self.offline = False
        self.on_ssh = lambda cloud, cmd: (0, "")
        self.on_scp = lambda cloud, argv: 0
        self.on_sleep = lambda cloud: None

    # -- clock ---------------------------------------------------------------
    def sleep(self, seconds: float) -> None:
        self.now += seconds
        self.on_sleep(self)

    # -- RunPod GraphQL --------------------------------------------------------
    def _curl(self, argv: list[str], timeout: float) -> str:
        if self.offline:
            raise subprocess.CalledProcessError(7, argv)
        body = json.loads(argv[argv.index("-d") + 1])
        query, variables = body["query"], body.get("variables") or {}
        if "podFindAndDeployOnDemand" in query:
            pod_id = f"pod{len(self.created) + 1}"
            fault = self.create_faults.pop(0) if self.create_faults else ""
            if fault == "refused":
                return json.dumps({"errors": [{"message": "SUPPLY_CONSTRAINT"}]})
            if fault == "unreachable":
                raise subprocess.CalledProcessError(7, argv)
            pod = {
                "id": pod_id,
                "name": variables["input"]["name"],
                "desiredStatus": "RUNNING",
                "imageName": variables["input"]["imageName"],
                "costPerHr": 3.0,
            }
            self.created.append(pod_id)
            self.pods[pod_id] = pod
            if fault == "lost":
                raise subprocess.TimeoutExpired(argv, timeout)
            if fault == "html":
                return "<html>502 Bad Gateway</html>"
            if fault == "interrupt":
                raise KeyboardInterrupt
            return json.dumps({"data": {"podFindAndDeployOnDemand": pod}})
        if "podTerminate" in query:
            if self.terminate_faults > 0:
                self.terminate_faults -= 1
                raise subprocess.CalledProcessError(7, argv)
            if self.pods.pop(variables["id"], None) is None:
                return json.dumps({"errors": [{"message": "pod not found to terminate"}]})
            return json.dumps({"data": {"podTerminate": None}})
        if "myself" in query:
            return json.dumps(
                {"data": {"myself": {"clientBalance": 50.0, "currentSpendPerHr": 0.0, "pods": list(self.pods.values())}}}
            )
        if "pod(input" in query:
            pod = self.pods.get(variables["id"])
            if pod:
                port = {"ip": "192.0.2.1", "isIpPublic": True, "privatePort": 22, "publicPort": 2222, "type": "tcp"}
                pod = {**pod, "runtime": {"uptimeInSeconds": 9, "ports": [port]}}
            return json.dumps({"data": {"pod": pod}})
        raise AssertionError(f"unexpected GraphQL query: {query}")

    # -- subprocess --------------------------------------------------------------
    def _run(self, argv: list[str], timeout: float | None) -> tuple[int, str]:
        if argv[0] == "curl":
            return 0, self._curl(argv, timeout or 0)
        if argv[0] == "ssh":
            self.commands.append(argv[-1])
            return self.on_ssh(self, argv[-1])
        if argv[0] == "scp":
            return self.on_scp(self, argv), ""
        if argv[0] == sys.executable and "snapshot_download" in argv[-1]:
            return 0, ""
        raise AssertionError(f"unexpected command: {argv}")

    def call(self, argv, timeout=None, **_kw):
        return self._run(argv, timeout)[0]

    def check_output(self, argv, timeout=None, **_kw):
        rc, out = self._run(argv, timeout)
        if rc:
            raise subprocess.CalledProcessError(rc, argv)
        return out

    def run(self, argv, timeout=None, **_kw):
        rc, out = self._run(argv, timeout)
        return subprocess.CompletedProcess(argv, rc, stdout=out, stderr="")


class LauncherCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        (self.tmp / ".ssh").mkdir()
        (self.tmp / ".ssh/id_ed25519.pub").write_text("ssh-ed25519 AAAA test\n")
        self.cloud = FakeCloud()
        env = {"HOME": str(self.tmp), "RUNPOD_API_KEY": API_KEY, "HF_TOKEN": HF_TOKEN, "GITHUB_TOKEN": "gh_FAKETOKEN"}
        for patch in (
            mock.patch.dict(os.environ, env),
            mock.patch.object(subprocess, "call", self.cloud.call),
            mock.patch.object(subprocess, "check_output", self.cloud.check_output),
            mock.patch.object(subprocess, "run", self.cloud.run),
            mock.patch.object(time, "sleep", self.cloud.sleep),
            mock.patch.object(time, "time", lambda: self.cloud.now),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def launch(self, module: str, *argv: str) -> tuple[object, str]:
        """Run a launcher's main(); return how it ended (exit code or exception) and its output."""
        mod = importlib.import_module(module)
        hub = types.ModuleType("huggingface_hub")
        hub.snapshot_download = lambda **_kw: str(self.tmp)
        no_hub = mock.patch.dict(sys.modules, {"huggingface_hub": hub})
        out = io.StringIO()
        ended: object = 0
        with no_hub, mock.patch.object(sys, "argv", [module, *argv]), contextlib.redirect_stdout(out):
            try:
                mod.main()
            except SystemExit as exc:
                ended = exc.code
            except BaseException as exc:  # noqa: BLE001 - KeyboardInterrupt is one of the cases
                ended = exc
        return ended, out.getvalue()


class GqlErrorTextTest(LauncherCase):
    def test_failure_text_never_contains_the_api_key_or_tokens(self) -> None:
        self.cloud.offline = True
        with self.assertRaises(RuntimeError) as ctx:
            smoke.gql(API_KEY, "mutation { podTerminate }", {"env": HF_TOKEN})
        self.assertIn("curl exited with code 7", str(ctx.exception))
        self.assertNotIn(API_KEY, str(ctx.exception))
        self.assertNotIn(HF_TOKEN, str(ctx.exception))


def _create(module: str, **extra):
    """Call a launcher's own pod-creation function; return the pod id."""
    mod = importlib.import_module(module)
    names = ("create_pod", "create_train_pod", "create_qwen4_pod", "create_h200_pod")
    func = next(getattr(mod, n) for n in names if getattr(getattr(mod, n, None), "__module__", "") == module)
    got = func(
        API_KEY, gpu_type="NVIDIA H200", image="img", cloud_type="SECURE",
        hf_token=HF_TOKEN, gh_token="", ssh_pub="ssh-ed25519 AAAA", **extra,
    )
    return got[0] if isinstance(got, tuple) else got


CREATORS = (
    ("runpod_v3_smoke", {}),
    ("runpod_v3_train", {}),
    ("runpod_qwen4_35b_smart", {"pod_name": "q4"}),
    ("runpod_qwen4_zero_train_suite", {"pod_name": "zero"}),
)


class LostCreateReplyTest(LauncherCase):
    def _each(self):
        for module, extra in CREATORS:
            self.cloud.pods.clear()
            self.cloud.created.clear()
            with self.subTest(module), contextlib.redirect_stdout(io.StringIO()):
                yield module, extra

    def test_pod_whose_creation_reply_was_lost_is_adopted_not_doubled(self) -> None:
        for fault in ("lost", "html"):
            for module, extra in self._each():
                self.cloud.create_faults = [fault]
                pod_id = _create(module, **extra)
                self.assertEqual(self.cloud.created, [pod_id])
                self.assertEqual(list(self.cloud.pods), [pod_id])

    def test_request_that_never_arrived_is_sent_again(self) -> None:
        for module, extra in self._each():
            self.cloud.create_faults = ["unreachable"]
            pod_id = _create(module, **extra)
            self.assertEqual(self.cloud.created, [pod_id])

    def test_unknown_outcome_is_loud_and_stops_the_search_for_other_gpus(self) -> None:
        def cut_the_line(cloud: FakeCloud) -> None:
            cloud.offline = True

        self.cloud.create_faults = ["lost"]
        self.cloud.on_sleep = cut_the_line
        ended, _ = self.launch("runpod_v41_smart", "--local-out", str(self.tmp / "out"))
        self.assertEqual(type(ended).__name__, "PodCreateUnknown")
        self.assertIn("may be running and billing", str(ended))
        self.assertEqual(len(self.cloud.created), 1)

    def test_every_pod_gets_its_own_name_and_relaunch_clean_still_finds_it(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            ids = [_create("runpod_qwen4_35b_smart", pod_name="q4-eval") for _ in range(2)]
        self.assertEqual(len({p["name"] for p in self.cloud.pods.values()}), 2)
        self.cloud.pods["other"] = {"id": "other", "name": "q4-eval-2-r00000000-1"}
        self.cloud.create_faults = ["interrupt"]
        _, out = self.launch(
            "runpod_qwen4_35b_smart", "--relaunch-clean", "--pod-name", "q4-eval", "--local-out", str(self.tmp / "out")
        )
        for pod_id in ids:
            self.assertIn(f"[relaunch-clean] Terminating stray {pod_id} ", out)
        self.assertIn("other", self.cloud.pods)


def _ctrl_c(_cloud, _cmd):
    raise KeyboardInterrupt


class OrphanPodCase(LauncherCase):
    """No pod may outlive a launcher that is interrupted, or that could not terminate a rejected pod."""

    def check_no_orphans(self, module: str, *argv: str) -> None:
        argv = (*argv, "--local-out", str(self.tmp / "out"))
        with self.subTest("Ctrl-C during the preflight"):
            self.cloud.on_ssh = _ctrl_c
            ended, _ = self.launch(module, *argv)
            self.assertIsInstance(ended, KeyboardInterrupt)
            self.assertTrue(self.cloud.created)
            self.assertEqual(self.cloud.pods, {})
        with self.subTest("Ctrl-C while the creation request is in flight"):
            self.cloud.create_faults = ["interrupt"]
            ended, _ = self.launch(module, *argv)
            self.assertIsInstance(ended, KeyboardInterrupt)
            self.assertEqual(self.cloud.pods, {})
        with self.subTest("a rejected pod cannot be terminated at first"):
            self.cloud.created.clear()
            self.cloud.pods.clear()
            self.cloud.terminate_faults = 10  # one terminate_pod() call uses 5 tries

            def reject_first_pod(cloud, cmd):
                if len(cloud.created) == 1:
                    return 1, ""
                raise KeyboardInterrupt

            self.cloud.on_ssh = reject_first_pod
            ended, out = self.launch(module, *argv)
            self.assertIsInstance(ended, KeyboardInterrupt)
            self.assertEqual(len(self.cloud.created), 2)
            self.assertIn("Could not terminate pod pod1", out)
            self.assertEqual(self.cloud.pods, {})


class PodGuardTest(LauncherCase):
    def test_pod_that_cannot_be_terminated_is_named_last_and_fails_the_run(self) -> None:
        from runpod_lifecycle import PodGuard

        self.cloud.pods["podX"] = {"id": "podX", "name": "x"}
        self.cloud.terminate_faults = 10**6
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            pods = PodGuard(API_KEY)
            pods.add("podX")
            pods.close()
            print("download finished")
            self.assertNotEqual(pods.exit_code(0), 0)
        self.assertRegex(out.getvalue().splitlines()[-1], "podX is STILL RUNNING AND BILLING")

    def test_pods_of_other_runs_are_left_alone(self) -> None:
        from runpod_lifecycle import PodGuard

        self.cloud.pods["other"] = {"id": "other", "name": "loopedqwen-v3-train-r00000000-1"}
        with contextlib.redirect_stdout(io.StringIO()):
            pods = PodGuard(API_KEY)
            _create("runpod_v3_train")
            pods.close()
        self.assertEqual(list(self.cloud.pods), ["other"])


class TrainOrphanTest(OrphanPodCase):
    def test_no_orphans(self) -> None:
        self.check_no_orphans("runpod_v3_train")


class V41OrphanTest(OrphanPodCase):
    def test_no_orphans(self) -> None:
        self.check_no_orphans("runpod_v41_smart")


class UncappedOrphanTest(OrphanPodCase):
    def test_no_orphans(self) -> None:
        self.check_no_orphans("runpod_vllm_uncapped")


class Qwen4OrphanTest(OrphanPodCase):
    def test_no_orphans(self) -> None:
        self.check_no_orphans("runpod_qwen4_35b_smart")


class RlvrOrphanTest(OrphanPodCase):
    def test_no_orphans(self) -> None:
        self.check_no_orphans("runpod_v3_rlvr")


class EvalOrphanTest(OrphanPodCase):
    def test_no_orphans(self) -> None:
        self.check_no_orphans("runpod_v3_eval")


class V4OrphanTest(OrphanPodCase):
    def test_no_orphans(self) -> None:
        self.check_no_orphans("runpod_v4_open_channel")


class GridOrphanTest(OrphanPodCase):
    def _fail_setup_of(self, passes_seen: list, fault: BaseException):
        """ssh side of a grid pod: the setup step of the pod that comes next raises `fault`."""

        def on_ssh(cloud, cmd):
            if "uv venv" in cmd and len(cloud.created) == passes_seen[0]:
                raise fault
            if "[smoke T=2]" in cmd:
                return 0, "[smoke T=2] ok"
            if ">>>|<<<" in cmd:  # the monitoring loop: loop_T23 is done
                return 0, "DONE:0"
            return 0, ""

        return on_ssh

    def test_no_orphans(self) -> None:
        self.check_no_orphans("runpod_vllm_grid")

    def test_setup_timeout_or_ctrl_c_terminates_the_pod(self) -> None:
        for fault in (subprocess.TimeoutExpired("ssh", 300), KeyboardInterrupt()):
            with self.subTest(type(fault).__name__):
                self.cloud.pods.clear()
                self.cloud.created.clear()
                self.cloud.on_ssh = self._fail_setup_of([1], fault)
                ended, _ = self.launch("runpod_vllm_grid", "--local-out", str(self.tmp / "out"))
                self.assertIs(ended, fault)
                self.assertEqual(self.cloud.pods, {})

    def test_second_pod_is_gone_before_the_first_one_is_monitored(self) -> None:
        on_ssh = self._fail_setup_of([2], subprocess.TimeoutExpired("ssh", 300))
        seen = []

        def spy(cloud, cmd):
            if ">>>|<<<" in cmd:
                seen.append(sorted(cloud.pods))
            return on_ssh(cloud, cmd)

        self.cloud.on_ssh = spy
        self.launch("runpod_vllm_grid", "--local-out", str(self.tmp / "out"))
        self.assertEqual(seen, [["pod1"]])
        self.assertEqual(self.cloud.pods, {})


class SmokeOrphanTest(LauncherCase):
    def test_ctrl_c_while_the_creation_request_is_in_flight(self) -> None:
        self.cloud.create_faults = ["interrupt"]
        ended, _ = self.launch("runpod_v3_smoke")
        self.assertIsInstance(ended, KeyboardInterrupt)
        self.assertEqual(self.cloud.pods, {})


class ZeroTrainCase(OrphanPodCase):
    def setUp(self) -> None:
        super().setUp()
        import runpod_qwen4_zero_train_suite as suite

        stage = self.tmp / "runs/qwen4_35b_v41"
        for rel in (
            "hf_release_stage/ckpt_best.safetensors",
            "hf_release_stage/ckpt_best.json",
            "qwen4_35b_v41/data/sft_verified_qwen4_35b.jsonl",
        ):
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            (stage / rel).write_text("{}")
        patch = mock.patch.object(suite, "ROOT", self.tmp)
        patch.start()
        self.addCleanup(patch.stop)


class ZeroTrainOrphanTest(ZeroTrainCase):
    def test_no_orphans(self) -> None:
        self.check_no_orphans("runpod_qwen4_zero_train_suite")


if __name__ == "__main__":
    unittest.main()
