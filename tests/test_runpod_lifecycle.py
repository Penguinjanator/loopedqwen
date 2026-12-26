"""Pod life-cycle tests for the RunPod launchers (`scripts/runpod_*.py`).

Nothing real is contacted: `FakeCloud` replaces `curl` (RunPod GraphQL), `ssh`, `scp`
and the clock, and refuses any other command. The launchers run through their own
`main()`.
"""
from __future__ import annotations

import contextlib
import hashlib
import http.server
import importlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import runpod_v3_smoke as smoke  # noqa: E402
from runpod_lifecycle import START_WATCHDOG  # noqa: E402

REAL_RUN = subprocess.run  # the launchers see FakeCloud instead

API_KEY = "rpa_FAKEKEYFAKEKEYFAKEKEYFAKEKEY"
HF_TOKEN = "hf_FAKETOKEN"
GH_TOKEN = "gh_FAKETOKEN"
SECRETS = (API_KEY, HF_TOKEN, GH_TOKEN)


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
        self.late_pod: tuple[float, dict] | None = None  # when a pod appears that is still being created
        self.blips: list[dict | None] = []  # wrong answers to "is this pod alive?"
        self.on_ssh = lambda cloud, cmd: (0, "")
        self.on_scp = lambda cloud, argv: 0
        self.on_sleep = lambda cloud: None

    # -- clock ---------------------------------------------------------------
    def sleep(self, seconds: float) -> None:
        self.now += seconds
        if self.late_pod and self.now >= self.late_pod[0]:
            self.pods[self.late_pod[1]["id"]] = self.late_pod[1]
            self.late_pod = None
        self.on_sleep(self)

    # -- RunPod GraphQL --------------------------------------------------------
    def _curl(self, argv: list[str], timeout: float) -> str:
        assert not any(s in " ".join(argv) for s in SECRETS), "`ps` shows the arguments of a command to everybody"
        if self.offline:
            raise subprocess.CalledProcessError(7, argv)
        config = dict(re.findall(r'^(\w+) = "(.*)"$', self.curl_config, re.M))
        assert config["url"] == f"https://api.runpod.io/graphql?api_key={API_KEY}", config["url"]
        body = json.loads(re.sub(r"\\(.)", r"\1", config["data"]))
        query, variables = body["query"], body.get("variables") or {}
        if "podFindAndDeployOnDemand" in query:
            pod_id = f"pod{len(self.created) + 1}"
            fault = self.create_faults.pop(0) if self.create_faults else ""
            if fault == "refused":
                return json.dumps({"errors": [{"message": "SUPPLY_CONSTRAINT"}]})
            if fault == "quoted":
                return json.dumps({"errors": [{"message": f'Variable "$input" got invalid value {json.dumps(variables)}'}]})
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
            if fault == "interrupt, slow":  # RunPod goes on with the creation for a while
                del self.pods[pod_id]
                self.late_pod = (self.now + 25, pod)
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
            if self.blips and "ports" not in query:  # not the wait for ssh
                return json.dumps({"data": {"pod": self.blips.pop(0)}})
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

    def check_output(self, argv, timeout=None, input="", **_kw):  # noqa: A002 - the name in subprocess
        self.curl_config = input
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
        for signum in (signal.SIGTERM, signal.SIGHUP):  # as in a terminal, however the tests were started
            self.addCleanup(signal.signal, signum, signal.signal(signum, signal.SIG_DFL))
        env = {"HOME": str(self.tmp), "RUNPOD_API_KEY": API_KEY, "HF_TOKEN": HF_TOKEN, "GITHUB_TOKEN": GH_TOKEN}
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

    stdout: io.StringIO | None = None  # another output than a new StringIO

    def launch(self, module: str, *argv: str) -> tuple[object, str]:
        """Run a launcher's main(); return how it ended (exit code or exception) and its output."""
        mod = importlib.import_module(module)
        hub = types.ModuleType("huggingface_hub")
        hub.snapshot_download = lambda **_kw: str(self.tmp)
        no_hub = mock.patch.dict(sys.modules, {"huggingface_hub": hub})
        out = self.stdout or io.StringIO()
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

    def test_refusal_that_quotes_the_request_is_printed_without_the_secrets(self) -> None:
        self.cloud.create_faults = ["quoted"]
        with self.assertRaises(RuntimeError) as ctx:
            _create("runpod_v3_train", gh_token=GH_TOKEN)
        self.assertIn("got invalid value", str(ctx.exception))
        for secret in SECRETS:
            self.assertNotIn(secret, str(ctx.exception))

    @unittest.skipUnless(shutil.which("curl"), "needs curl")
    def test_curl_reads_url_and_body_from_its_standard_input(self) -> None:
        got = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                got.append((self.path, self.rfile.read(int(self.headers["Content-Length"])).decode()))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"data": {}}')

            def log_message(self, *_args) -> None:
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.handle_request, daemon=True).start()

        def real_curl(argv, input, **_kw):  # noqa: A002 - the name in subprocess
            here = input.replace("https://api.runpod.io", f"http://127.0.0.1:{server.server_port}")
            env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
            return REAL_RUN(argv, input=here, env=env, capture_output=True, text=True, check=True, timeout=20).stdout

        variables = {"text": 'quotes " and \\ and \n and \u00e9'}
        with mock.patch.object(subprocess, "check_output", real_curl):
            smoke.gql(API_KEY, "query {\n  myself { id }\n}", variables)
        self.assertEqual(got[0][0], f"/graphql?api_key={API_KEY}")
        self.assertEqual(json.loads(got[0][1]), {"query": "query {\n  myself { id }\n}", "variables": variables})


def _create(module: str, **extra):
    """Call a launcher's own pod-creation function; return the pod id."""
    mod = importlib.import_module(module)
    names = ("create_pod", "create_train_pod", "create_qwen4_pod", "create_h200_pod")
    func = next(getattr(mod, n) for n in names if getattr(getattr(mod, n, None), "__module__", "") == module)
    kwargs = {"hf_token": HF_TOKEN, "gh_token": "", "ssh_pub": "ssh-ed25519 AAAA", **extra}
    got = func(API_KEY, gpu_type="NVIDIA H200", image="img", cloud_type="SECURE", **kwargs)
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


class DeadPipe(io.StringIO):
    """What is left of the standard output in `launcher | tee log` once Ctrl-C has ended tee."""

    dead = False

    def write(self, text: str) -> int:
        if self.dead:
            raise BrokenPipeError(32, "Broken pipe")
        return super().write(text)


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
        for signum in (signal.SIGTERM, signal.SIGHUP):
            with self.subTest(f"{signum.name} during the preflight"):
                self.cloud.created.clear()

                def stop(_cloud, _cmd, signum=signum):
                    os.kill(os.getpid(), signum)
                    raise AssertionError("not stopped by the signal")

                self.cloud.on_ssh = stop
                ended, _ = self.launch(module, *argv)
                self.assertEqual(ended, 128 + signum)
                self.assertTrue(self.cloud.created)
                self.assertEqual(self.cloud.pods, {})
                self.assertEqual(signal.getsignal(signum), signal.SIG_DFL)
        with self.subTest("Ctrl-C ends `| tee log` as well, so nothing can be printed any more"):
            self.cloud.created.clear()
            self.stdout = DeadPipe()

            def ctrl_c_with_tee(cloud, cmd):
                self.stdout.dead = True
                _ctrl_c(cloud, cmd)

            self.cloud.on_ssh = ctrl_c_with_tee
            ended, _ = self.launch(module, *argv)
            self.stdout = None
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

    def test_second_ctrl_c_does_not_stop_the_clean_up_but_a_third_does(self) -> None:
        def ctrl_c(cloud):
            if cloud.presses:
                cloud.presses -= 1
                os.kill(os.getpid(), signal.SIGINT)

        for presses, left in ((1, []), (2, ["pod1"])):
            with self.subTest(presses=presses):
                self.cloud.pods.clear()
                self.cloud.created.clear()
                self.cloud.terminate_faults, self.cloud.presses = 3, presses
                self.cloud.on_ssh, self.cloud.on_sleep = _ctrl_c, ctrl_c
                self.cloud.create_faults = ["interrupt"]  # so that nothing sleeps before the clean-up
                ended, out = self.launch("runpod_v3_train", "--local-out", str(self.tmp / "out"))
                self.assertIsInstance(ended, KeyboardInterrupt)
                self.assertEqual(list(self.cloud.pods), left)
                self.assertIn("Ctrl-C again gives up", out)
                self.assertEqual("STILL RUNNING AND BILLING" in out, bool(left))

    def test_pod_that_appears_late_after_an_interrupted_creation_is_terminated(self) -> None:
        self.cloud.create_faults = ["interrupt, slow"]
        ended, out = self.launch("runpod_v3_train", "--local-out", str(self.tmp / "out"))
        self.assertIsInstance(ended, KeyboardInterrupt)
        self.assertIsNone(self.cloud.late_pod)
        self.assertEqual(self.cloud.pods, {})
        self.assertNotIn("STILL RUNNING", out)

    def test_nohup_keeps_the_launcher_alive_when_the_terminal_closes(self) -> None:
        from runpod_lifecycle import PodGuard

        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        with contextlib.redirect_stdout(io.StringIO()):
            pods = PodGuard(API_KEY)
            self.assertEqual(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)
            pods.close()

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
    def test_pod_ends_itself_when_the_launcher_dies(self) -> None:
        self.launch("runpod_v3_smoke")
        self.assertIn("sleep 2700\nlq_terminate\n", self.cloud.commands[0])

    def test_closed_terminal(self) -> None:
        self.cloud.on_ssh = lambda _cloud, _cmd: (os.kill(os.getpid(), signal.SIGHUP), "")
        ended, _ = self.launch("runpod_v3_smoke")
        self.assertEqual(ended, 128 + signal.SIGHUP)
        self.assertTrue(self.cloud.created)
        self.assertEqual(self.cloud.pods, {})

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


FAKE_HUB = """
import fnmatch
import os
import time
from pathlib import Path
BOX = Path(os.environ["BOX"])

def hf_hub_download(*, repo_id, filename):
    path = BOX / "hub" / filename
    if not path.exists():
        raise OSError("404 " + filename)
    return str(path)

if (BOX / "hub").exists():  # a script that polls this fake finds nothing new: let it give up at once
    _start, _slept = time.time(), []
    time.time, time.sleep = lambda: _start + sum(_slept), _slept.append

def _log(line):
    rc = any(BOX.glob("ws/*.rc"))
    with open(BOX / "events", "a") as f:
        f.write(f"upload {line} rc_written={rc}\\n")

class HfApi:
    def _check(self):
        if float((BOX / "clock").read_text()) < float((BOX / "hub_up_at").read_text()):
            raise OSError("HF is down")
    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id):
        self._check()
        assert Path(path_or_fileobj).is_file()
        _log(path_in_repo)
    def upload_folder(self, *, folder_path, path_in_repo, repo_id, ignore_patterns=()):
        self._check()
        for p in sorted(Path(folder_path).rglob("*")):
            rel = str(p.relative_to(folder_path))
            if p.is_file() and not p.name.startswith("_") and not any(fnmatch.fnmatch(rel, i) for i in ignore_patterns):
                _log(f"{path_in_repo}/{rel}")
"""

# Imported by every Python process on the fake pod: nothing leaves this machine.
FAKE_NET = """
import io, json, os, urllib.request

def urlopen(req, timeout=None):
    assert req.full_url == "https://api.runpod.io/graphql?api_key=" + os.environ["RUNPOD_API_KEY"], req.full_url
    box = os.environ["BOX"]
    if float(open(box + "/clock").read()) < float(open(box + "/runpod_up_at").read()):
        raise OSError("RunPod is down")
    body = json.loads(req.data)
    assert "podTerminate" in body["query"] and "$id: String!" in body["query"], body
    with open(os.environ["BOX"] + "/events", "a") as f:
        f.write("terminate " + body["variables"]["id"] + "\\n")
    return io.BytesIO(b'{"data": {}}')

urllib.request.urlopen = urlopen
"""


class FakePod:
    """Runs the real remote script in a temporary folder, on a clock that only `sleep` moves."""

    def __init__(self, box: Path, script: str) -> None:
        self.box, self.ws, self.script = box, box / "ws", script
        (self.ws / "loopedqwen").mkdir(parents=True)
        (box / "bin").mkdir()
        (box / "py").mkdir()
        (box / "py/huggingface_hub.py").write_text(FAKE_HUB)
        (box / "py/sitecustomize.py").write_text(FAKE_NET)
        self.stub("python3", f'exec "{sys.executable}" "$@"')
        self.stub("sleep", 'echo $(( $(cat "$BOX/clock") + $1 )) > "$BOX/clock"; [ $1 != 1 ] || exec /bin/sleep 0.1')
        self.stub("date", 'cat "$BOX/clock"')
        self.stub("head", "true")
        if not Path("/usr/bin/timeout").exists():  # macOS
            self.stub("timeout", 'shift 3; exec "$@"')
        (box / "clock").write_text("1000000\n")
        self.hub_up_at(0)
        self.runpod_up_at(0)
        self.watchdog = False

    def stub(self, name: str, body: str) -> None:
        path = self.box / "bin" / name
        path.unlink(missing_ok=True)  # a running one keeps its text
        path.write_text(f"#!/bin/bash\n{body}\n")
        path.chmod(0o755)

    def runpod_up_at(self, seconds: float) -> None:
        (self.box / "runpod_up_at").write_text(str(1_000_000 + seconds))

    def hub_up_at(self, seconds: float) -> None:
        (self.box / "hub_up_at").write_text(str(1_000_000 + seconds))

    def local(self, text: str) -> str:
        # The script kills processes by name: give this pod its own name, or it would hit others here.
        text = text.replace("eval_public_coding", f"eval_{self.box.parent.name}_{self.box.name}")
        if not self.watchdog:  # it would move the clock all the time
            text = text.replace(START_WATCHDOG.partition("if [")[0], "lq_watchdog_pid=\n")
        text = text.replace("/workspace", str(self.ws)).replace("/opt/vllm/bin/python", "python3")
        text = text.replace("/tmp/lq_cutoff", str(self.ws / "lq_cutoff"))
        return text.replace("/proc/1/environ", "/nonexistent").replace("/etc/rp_environment", "/nonexistent")

    def bash(self, text: str) -> subprocess.CompletedProcess:
        nowhere = "http://127.0.0.1:9"  # should a stand-in ever be missing, nothing gets out
        env = {
            "https_proxy": nowhere,
            "http_proxy": nowhere,
            "HF_ENDPOINT": nowhere,
            "HF_HUB_OFFLINE": "1",
            "PATH": f"{self.box}/bin:/usr/bin:/bin",
            "HOME": str(self.box),
            "BOX": str(self.box),
            "PYTHONPATH": str(self.box / "py"),
            "RUNPOD_API_KEY": API_KEY,
            "RUNPOD_POD_ID": "pod1",
        }
        return REAL_RUN(["bash", "-c", self.local(text)], env=env, capture_output=True, text=True, timeout=60)

    def run_job(self, body: str) -> None:
        """Run the script with its work replaced by `body`; its exit trap is the real one."""
        head, _, _ = self.script.partition("trap self_terminate EXIT\n")
        done = self.bash(f"{head}trap self_terminate EXIT\ncd /workspace/loopedqwen\n{body}\n")
        self.output = done.stdout + done.stderr

    @property
    def events(self) -> list[str]:
        path = self.box / "events"
        return path.read_text().splitlines() if path.exists() else []

    @property
    def elapsed(self) -> int:
        return int((self.box / "clock").read_text()) - 1_000_000

    def read(self, name: str) -> str | None:
        path = self.ws / name
        return path.read_text().strip() if path.exists() else None


class RemoteJobCase(LauncherCase):
    """Runs a launcher up to its poll loop, and the script it sent to the pod in a FakePod."""

    module = ""
    argv: tuple[str, ...] = ()
    existing_pods: tuple[str, ...] = ()
    results: dict[str, str] = {}  # file the job writes (in the repo folder) -> its path on HF
    log = ""  # path of the log on HF

    def setUp(self) -> None:
        super().setUp()
        self.boxes = 0

    def run_launcher(self, state) -> tuple[object, str]:
        """`state(cloud, seconds since launch)` is what a poll of the pod prints."""
        self.first_cmd = ""
        self.cloud.pods.clear()
        self.cloud.created.clear()
        self.cloud.pods.update({pod_id: {"id": pod_id, "name": "mine"} for pod_id in self.existing_pods})
        self.launched_at = None

        def on_ssh(cloud, cmd):
            self.first_cmd = self.first_cmd or cmd
            found = re.search(r"cat <<'(EOF_\w+)' > (/workspace/\S+)\n(.*)\n\1\n", cmd, re.S)
            if found:
                self.launched_at, self.script, self.launch_cmd = cloud.now, found[3], cmd
                return 0, ""
            if self.launched_at is not None and "echo DONE:" in cmd:
                self.poll_cmd = cmd
                return 0, state(cloud, cloud.now - self.launched_at)
            return 0, ""

        self.cloud.on_ssh = on_ssh
        return self.launch(self.module, *self.argv, "--local-out", str(self.tmp / "out"))

    def pod(self) -> FakePod:
        self.run_launcher(lambda _cloud, _t: "DONE:0")
        self.job = re.search(r"/workspace/(\w+)\.rc\b", self.script)[1]
        self.boxes += 1
        pod = FakePod(self.tmp / f"box{self.boxes}", self.script)
        (pod.ws / f"{self.job}.log").write_text("log\n")
        return pod

    def work(self) -> str:
        return "".join(f"mkdir -p {Path(f).parent}; echo x > {f}\n" for f in self.results)


class EndOfJobChecks:
    """What happens between the end of the work on the pod and its termination."""

    # -- on the pod ------------------------------------------------------------
    def test_results_are_uploaded_before_the_done_marker_and_the_termination(self) -> None:
        for body, rc in (("exit 0", "0"), ("exit 7", "7"), ("echo $undefined", "1"), ("kill -TERM $$; true", "143")):
            with self.subTest(body):
                pod = self.pod()
                pod.run_job(self.work() + body)
                uploads = [f"upload {dest} rc_written=False" for dest in (*self.results.values(), self.log)]
                self.assertCountEqual(pod.events[:-1], uploads, pod.output)
                self.assertEqual(pod.events[-1], "terminate pod1")
                self.assertEqual(pod.read(f"{self.job}.rc"), rc)
                self.assertIsNone(pod.read(f"{self.job}.upload_failed"))
                self.assertIn(f"DONE:{rc}", pod.bash(self.poll_cmd).stdout)

    def test_pod_ends_itself_when_the_launcher_dies_before_the_job_starts(self) -> None:
        for job_starts in (False, True):
            with self.subTest(job_starts=job_starts):
                pod = self.pod()
                pod.stub("nvidia-smi", "echo GPU")
                pod.stub("curl", "true")
                pod.stub("sleep", 'while [ ! -e "$BOX/go" ]; do /bin/sleep 0.05; done; echo $1 >> "$BOX/slept"')
                self.addCleanup((pod.box / "go").touch)
                for _ in range(2):  # the preflight is repeated until it works
                    pod.bash(self.first_cmd + "\ntrue")
                if job_starts:
                    pod.stub("sleep", "true")
                    pod.run_job("exit 0")
                    pod.stub("sleep", "true")
                (pod.box / "go").touch()
                for _ in range(100):
                    if job_starts or (pod.box / "events").exists():
                        break
                    REAL_RUN(["/bin/sleep", "0.05"])
                REAL_RUN(["/bin/sleep", "0.2"])
                self.assertEqual([e for e in pod.events if "upload" not in e], ["terminate pod1"])
                if not job_starts:
                    self.assertEqual((pod.box / "slept").read_text(), f"{2 * 3600}\n")

    def test_watchdog_ends_the_pod_when_the_shell_of_the_job_was_killed(self) -> None:
        pod = self.pod()
        limits = re.search(r"timeout --signal=TERM (\d+) bash", self.launch_cmd)[1]
        self.assertIn(f"limit=$(( $(date +%s) + {limits} + 300 ))", self.script)
        pod.watchdog = True
        pod.run_job(self.work() + "kill -KILL $$")
        self.assertEqual(len(pod.events), len(self.results) + 2, pod.output)
        self.assertEqual(pod.events[-1], "terminate pod1")
        self.assertEqual(pod.read(f"{self.job}.rc"), "137")
        self.assertLess(pod.elapsed, 600)

    def test_failed_upload_keeps_the_pod_and_is_retried(self) -> None:
        pod = self.pod()
        pod.hub_up_at(3600)
        pod.run_job(self.work() + "exit 0")
        self.assertEqual(len(pod.events), len(self.results) + 2, pod.output)
        self.assertEqual(pod.events[-1], "terminate pod1")
        self.assertIsNone(pod.read(f"{self.job}.upload_failed"))
        self.assertIn("CRITICAL: the results are NOT uploaded", pod.output)
        self.assertLess(pod.elapsed, 3600 + 600)

    # -- in the launcher ---------------------------------------------------------
    def test_help_says_what_can_be_added_to_the_time_limit(self) -> None:
        ended, out = self.launch(self.module, "--help")
        self.assertEqual(ended, 0)
        self.assertRegex(" ".join(out.split()), r"--max-(hours|mins) .*limits the job, not the bill.* 45 minutes, and 2 more hours")

    def test_launcher_waits_for_the_done_marker_and_returns_the_exit_code(self) -> None:
        ended, _ = self.run_launcher(lambda _cloud, t: "DONE:7" if t > 3000 else "still uploading")
        self.assertNotEqual(ended, 0)
        self.assertGreater(self.cloud.now - self.launched_at, 3000)
        self.assertEqual(self.cloud.pods, {})
        ended, _ = self.run_launcher(lambda _cloud, _t: "DONE:0")
        self.assertEqual(ended, 0)

    def test_launcher_reports_a_failed_upload_and_leaves_the_pod_alone(self) -> None:
        def ctrl_c_later(_cloud, t):
            if t > 1000:
                raise KeyboardInterrupt
            return "UPLOAD_FAILED:7000"

        ended, out = self.run_launcher(ctrl_c_later)
        self.assertIsInstance(ended, KeyboardInterrupt)
        self.assertEqual(list(self.cloud.pods), ["pod1"])
        self.assertRegex("\n".join(out.splitlines()[-2:]), r"NOT uploaded and exist only on pod pod1.* scp -r -P 2222 root@192.0.2.1")

    def test_signal_leaves_a_running_job_to_the_pod_and_ctrl_c_ends_it_loudly(self) -> None:
        def stop(_cloud, _t):
            os.kill(os.getpid(), signal.SIGHUP)

        ended, out = self.run_launcher(stop)
        self.assertEqual(ended, 128 + signal.SIGHUP)
        self.assertEqual(list(self.cloud.pods), ["pod1"])
        self.assertRegex(out, r"stopped by SIGHUP, but pod pod1 goes on and is billing\. .*terminates itself")
        ended, out = self.run_launcher(lambda _cloud, _t: _ctrl_c(None, None))
        self.assertIsInstance(ended, KeyboardInterrupt)
        self.assertEqual(self.cloud.pods, {})
        self.assertIn("The job on pod pod1 was still running: what it had not saved yet is lost", out)

    def test_lost_results_are_never_a_success(self) -> None:
        ended, out = self.run_launcher(lambda _cloud, _t: "DONE:0\nUPLOAD_FAILED:-5")
        self.assertNotEqual(ended, 0)
        self.assertEqual(self.cloud.pods, {})
        self.assertIn("could not upload its results", out)

    def test_one_wrong_answer_about_the_pod_does_not_end_the_job(self) -> None:
        for blip in (None, {"id": "pod1", "desiredStatus": "RUNNING", "runtime": None}):
            with self.subTest(blip):

                def state(cloud, t, blip=blip):
                    if 500 < t < 600:
                        cloud.blips = [blip]
                    return "DONE:0" if t > 3000 else "working"

                ended, _ = self.run_launcher(state)
                self.assertEqual(ended, 0)
                self.assertGreater(self.cloud.now - self.launched_at, 3000)

    def test_pod_that_vanished_is_not_a_success(self) -> None:
        def vanish(cloud, _t):
            cloud.pods.clear()
            return "working"

        ended, out = self.run_launcher(vanish)
        self.assertNotEqual(ended, 0)
        self.assertIn("exit code was never read", out)


class EvalEndOfJobTest(EndOfJobChecks, RemoteJobCase):
    module = "runpod_v3_eval"
    results = {
        "runs/v3_bugopt/eval_out/he_direct/a.jsonl": "v3_runs/eval_ckpt_600/he_direct/a.jsonl",
        "runs/v3_bugopt/eval_out/b.jsonl": "v3_runs/eval_ckpt_600/b.jsonl",
    }
    log = "v3_runs/eval_ckpt_600/eval_pod.log"

    # The rest of the shared helper (exit_trap, JobWatch), checked once with this launcher.
    def test_pod_is_kept_for_a_bounded_time_only(self) -> None:
        pod = self.pod()
        pod.hub_up_at(10**9)
        pod.run_job(self.work() + "exit 0")
        self.assertEqual(pod.events, ["terminate pod1"], pod.output)
        self.assertGreater(pod.elapsed, 7200)
        self.assertLess(pod.elapsed, 7200 + 900)
        self.assertRegex(pod.bash(self.poll_cmd).stdout, r"DONE:0\nUPLOAD_FAILED:-\d+")

    def test_disk_space_is_kept_for_the_end_of_the_job(self) -> None:
        pod = self.pod()
        pod.stub("head", 'echo "$@" > "$BOX/head"; echo reserve')
        pod.run_job('[ -s /workspace/.lq_reserve ] && echo kept > "$BOX/seen"; exit 0')
        self.assertTrue((pod.box / "seen").exists())
        self.assertEqual((pod.box / "head").read_text(), "-c 256M /dev/urandom\n")
        self.assertFalse((pod.ws / ".lq_reserve").exists())

    def test_job_that_ignores_its_time_limit_is_killed(self) -> None:
        # At the limit `timeout` sends SIGTERM once; bash acts on it only when its child has ended.
        pod = self.pod()
        pod.watchdog = True
        pod.run_job(
            self.work() + "( /bin/sleep 0.3; kill -TERM $$ ) &\n"
            "python3 -c 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(40)'"
        )
        self.assertEqual(len(pod.events), len(self.results) + 2, pod.output)
        self.assertEqual(pod.events[-1], "terminate pod1")
        self.assertEqual(pod.read(f"{self.job}.rc"), "143")
        self.assertGreater(pod.elapsed, 90 * 60 + 300)
        self.assertLess(pod.elapsed, 90 * 60 + 900)

    def test_pod_never_stops_trying_to_terminate_itself(self) -> None:
        pod = self.pod()
        pod.runpod_up_at(6 * 3600)
        pod.run_job("exit 1")
        self.assertEqual(pod.events[-1:], ["terminate pod1"], pod.output)
        self.assertLess(pod.elapsed, 6 * 3600 + 900)
        self.assertIn("STILL BILLING", pod.output)

    def test_job_without_results_does_not_hold_the_pod(self) -> None:
        pod = self.pod()
        pod.hub_up_at(10**9)
        pod.run_job("exit 1")
        self.assertEqual(pod.events, ["terminate pod1"], pod.output)
        self.assertLess(pod.elapsed, 600)

    def test_launcher_terminates_the_pod_once_a_later_upload_worked(self) -> None:
        ended, out = self.run_launcher(lambda _cloud, t: "DONE:0" if t > 6000 else "UPLOAD_FAILED:7000")
        self.assertEqual(ended, 0)
        self.assertEqual(self.cloud.pods, {})
        self.assertIn("uploaded its results after all", out)

    def test_launcher_that_slept_past_its_deadline_looks_before_it_terminates(self) -> None:
        looks = []

        def state(cloud, _t):
            looks.append(1)
            if len(looks) == 1:
                cloud.now += 10**6  # the laptop sleeps
                return "working"
            if len(looks) < 12:
                raise subprocess.TimeoutExpired("ssh", 30)  # Wi-Fi is not back yet
            if len(looks) < 40:
                return "UPLOAD_FAILED:5000"
            return "DONE:0"

        ended, _ = self.run_launcher(state)
        self.assertEqual((ended, len(looks)), (0, 40))

    def test_pod_that_another_launcher_has_attached_to_is_left_to_it(self) -> None:
        ended, out = self.run_launcher(lambda _cloud, _t: "TAKEN_OVER:1\nDONE:0")
        self.assertNotEqual(ended, 0)
        self.assertEqual(list(self.cloud.pods), ["pod1"])
        self.assertIn("Another launcher has attached to pod pod1", out)

    def test_pod_that_cannot_be_reached_is_terminated_at_last(self) -> None:
        def unreachable(_cloud, _t):
            raise subprocess.TimeoutExpired("ssh", 30)

        ended, _ = self.run_launcher(unreachable)
        self.assertNotEqual(ended, 0)
        self.assertEqual(self.cloud.pods, {})
        # 90 min for the job, 45 to upload, 2 h that the pod keeps its results, and some slack
        self.assertLess(self.cloud.now - self.launched_at, (90 + 45 + 120 + 25) * 60)

    def test_pod_that_never_finishes_is_terminated(self) -> None:
        ended, out = self.run_launcher(lambda _cloud, _t: "working")
        self.assertNotEqual(ended, 0)
        self.assertEqual(self.cloud.pods, {})
        self.assertIn("did not finish", out)


# A run that was started earlier on the same pod: its exit trap would terminate the pod.
OLD_RUN = """
trap 'echo old trap ran >> "$BOX/events"' EXIT
python3 -c '
import os, signal, sys, time
def stop(*_):
    open(os.environ["BOX"] + "/events", "a").write("old eval stopped cleanly\\n")
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
open(os.environ["BOX"] + "/old_started", "w").close()
time.sleep(60)
' eval_public_coding.py
"""


@unittest.skipUnless(sys.platform == "linux", "stops processes the way the Linux pod does")
class AttachTest(RemoteJobCase):
    module = "runpod_v3_eval"
    argv = ("--attach-pod-id", "podA", "--attach-host", "192.0.2.1", "--attach-port", "2222")
    existing_pods = ("podA",)

    def test_exit_code_of_an_earlier_run_is_not_taken_for_this_one(self) -> None:
        pod = self.pod()
        (pod.ws / "eval.rc").write_text("0\n")
        self.assertNotIn("DONE", pod.bash(self.poll_cmd).stdout)

    def test_earlier_run_is_stopped_without_its_exit_trap(self) -> None:
        pod = self.pod()
        old = pod.ws / "run_eval_r0123abcd.sh"
        old.write_text(pod.local(OLD_RUN))
        env = {**os.environ, "BOX": str(pod.box), "PATH": f"{pod.box}/bin:/usr/bin:/bin"}
        self.addCleanup(self.stop_runs, pod)
        proc = subprocess.Popen(["timeout", "--signal=TERM", "50", "bash", str(old)], env=env)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        for _ in range(100):
            if (pod.box / "old_started").exists():
                break
            REAL_RUN(["/bin/sleep", "0.05"])
        launch = pod.bash(self.launch_cmd)  # the real launch, with the script text in the shell's arguments
        self.assertGreaterEqual(launch.returncode, 0, "the new run killed the shell that launched it")
        for _ in range(200):  # the new run ends at once: the fake Hub has no model to download
            if "terminate pod1" in pod.events:
                break
            REAL_RUN(["/bin/sleep", "0.05"])
        self.assertEqual(
            pod.events,
            ["old eval stopped cleanly", f"upload {EvalEndOfJobTest.log} rc_written=False", "terminate pod1"],
        )
        self.assertIsNotNone(proc.wait(timeout=5))
        old_poll = self.poll_cmd.replace(self.job, "eval_r0123abcd")
        self.assertIn("TAKEN_OVER:1", pod.bash(old_poll).stdout)
        self.assertNotIn("TAKEN_OVER", pod.bash(self.poll_cmd).stdout)

    def stop_runs(self, pod: FakePod) -> None:
        """Kill what is left of the detached run before its folder disappears."""
        found = REAL_RUN(["pgrep", "-f", str(pod.ws / "run_eval")], capture_output=True, text=True).stdout
        for pid in found.split():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid), signal.SIGKILL)

    def test_attached_pod_survives_a_launch_that_failed(self) -> None:
        self.cloud.pods["podA"] = {"id": "podA", "name": "mine"}
        self.cloud.on_ssh = lambda _cloud, _cmd: (255, "")
        ended, out = self.launch(self.module, *self.argv, "--local-out", str(self.tmp / "out"))
        self.assertNotEqual(ended, 0)
        self.assertIn("podA", self.cloud.pods)
        self.assertRegex(out, r"\[CRITICAL\] .*podA.*still running")


class RlvrEndOfJobTest(EndOfJobChecks, RemoteJobCase):
    module = "runpod_v3_rlvr"
    results = {
        "runs/v3_bugopt/stage2_rlvr/ckpt_final.safetensors": "v3_runs/stage2_rlvr/ckpt_final.safetensors",
        "runs/v3_bugopt/drafter_final/model-mtp.safetensors": "v3_runs/drafter_final/model-mtp.safetensors",
    }
    log = "v3_runs/stage2_rlvr/rlvr_pod.log"


class V41EndOfJobTest(EndOfJobChecks, RemoteJobCase):
    module = "runpod_v41_smart"
    results = {
        "runs/v41_progressive/stage1_sft900/ckpt_best.safetensors": "v41_progressive/runs/stage1_sft900/ckpt_best.safetensors",
        "runs/v4_open_channel/eval_6arm/a.jsonl": "v4_open_channel/runs/eval_6arm/a.jsonl",
    }
    log = "v41_progressive/v41_pipeline.log"


class EvalOnlyChecks(EndOfJobChecks):
    """The pod downloads a checkpoint; a training pod can publish a newer one before this pod ends."""

    downloaded = ""

    def work(self) -> str:
        return super().work() + f"mkdir -p {Path(self.downloaded).parent}; echo old > {self.downloaded}\n"

    def test_last_sync_of_the_job_leaves_the_checkpoint_out(self) -> None:
        pod = self.pod()
        folder = "/".join(self.downloaded.split("/")[:2])
        pod.run_job(self.work() + f"trap - EXIT\nsync_hf_dir {folder} dest")
        self.assertTrue(pod.events, pod.output)
        self.assertEqual([e for e in pod.events if "ckpt" in e], [])


class V41EvalOnlyEndOfJobTest(EvalOnlyChecks, RemoteJobCase):
    module = "runpod_v41_smart"
    argv = ("--eval-only",)
    downloaded = "runs/v41_progressive/stage1_sft900/ckpt_best.safetensors"
    results = {
        "runs/v41_progressive/SCORECARD_V41.md": "v41_progressive/runs/SCORECARD_V41.md",
        "runs/v41_progressive/drafter_v41/m.safetensors": "v41_progressive/runs/drafter_v41/m.safetensors",
        "runs/v4_open_channel/eval_6arm/a.jsonl": "v4_open_channel/runs/eval_6arm/a.jsonl",
    }
    log = "v41_progressive/v41_pipeline.log"


class V4EndOfJobTest(EndOfJobChecks, RemoteJobCase):
    module = "runpod_v4_open_channel"
    results = {
        "runs/v4_open_channel/stage3_rlvr/ckpt_50.safetensors": "v4_open_channel/runs/stage3_rlvr/ckpt_50.safetensors",
        "runs/v4_open_channel/eval_6arm/a.jsonl": "v4_open_channel/runs/eval_6arm/a.jsonl",
    }
    log = "v4_open_channel/v4_pipeline.log"


class V4Stage4EndOfJobTest(EndOfJobChecks, RemoteJobCase):
    module = "runpod_v4_open_channel"
    argv = ("--only-stage4", "--shard-tag", "s1")
    results = {
        "runs/v4_open_channel/eval_6arm/a.jsonl": "v4_open_channel/runs/eval_6arm/a.jsonl",
        "runs/v4_open_channel/drafter_v4/m.safetensors": "v4_open_channel/runs/drafter_v4/m.safetensors",
    }
    log = "v4_open_channel/v4_pipeline_s1.log"


class TrainEndOfJobTest(EndOfJobChecks, RemoteJobCase):
    module = "runpod_v3_train"
    results = {
        "runs/v3_bugopt/stage1b_4k/ckpt_600.safetensors": "v3_runs/stage1b_4k/ckpt_600.safetensors",
        "runs/v3_bugopt/drafter_stage1/m.safetensors": "v3_runs/drafter_stage1/m.safetensors",
    }
    log = "v3_runs/train_pod_1b.log"


class UncappedEndOfJobTest(EndOfJobChecks, RemoteJobCase):
    module = "runpod_vllm_uncapped"

    @property
    def results(self) -> dict[str, str]:
        out = str(self.tmp / "out").lstrip("/")  # the runner uses its --local-out as the folder name on the pod too
        return {f"{out}/a_T2.jsonl": "v3_runs/vllm_eval_stage1a_80k/a_T2.jsonl"}

    log = "v3_runs/vllm_eval_stage1a_80k/vllm_uncapped_80k.log"


class GridEndOfJobTest(EndOfJobChecks, RemoteJobCase):
    module = "runpod_vllm_grid"
    argv = ("--only-base-t1",)
    results = {
        "runs/v3_bugopt/vllm_eval_stage1a_600/a.jsonl": "v3_runs/vllm_eval_stage1a_600/a.jsonl",
    }
    log = "v3_runs/vllm_eval_stage1a_600/vllm_grid_base_T1.log"

    def test_sequential_run_gets_the_time_that_its_pod_was_given(self) -> None:
        self.argv = ("--sequential", "--max-mins", "75")  # the pod runs for up to 150 minutes
        ended, _ = self.run_launcher(lambda _cloud, t: "DONE:0" if t > 140 * 60 else "[smoke T=2] ok")
        self.assertEqual(ended, 0)
        self.assertGreater(self.cloud.now - self.launched_at, 140 * 60)
        self.assertEqual(self.cloud.pods, {})


class Qwen4EndOfJobTest(EndOfJobChecks, RemoteJobCase):
    module = "runpod_qwen4_35b_smart"
    results = {
        "data/qwen4_35b_traces/a.jsonl": "qwen4_35b_v41/data/a.jsonl",
        "runs/qwen4_35b_v41/stage2_sft/ckpt_best.safetensors": "qwen4_35b_v41/runs/stage2_sft/ckpt_best.safetensors",
    }
    log = "qwen4_35b_v41/qwen4_pipeline.log"

    def test_script_of_a_hot_upgrade_ends_the_same_way(self) -> None:
        pod = self.pod()
        first = self.script
        self.argv = ("--upgrade-live-pod", "192.0.2.1:2222")
        self.run_launcher(lambda _cloud, _t: "")
        self.assertNotEqual(self.script, first)
        self.assertLess(self.launch_cmd.index("sleep 7200\nlq_terminate"), self.launch_cmd.index("kill -9"))
        pod.script = self.script
        pod.run_job(self.work() + "exit 7")
        ckpt = "runs/qwen4_35b_v41/stage2_sft/ckpt_best.safetensors"
        uploads = [f"upload {dest} rc_written=False" for dest in (self.results[ckpt], self.log)]
        self.assertEqual(pod.events, [*uploads, "terminate pod1"], pod.output)
        self.assertEqual(pod.read("qwen4_pipeline.rc"), "7")

    def test_step_options_that_nothing_reads_are_refused(self) -> None:
        for option in ("--steps-phase-a", "--steps-phase-b", "--rlvr-prompts", "--steps-rlvr"):
            ended, _ = self.launch(self.module, option, "10", "--local-out", str(self.tmp / "out"))
            self.assertEqual((ended, self.cloud.created), (2, []), option)


class Qwen4EvalOnlyEndOfJobTest(EvalOnlyChecks, RemoteJobCase):
    module = "runpod_qwen4_35b_smart"
    argv = ("--eval-only",)
    downloaded = "runs/qwen4_35b_v41/stage2_sft/ckpt_best_alesha_v3.safetensors"
    results = {
        "runs/qwen4_35b_v41/SCORECARD_QWEN4_35B.md": "qwen4_35b_v41/runs/SCORECARD_QWEN4_35B.md",
        "runs/qwen4_35b_v41/eval_6arm/a.jsonl": "qwen4_35b_v41/runs/eval_6arm/a.jsonl",
    }
    log = "qwen4_35b_v41/qwen4_pipeline.log"


class Qwen4WaitForCheckpointTest(RemoteJobCase):
    """`--eval-only --wait-for-hf-ckpt` scores the training that runs beside it, not an earlier one."""

    module = "runpod_qwen4_35b_smart"
    argv = ("--eval-only", "--wait-for-hf-ckpt")
    folder = "runs/qwen4_35b_v41/stage2_sft"

    def publish(self, pod: FakePod, ckpt: str, finished: float | None, *, mark_of: str = "") -> None:
        """Puts a checkpoint on the fake Hugging Face, with the marker that the training script writes."""
        hub = pod.box / "hub/qwen4_35b_v41/runs/stage2_sft"
        hub.mkdir(parents=True, exist_ok=True)
        (hub / "ckpt_best_alesha_v3.safetensors").write_text(ckpt)
        (hub / "ckpt_best_alesha_v3.json").write_text("{}")
        if finished:
            mark = {"finished": finished, "stem": "ckpt_best_alesha_v3",
                    "sha256": hashlib.sha256((mark_of or ckpt).encode()).hexdigest()}
            (hub / "sft_finished.json").write_text(json.dumps(mark))

    def wait(self, pod: FakePod) -> str | None:
        start = self.script.index('  echo "=== Waiting for completed')
        done = pod.bash("cd /workspace/loopedqwen\n" + self.script[start:self.script.index("  if [ -f ", start)])
        self.output = done.stdout + done.stderr
        return pod.read(f"loopedqwen/{self.folder}/ckpt_best_alesha_v3.safetensors")

    def test_checkpoint_of_an_earlier_run_is_not_taken(self) -> None:
        pod = self.pod()
        for finished in (None, 999_000):  # a run without the marker, and one that ended before the launch
            self.publish(pod, "old", finished)
            self.assertIsNone(self.wait(pod))
            self.assertIn("TimeoutError", self.output)
        self.publish(pod, "half", 1_000_500, mark_of="new")  # overwritten by somebody else since
        self.assertIsNone(self.wait(pod))
        self.publish(pod, "new", 1_000_500)
        self.assertEqual(self.wait(pod), "new", self.output)

    def test_without_waiting_the_checkpoint_that_is_there_is_taken(self) -> None:
        self.argv = ("--eval-only",)
        pod = self.pod()
        self.publish(pod, "old", None)
        self.assertEqual(self.wait(pod), "old", self.output)

    def test_training_marks_the_checkpoint_that_it_publishes(self) -> None:
        self.argv = ()
        pod = self.pod()
        mark = importlib.import_module(self.module).MARK_SFT_FINISHED
        for argv in ((), ("--upgrade-live-pod", "192.0.2.1:2222")):
            self.argv = argv
            self.run_launcher(lambda _cloud, _t: "DONE:0")
            self.assertIn(mark + f'sync_hf_dir "{self.folder}"', self.script)
        ckpt = f"{self.folder}/ckpt_best_alesha_v3.safetensors"
        done = pod.bash(f"cd /workspace/loopedqwen; mkdir -p {self.folder}; printf new > {ckpt}\nQ4_SFT_BEST={ckpt}\n{mark}")
        got = json.loads(pod.read(f"loopedqwen/{self.folder}/sft_finished.json") or "{}")
        self.assertEqual(got.get("stem"), "ckpt_best_alesha_v3", done.stderr)
        self.assertEqual(got["sha256"], hashlib.sha256(b"new").hexdigest())
        self.assertGreater(got["finished"], 1_700_000_000)


class ZeroTrainFinalSyncTest(ZeroTrainCase, RemoteJobCase):
    """This suite uploads nothing: the launcher pulls the results with tar and scp."""

    def setUp(self) -> None:
        super().setUp()
        self.out = self.tmp / "out"
        self.finished_after = 3000.0
        self.tar_rc = lambda t: 0  # result of the remote tar, t seconds after the suite has ended
        self.scp_rc = lambda t: 0
        self.unpack_rc = 0
        self.suite_rc = "0"
        self.launched_at = None
        self.during_suite = lambda: None
        self.cloud.on_ssh, self.cloud.on_scp = self.on_ssh, self.on_scp
        run = self.cloud._run
        self.cloud._run = lambda argv, timeout: self.unpack() if argv[0] == "tar" else run(argv, timeout)

    def since_end(self) -> float:
        return self.cloud.now - self.launched_at - self.finished_after

    def on_ssh(self, cloud, cmd):
        if "LAUNCHED_PID" in cmd:
            self.launched_at = cloud.now
        elif "test -f /workspace/results_zero_train/suite.rc" in cmd:
            self.during_suite()
            return (0 if self.since_end() >= 0 else 1), ""
        elif "tar -C /workspace" in cmd:
            self.tar_cmd = cmd
            rc = self.tar_rc(self.since_end())
            return (0 if "|| true" in cmd else rc), ""
        return 0, ""

    def on_scp(self, _cloud, argv):
        if "sync" not in argv[-2]:
            if argv[-1].endswith("run_zero_train_suite.sh"):
                self.script = Path(argv[-2]).read_text()
            return 0
        rc = self.scp_rc(self.since_end())
        if rc == 0:
            Path(argv[-1]).write_text("archive")
        return rc

    def unpack(self):
        if self.unpack_rc == 0 and self.since_end() >= 0 and self.suite_rc is not None:
            (self.out / "results_zero_train").mkdir(parents=True, exist_ok=True)
            (self.out / "results_zero_train/suite.rc").write_text(self.suite_rc)
        return self.unpack_rc, ""

    def run_suite(self) -> tuple[object, str]:
        return self.launch("runpod_qwen4_zero_train_suite", "--local-out", str(self.out))

    def test_final_sync_is_retried_until_it_worked(self) -> None:
        def slow_link(t):
            if 0 <= t < 900:
                raise subprocess.TimeoutExpired("scp", 90)
            return 0

        for name, fault in (("tar_rc", lambda t: 2 if 0 <= t < 900 else 0), ("scp_rc", slow_link)):
            with self.subTest(name), mock.patch.object(self, name, fault):
                ended, _ = self.run_suite()
                self.assertEqual(ended, 0)
                self.assertGreaterEqual(self.since_end(), 900)
                self.assertEqual(self.cloud.pods, {})

    def test_lost_results_are_never_a_success(self) -> None:
        cases = {"tar_rc": lambda t: 2, "scp_rc": lambda t: 1, "unpack_rc": 2, "suite_rc": None}
        for name, fault in cases.items():
            with self.subTest(name), mock.patch.object(self, name, fault):
                ended, _ = self.run_suite()
                self.assertIsInstance(ended, RuntimeError)
                self.assertEqual(self.cloud.pods, {})
                self.assertLess(self.since_end(), 45 * 60)

    def test_exit_code_of_an_earlier_run_is_not_taken_for_this_one(self) -> None:
        (self.out / "results_zero_train").mkdir(parents=True)
        (self.out / "results_zero_train/suite.rc").write_text("0")

        def vanish(cloud):
            if self.launched_at is not None and cloud.now > self.launched_at + 600:
                cloud.pods.clear()

        self.cloud.on_sleep = vanish
        ended, out = self.run_suite()
        self.assertIsInstance(ended, RuntimeError)
        self.assertIn("gone before its final results were pulled", out)

    def test_ctrl_c_during_the_final_sync_leaves_the_pod_alone(self) -> None:
        def ctrl_c(t):
            if t >= 0:
                raise KeyboardInterrupt
            return 0

        self.scp_rc = ctrl_c
        ended, out = self.run_suite()
        self.assertIsInstance(ended, KeyboardInterrupt)
        self.assertEqual(len(self.cloud.pods), 1)
        self.assertRegex(out.splitlines()[-1], r"not pulled yet.*scp -r -P 2222 root@192.0.2.1")

    def test_signal_during_the_suite_leaves_it_to_the_pod(self) -> None:
        self.during_suite = lambda: os.kill(os.getpid(), signal.SIGTERM)
        ended, out = self.run_suite()
        self.assertEqual(ended, 128 + signal.SIGTERM)
        self.assertEqual(len(self.cloud.pods), 1)
        self.assertRegex(out, r"goes on and is billing.*Copy the results before: scp -r -P 2222 root@192.0.2.1")

    def test_remote_tar_reports_whether_it_worked(self) -> None:
        self.run_suite()
        pod = FakePod(self.tmp / "box", self.script)
        cmd = self.tar_cmd.replace("/tmp/zero", f"{pod.ws}/zero")
        self.assertNotEqual(pod.bash(cmd).returncode, 0)  # nothing there to pack
        pod.bash("mkdir /workspace/results_zero_train; echo 0 > /workspace/results_zero_train/suite.rc")
        pod.bash("echo log > /workspace/zero_train_suite.log")
        self.assertEqual(pod.bash(cmd).returncode, 0)
        self.assertIn("results_zero_train/suite.rc", pod.bash("tar -tzf /workspace/zero_*.tgz").stdout)

    def test_budget_watchdog_ends_the_run_also_when_the_sync_fails(self) -> None:
        self.finished_after, self.scp_rc = 10**9, lambda t: 1
        ended, _ = self.run_suite()
        self.assertIsInstance(ended, RuntimeError)
        self.assertEqual(self.cloud.pods, {})
        hours = (self.cloud.now - self.launched_at) / 3600
        self.assertLess(hours * 3.0, 25 + 1)

    def test_watchdog_ends_the_pod_when_the_shell_of_the_suite_was_killed(self) -> None:
        self.run_suite()
        pod = FakePod(self.tmp / "box", self.script)
        pod.watchdog = True
        pod.run_job("kill -KILL $$")
        self.assertEqual(pod.read("results_zero_train/suite.rc"), "137", pod.output)
        self.assertEqual(pod.events, ["terminate pod1"], pod.output)

    def test_pod_waits_for_the_launcher_and_then_terminates_itself(self) -> None:
        self.run_suite()
        for name, body in (("done", "exit 7"), ("time limit fires during the wait", "touch $BOX/term_me; exit 7")):
            with self.subTest(name):
                self.boxes += 1
                pod = FakePod(self.tmp / f"box{self.boxes}", self.script)
                pod.stub(
                    "sleep",
                    'echo $(( $(cat "$BOX/clock") + $1 )) > "$BOX/clock"\n'
                    'if [ -f "$BOX/term_me" ]; then rm "$BOX/term_me"; kill -TERM $PPID; fi',
                )
                pod.run_job(body)
                self.assertEqual(pod.read("results_zero_train/suite.rc"), "7", pod.output)
                self.assertEqual(pod.events, ["terminate pod1"], pod.output)
                self.assertGreaterEqual(pod.elapsed, 45 * 60)
                self.assertLess(pod.elapsed, 60 * 60)


if __name__ == "__main__":
    unittest.main()
