"""Pod life-cycle tests for the RunPod launchers (`scripts/runpod_*.py`).

Nothing real is contacted: `FakeCloud` replaces `curl` (RunPod GraphQL), `ssh`, `scp`
and the clock, and refuses any other command. The launchers run through their own
`main()`.
"""
from __future__ import annotations

import contextlib
import http.server
import importlib
import io
import json
import os
import re
import shutil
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
        self.on_ssh = lambda cloud, cmd: (0, "")
        self.on_scp = lambda cloud, argv: 0
        self.on_sleep = lambda cloud: None

    # -- clock ---------------------------------------------------------------
    def sleep(self, seconds: float) -> None:
        self.now += seconds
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


if __name__ == "__main__":
    unittest.main()
