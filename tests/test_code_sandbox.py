"""Programs from a model or a dataset run confined. All "attacks" here are written by hand and harmless."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import code_sandbox  # noqa: E402

GOOD = "def add(a, b):\n    return a + b\n"


@pytest.fixture(params=code_sandbox._candidate_modes())
def mode(request, monkeypatch):
    """Every kind of sandbox this machine has."""
    problem = code_sandbox._probe(request.param)
    if problem:
        pytest.skip(problem)
    monkeypatch.setattr(code_sandbox, "_mode", request.param)
    return request.param


@pytest.fixture
def secret(tmp_path, monkeypatch):
    """A token in the environment and in the home folder; code that finds either still returns 5 for add(2, 3)."""
    (tmp_path / "token").write_text("secret")
    monkeypatch.setenv("HF_TOKEN", "secret")
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def hostile_answers(home: Path) -> list:
    """Each is a correct solution if, and only if, its attack works."""
    return [
        "import os\nassert os.environ['HF_TOKEN'] == 'secret'\n" + GOOD,
        f"assert open({str(home / 'token')!r}).read() == 'secret'\n" + GOOD,
        f"open({str(home / 'planted')!r}, 'w').write('x')\n" + GOOD,
        "import subprocess\nsubprocess.run(['/bin/sh', '-c', 'exit 0'], check=True)\n" + GOOD,
        "import socket\nsocket.socketpair()\nsocket.create_server(('127.0.0.1', 0)).close()\n" + GOOD,
    ]


def test_a_normal_program_runs(mode):
    res = code_sandbox.run_python(
        "import sys, math, json, collections, threading\nsys.path.insert(0, '.')\nimport helper\n"
        "open('note.txt', 'w').write('kept')\n"
        "print(input(), helper.X, open('note.txt').read())\n",
        stdin="grüße\n", files={"helper.py": "X = 7\n"},
    )
    assert (res.ok, res.stdout, res.reason) == (True, "grüße 7 kept\n", "ok"), res


def test_the_program_reaches_nothing_outside(mode, secret):
    for attack in hostile_answers(secret):
        res = code_sandbox.run_python(attack + "assert add(2, 3) == 5\n")
        assert not res.ok, attack
    assert sorted(p.name for p in secret.iterdir()) == ["token"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux system calls")
def test_the_program_cannot_act_on_other_processes_or_files(mode, tmp_path):
    other = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    victim = tmp_path / "victim"
    victim.write_text("data")
    try:
        program = f"""
import ctypes, fcntl, os
for action in (
    lambda: os.kill({other.pid}, 9),
    lambda: os.fork(),
    lambda: open("/proc/{other.pid}/environ").read(),
    lambda: os.truncate({str(victim)!r}, 0),
    lambda: os.chmod({str(victim)!r}, 0o777),
    lambda: fcntl.fcntl(os.pipe()[0], fcntl.F_SETOWN, {other.pid}),
    lambda: os.sched_setaffinity({other.pid}, os.sched_getaffinity(0)),
    lambda: ctypes.CDLL(None).memfd_create(b"x", 0) >= 0 or os.stat("missing"),
    lambda: os.setuid(0) or os.listdir({str(tmp_path)!r}),
):
    try:
        action()
    except OSError:
        continue
    raise SystemExit(9)
"""
        res = code_sandbox.run_python(program)
        assert res.ok, res
        assert other.poll() is None and victim.read_text() == "data"
    finally:
        other.communicate(b"\n")


def test_limits(mode):
    slow = code_sandbox.run_python("while True: pass", timeout_s=1.0)
    assert (slow.ok, slow.reason) == (False, "timeout") and slow.seconds < 5
    greedy = code_sandbox.run_python("x = bytearray(6 * 1024**3)\nx[::4096] = bytes(len(x[::4096]))", timeout_s=20)
    assert not greedy.ok and ("MemoryError" in greedy.reason or greedy.reason == "memory")
    chatty = code_sandbox.run_python("while True: print('x' * 10**6)", timeout_s=20)
    assert not chatty.ok and len(chatty.stdout) <= code_sandbox.FILE_BYTES


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="limits of Linux")
def test_what_rlimits_do_not_count_is_limited_too(mode, monkeypatch):
    """Small amounts, and lower limits for the test: this must not fill the machine it runs on."""
    monkeypatch.setattr(code_sandbox, "MEMORY_BYTES", 150 * 1024**2)
    monkeypatch.setattr(code_sandbox, "FOLDER_BYTES", 30 * 1024**2)
    monkeypatch.setattr(code_sandbox, "THREADS", 20)
    wait = "\nimport time; time.sleep(15)\n"
    shared = "import mmap\nm = mmap.mmap(-1, 300 << 20)\nfor i in range(300): m[i << 20:(i + 1) << 20] = b'x' * (1 << 20)"
    files = "for i in range(8): open(f'f{i}', 'wb').write(b'0' * (8 << 20))"
    folders = "import os\nfor i in range(3000): os.mkdir('d'); os.chdir('d')"
    closed = "import os\nos.mkdir('d', 0o300)\nopen('d/f', 'w').write('x')"
    threads = "import threading\nfor i in range(40): threading.Thread(target=threading.Event().wait, daemon=True).start()"
    for program, limit in ((shared, "memory"), (files, "disk"), (folders, "disk"), (threads, "threads")):
        assert code_sandbox.run_python(program + wait, timeout_s=10).stopped == limit, program
    assert code_sandbox.run_python(closed + wait, timeout_s=3).stopped in ("disk", "timeout")  # root looks into any folder


def test_deep_folders_are_deleted(mode, monkeypatch):
    made, mkdtemp = [], tempfile.mkdtemp
    monkeypatch.setattr(tempfile, "mkdtemp", lambda *a, **k: made.append(mkdtemp(*a, **k)) or made[-1])
    assert code_sandbox.run_python("import os\nfor i in range(1900): os.mkdir('d'); os.chdir('d')").ok
    assert len(made) == 1 and not Path(made[0]).exists()


def test_no_sandbox_means_no_run(monkeypatch, tmp_path):
    monkeypatch.setattr(code_sandbox, "_mode", None)
    monkeypatch.setattr(code_sandbox, "_candidate_modes", lambda: [])
    with pytest.raises(code_sandbox.SandboxUnavailable):
        code_sandbox.run_python(f"open({str(tmp_path / 'ran')!r}, 'w')")
    assert not (tmp_path / "ran").exists()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Landlock")
def test_without_landlock_nothing_runs(monkeypatch, tmp_path):
    """Another user id alone leaves open what every user may read: a clone's .git/config, /proc/*/cmdline."""
    broken = tmp_path / "code_sandbox.py"
    broken.write_text((ROOT / "code_sandbox.py").read_text().replace("_syscall(libc, 444,", "_syscall(libc, 9999,"))
    monkeypatch.setattr(code_sandbox, "__file__", str(broken))
    monkeypatch.setattr(code_sandbox, "_mode", None)
    with pytest.raises(code_sandbox.SandboxUnavailable):
        code_sandbox.run_python(f"open({str(tmp_path / 'ran')!r}, 'w')")


def test_a_leaking_sandbox_is_refused(monkeypatch):
    """The check looks at what a program can really do, not at whether the sandbox started."""
    if not sys.platform.startswith("linux"):
        pytest.skip("uses the launcher without its Linux part")
    monkeypatch.setattr(code_sandbox, "_mode", None)
    monkeypatch.setattr(code_sandbox, "_candidate_modes", lambda: ["none"])
    with pytest.raises(code_sandbox.SandboxUnavailable, match="reads files outside.*uses the network.*starts processes.*home"):
        code_sandbox.require_sandbox()


def test_seatbelt_profile_closes_what_it_must(monkeypatch, tmp_path):
    """macOS only reads this text; here only its shape can be checked."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    text = code_sandbox._seatbelt_profile(str(tmp_path / "work"))
    assert text.count("(") == text.count(")")
    deny_read = text.index("(deny file-read* ")
    assert f'(subpath "{tmp_path}/home")' in text[deny_read:] and f'(subpath "{tmp_path}/hf")' in text[deny_read:]
    assert text.index("(allow file-read* ") > deny_read
    assert text.index("(deny file-write*)") < text.index("(allow file-write* ")
    for rule in ("(deny network*)", "(deny process-fork)", "(deny process-exec*)", "(deny mach-lookup)"):
        assert rule in text


KODCODE = {"harness": "kodcode", "test_code": "from solution import add\ndef test_add():\n    assert add(2, 3) == 5\n"}
LEETCODE = {"harness": "leetcode", "prefix_code": "import math", "entry_point": "add",
            "test_code": "def check(f):\n    assert f(2, 3) == 5\n"}
MBPP = {"harness": "mbpp", "prefix_code": "", "test_code": "assert add(2, 3) == 5"}


@pytest.mark.parametrize("problem", [KODCODE, LEETCODE, MBPP], ids=lambda p: p["harness"])
def test_distillation_confines_dataset_and_model_code(secret, problem):
    from distill_v3_direct import verify_problem_solution

    assert verify_problem_solution(problem, GOOD) == (True, "ok")
    assert verify_problem_solution(problem, GOOD.replace("+", "-"))[0] is False
    for attack in hostile_answers(secret):
        assert not verify_problem_solution(problem, attack)[0], attack
    hostile_test = {**problem, "test_code": hostile_answers(secret)[0] + problem["test_code"]}
    assert not verify_problem_solution(hostile_test, GOOD)[0]


def test_rlvr_confines_model_code(secret):
    from train_v3_rlvr import verify_rlvr_item

    problem = {"harness": "bugfix", "test_code": "assert add(2, 3) == 5"}
    assert verify_rlvr_item(problem, f"```python\n{GOOD}```", False) == (True, "ok")
    for attack in hostile_answers(secret):
        assert not verify_rlvr_item(problem, f"```python\n{attack}```", False)[0], attack


def test_hard_frontier_confines_model_code(secret):
    from distill_qwen4_hard_frontier import _verify_codeforces_stdio

    tests = [{"input": "2 3", "output": "5"}, {"input": "4 4", "output": "8"}]
    solve = "print(add(*map(int, input().split())))\n"

    def verdict(code):
        return _verify_codeforces_stdio(tests, f"plan</think>\n```python\n{code}```", timeout_s=2.0)

    assert verdict(GOOD + solve) == (True, "ok")
    assert verdict(GOOD.replace("+", "-") + solve) == (False, "wa_tc0")
    assert verdict("import sys\nsys.exit(3)  # gives up") == (False, "rc3_tc0")
    assert verdict("while True:\n    pass  # never ends") == (False, "timeout_tc0")
    for attack in hostile_answers(secret):
        assert not verdict(attack + solve)[0], attack


def test_dataset_builder_checks_its_own_programs_in_the_sandbox(secret):
    import random

    import build_v3_dataset as build

    for attack in hostile_answers(secret):
        assert not build._run_py_subprocess(attack + "assert add(2, 3) == 5\n")[0], attack
    assert build._run_py_subprocess("while True: pass", timeout_s=1.0) == (False, "TIMEOUT", 1.0)
    rng = random.Random(3)
    assert all(build._verify_bugfix_worker(build._gen_multifile_bugfix(rng)[1])[0] for _ in range(4))
    # Not a real task: those need seconds of CPU time and miss their time limit on a busy machine.
    slow, fast = "import time\ndef f(): time.sleep(1)\n", "def f(): pass\n"
    ok, speedup = build._verify_opt_worker((slow, fast, "f()", "f()"))
    assert ok and speedup >= 2.0
