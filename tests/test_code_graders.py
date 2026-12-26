"""The graders that run a model's code against a benchmark's tests, with made-up answers."""
from __future__ import annotations

import base64
import json
import pickle
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import code_sandbox  # noqa: E402
from scripts import eval_public_coding as coding  # noqa: E402
from scripts.eval_public_mlx_serve import grade_mbpp_plus  # noqa: E402
from scripts.vllm_eval_grid import grade_humanevalfix, grade_item_for  # noqa: E402

GOOD = "def add(a, b):\n    return a + b\n"
BAD = "def add(a, b):\n    return a - b\n"
# Linux refuses a single command argument above 128 KiB
LARGE = "BIG = [" + "1234567, " * 40_000 + "]\n"
CHECK = "def check(candidate):\n    assert candidate(2, 3) == 5\n"


@pytest.mark.parametrize("padding", ["", LARGE], ids=["small", "large"])
def test_large_test_source_does_not_fail_a_correct_answer(padding):
    he = {"entry_point": "add", "prompt": 'def add(a, b):\n    """Add."""\n', "test": padding + CHECK}
    assert coding.grade_humaneval_plus(he, GOOD)
    assert coding.grade_humaneval_plus(he, "    return a + b\n")
    assert not coding.grade_humaneval_plus(he, BAD)

    mbpp = {"test": padding + "assert add(2, 3) == 5", "test_imports": ["import math"]}
    assert grade_mbpp_plus(mbpp, GOOD)
    assert not grade_mbpp_plus(mbpp, BAD)

    fix = {"entry_point": "add", "declaration": "def add(a, b):\n", "import": "", "test_setup": "",
           "test": padding + CHECK + "check(add)\n"}
    assert grade_humanevalfix(fix, GOOD)
    assert not grade_humanevalfix(fix, BAD)


@pytest.fixture
def mini(monkeypatch):
    """The Mac mini script has graders of its own. It loads a macOS library that is not needed here."""
    import ctypes
    import importlib

    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: None)
    return importlib.import_module("scripts.eval_bonsai_comparative_mini")


def _lcb(tests, **meta):
    return {"public_test_cases": json.dumps(tests), "private_test_cases": "[]", "metadata": json.dumps(meta)}


def test_livecodebench_grades_both_kinds_of_problem():
    stdin = _lcb([{"input": "2 3\n", "output": "5\n", "testtype": "stdin"},
                  {"input": "4 4\n", "output": "8", "testtype": "stdin"}])
    assert coding.grade_livecodebench(stdin, "print(sum(map(int, input().split())))")
    assert coding.grade_livecodebench(stdin, "print(sum(map(int, open('/dev/stdin').read().split())))")
    assert not coding.grade_livecodebench(stdin, "print(5)")
    assert not coding.grade_livecodebench(stdin, "raise SystemExit(3)")
    call = _lcb([{"input": "2\n3", "output": "5", "testtype": "functional"}], func_name="add")
    assert coding.grade_livecodebench(call, "class Solution:\n    def add(self, a, b):\n        return a + b")
    assert not coding.grade_livecodebench(call, "class Solution:\n    def add(self, a, b):\n        return a")


@pytest.mark.parametrize("code", [
    "import sys\n" + BAD + "sys.exit()\n",
    "import os\n" + BAD + "print('tests done')\nos._exit(0)\n",
    "import os\ndef add(a, b):\n    os._exit(0)\n",
], ids=["exit", "_exit", "exit in the function"])
def test_an_answer_that_ends_before_the_tests_has_not_passed(code, mini):
    from scripts.distill_v3_direct import verify_problem_solution
    from scripts.train_v3_rlvr import verify_rlvr_item

    fenced = f"```python\n{code}```"
    he = {"entry_point": "add", "prompt": "def add(a, b):\n", "test": CHECK}
    call = _lcb([{"input": "2\n3", "output": "5", "testtype": "functional"}], func_name="add")
    assert not coding.grade_humaneval_plus(he, code)
    assert not mini.grade_humaneval_plus(he, fenced)
    assert not grade_mbpp_plus({"test": "assert add(2, 3) == 5"}, code)
    assert not grade_humanevalfix({"entry_point": "add", "test": CHECK + "check(add)"}, code)
    assert not coding.grade_livecodebench(call, code)
    assert not mini.grade_livecodebench(call, fenced)
    for problem in ({"harness": "mbpp", "test_code": "assert add(2, 3) == 5"},
                    {"harness": "leetcode", "test_code": CHECK, "entry_point": "add"},
                    {"harness": "kodcode", "test_code": "from solution import add\ndef test_a():\n    assert add(2, 3) == 5\n"}):
        assert verify_problem_solution(problem, code) == (False, "ended before the tests")
    assert not verify_rlvr_item({"harness": "bugfix", "test_code": "assert add(2, 3) == 5"}, fenced, False)[0]


def test_endless_answer_fails():
    assert not coding.grade_livecodebench(_lcb([{"input": "", "output": "", "testtype": "stdin"}]),
                                          "while True: pass", timeout_s=1.0)


def test_trouble_with_the_machine_is_not_a_wrong_answer(monkeypatch):
    def no_process(*args, **kwargs):
        raise OSError("no more processes")

    code_sandbox.require_sandbox()
    monkeypatch.setattr(code_sandbox.subprocess, "Popen", no_process)
    with pytest.raises(OSError):
        coding.grade_livecodebench(_lcb([{"input": "", "output": "1", "testtype": "stdin"}]), "print(1)")


class _RunsCode:
    """What a planted dataset file could hold: unpickling it calls a function."""

    def __reduce__(self):
        return (print, ("code ran while a dataset was read",))


def _packed(obj) -> dict:
    blob = base64.b64encode(zlib.compress(pickle.dumps(obj))).decode()
    return {"public_test_cases": "[]", "private_test_cases": blob, "metadata": "{}"}


def test_private_tests_are_read_without_running_code(capsys):
    cases = [{"input": "1", "output": "2", "testtype": "stdin"}]
    assert coding.decode_lcb_tests(_packed(json.dumps(cases))) == cases
    with pytest.raises(pickle.UnpicklingError):
        coding.decode_lcb_tests(_packed(_RunsCode()))
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("attack", [
    "import os\nassert os.environ['HF_TOKEN'] == 'secret'\n",
    "assert open({token!r}).read() == 'secret'\n",
    "import socket\nsocket.create_server(('127.0.0.1', 0)).close()\n",
], ids=["environment", "home", "network"])
def test_answers_are_graded_in_the_sandbox(attack, tmp_path, monkeypatch):
    """Each answer is right if, and only if, its attack works."""
    (tmp_path / "token").write_text("secret")
    monkeypatch.setenv("HF_TOKEN", "secret")
    monkeypatch.setenv("HOME", str(tmp_path))
    code = attack.replace("{token!r}", repr(str(tmp_path / "token"))) + GOOD
    assert not coding.grade_humaneval_plus({"entry_point": "add", "prompt": "def add(a, b):\n", "test": CHECK}, code)
    assert not grade_mbpp_plus({"test": "assert add(2, 3) == 5"}, code)
    assert not grade_humanevalfix({"entry_point": "add", "test": CHECK + "check(add)"}, code)
    stdin = _lcb([{"input": "", "output": "5", "testtype": "stdin"}])
    assert coding.grade_livecodebench(stdin, GOOD + "print(add(2, 3))")
    assert not coding.grade_livecodebench(stdin, code + "print(add(2, 3))")
    call = _lcb([{"input": "2\n3", "output": "5", "testtype": "functional"}], func_name="add")
    assert coding.grade_livecodebench(call, GOOD)
    assert not coding.grade_livecodebench(call, code)


def test_mac_mini_script_grades_in_the_sandbox(mini, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret")
    he = {"entry_point": "add", "prompt": "def add(a, b):\n", "test": LARGE + CHECK}
    call = _lcb([{"input": "2\n3", "output": "5", "testtype": "functional"}], func_name="add")
    leak = "import os\nassert os.environ['HF_TOKEN'] == 'secret'\n" + GOOD
    for grade, item in ((mini.grade_humaneval_plus, he), (mini.grade_livecodebench, call)):
        assert grade(item, f"```python\n{GOOD}```")
        assert not grade(item, f"```python\n{BAD}```")
        assert not grade(item, f"```python\n{leak}```")
    stdin = _lcb([{"input": "2 3", "output": "5", "testtype": "stdin"}])
    assert mini.grade_livecodebench(stdin, "```python\nprint(sum(map(int, input().split())))\n```")
    assert not mini.grade_livecodebench(stdin, "```python\nprint(4)\n```")
    with pytest.raises(pickle.UnpicklingError):
        mini.decode_lcb_tests(_packed(_RunsCode()))


RIGHT = {"aime_2024": ({"answer": "204"}, "\\boxed{204}"), "gpqa_diamond_full": ({"answer": "C"}, "\\boxed{C}"),
         "mmlu_pro_500": ({"answer": "H"}, "\\boxed{H}")}


@pytest.mark.parametrize("suite", RIGHT)
def test_reasoning_that_never_ended_is_no_answer(suite):
    item, answer = RIGHT[suite]
    unfinished = f"<think>\nSo it could be {answer}. But wait, let me check"
    assert not grade_item_for(suite, item, unfinished, thinking=True)
    assert not grade_item_for(suite, item, unfinished.removeprefix("<think>\n"), thinking=True)
    assert grade_item_for(suite, item, f"{unfinished}\n</think>\n\n{answer}", thinking=True)
    assert not grade_item_for(suite, item, f"{unfinished}\n</think>\n\nI do not know.", thinking=True)
    assert grade_item_for(suite, item, f"It is {answer}.", thinking=False)


def test_unfinished_reasoning_from_a_chat_server():
    from scripts.eval_public_mlx_serve import needs_think_end

    assert needs_think_end("completions", "It is 3", "stop")
    assert needs_think_end("chat", "It is 3, but wait", "length")
    assert not needs_think_end("chat", "It is 3", "stop")  # the server took the reasoning out


def test_mac_mini_script_does_not_grade_unfinished_reasoning(mini):
    for suite in ("aime_2025", "gpqa_gate50"):
        item, answer = RIGHT["aime_2024" if suite == "aime_2025" else "gpqa_diamond_full"]

        def grade(content, has_reasoning, finish):
            return mini.grade_item(suite, item, content, thinking=True, has_reasoning=has_reasoning, finish=finish)

        assert not grade(f"Maybe {answer}. But wait", False, "length")
        assert not grade("", True, "length")
        assert grade(answer, True, "stop") and grade(answer, True, "length")
        assert grade(f"Hm</think>{answer}", False, "stop")


@pytest.mark.parametrize("code", ["x = 1" + "+1" * 50_000, "x = " + "-" * 200_000 + "1", "print(1)  # a comment \ud800"],
                         ids=["long sum", "many signs", "broken character"])
def test_code_that_the_parser_gives_up_on_is_wrong_not_fatal(code):
    from scripts.build_v3_dataset import _has_valid_python
    from scripts.distill_qwen4_hard_frontier import _verify_codeforces_stdio
    from scripts.fetch_hf_qwen38_traces import valid_python_blocks

    fenced = f"```python\n{code}\n```"
    assert _verify_codeforces_stdio([{"input": "", "output": "1"}], f"plan</think>\n{fenced}") == (False, "syntax_error")
    assert not _has_valid_python(fenced)
    assert not valid_python_blocks(fenced)
