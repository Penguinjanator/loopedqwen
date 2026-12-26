"""The graders that run a model's code against a benchmark's tests, with made-up answers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import eval_public_coding as coding  # noqa: E402
from scripts.eval_public_mlx_serve import grade_mbpp_plus  # noqa: E402
from scripts.vllm_eval_grid import grade_humanevalfix  # noqa: E402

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


def _lcb(tests, **meta):
    return {"public_test_cases": json.dumps(tests), "private_test_cases": "[]", "metadata": json.dumps(meta)}


def test_livecodebench_grades_both_kinds_of_problem():
    stdin = _lcb([{"input": "2 3\n", "output": "5\n", "testtype": "stdin"},
                  {"input": "4 4\n", "output": "8", "testtype": "stdin"}])
    assert coding.grade_livecodebench(stdin, "print(sum(map(int, input().split())))")
    assert not coding.grade_livecodebench(stdin, "print(5)")
    assert not coding.grade_livecodebench(stdin, "raise SystemExit(3)")
    call = _lcb([{"input": "2\n3", "output": "5", "testtype": "functional"}], func_name="add")
    assert coding.grade_livecodebench(call, "class Solution:\n    def add(self, a, b):\n        return a + b")
    assert not coding.grade_livecodebench(call, "class Solution:\n    def add(self, a, b):\n        return a")


def test_endless_answer_fails():
    assert coding.run_test_program("while True: pass", timeout_s=1.0) is None


def test_trouble_with_the_machine_is_not_a_wrong_answer(monkeypatch):
    def no_process(*args, **kwargs):
        raise OSError("no more processes")

    monkeypatch.setattr(coding.subprocess, "Popen", no_process)
    with pytest.raises(OSError):
        coding.run_test_program("print(1)")
