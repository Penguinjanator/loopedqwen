"""How answers to the generated coding tasks are checked, with made-up answers."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import coding_tasks  # noqa: E402
from scripts.distill_coding_traces import verify_and_record  # noqa: E402

TESTS = "assert top([3, 1, 2]) == [3, 2]\n"
ANSWERS = {
    "import": "import heapq\ndef top(xs):\n    return heapq.nlargest(2, xs)\n",
    "typing": "from typing import List\ndef top(xs: List[int]) -> List[int]:\n    return sorted(xs)[:0:-1]\n",
    "class": "class T:\n    def run(self, xs):\n        return sorted(xs)[:0:-1]\ndef top(xs):\n    return T().run(xs)\n",
    "builtins": "def top(xs):\n    print(hasattr(xs, 'sort'), next(iter(xs)))\n    return sorted(xs)[:0:-1]\n",
    "main": "def top(xs):\n    return sorted(xs)[:0:-1]\nif __name__ == '__main__':\n    print(top(eval(input())))\n",
}


def _record(code: str, tests: str = TESTS):
    return verify_and_record({"prompt": "p", "tests": tests}, None, f"```python\n{code}```", 100)


@pytest.mark.parametrize("name", ANSWERS)
def test_correct_answers_in_normal_python_pass(name):
    assert _record(ANSWERS[name])[1] == "ok"
    assert _record(ANSWERS[name], "assert top([3, 1, 2]) == [1]\n") == (None, "test_fail")


@pytest.mark.parametrize("code", [
    "def top(xs):\n    return xs\n",
    "raise SystemExit(0)\n",
    "def top(xs):\n    raise SystemExit(0)\n",
    "def top(:\n",
    "",
])
def test_wrong_answers_fail(code):
    assert _record(code) == (None, "test_fail")


def test_the_reason_is_told():
    assert "NameError" in coding_tasks.check_model_code("def top(xs):\n    return nope\n", TESTS)
    assert coding_tasks.check_model_code("while True: pass", TESTS, timeout_s=1.0) == "timeout"


def test_an_answer_cannot_reach_the_token(monkeypatch):
    """Few builtins are no sandbox: the classes that every object leads to give the rest back."""
    monkeypatch.setenv("HF_TOKEN", "secret")
    code = (
        "def top(xs):\n"
        "    for c in ().__class__.__base__.__subclasses__():\n"
        "        if c.__name__ == '_wrap_close':\n"
        "            if c.__init__.__globals__['environ'].get('HF_TOKEN') == 'secret':\n"
        "                return [3, 2]\n"
    )
    assert _record(code) == (None, "test_fail")


@pytest.mark.parametrize("generate", coding_tasks.GENERATORS, ids=lambda g: g.__name__)
def test_generated_tasks_keep_their_verdicts(generate):
    item = generate(random.Random(7))
    assert coding_tasks.check_model_code(item["gold_code"], item["tests"]) == "ok"
    assert coding_tasks.check_model_code(item["buggy_code"], item["tests"]) != "ok"


def test_external_prompts_bring_their_tests_and_rows_without_are_not_kept(tmp_path, monkeypatch, capsys):
    import json

    from scripts import distill_coding_traces as distill

    good, bad = (f"```python\ndef top(xs):\n    return {x}\n```" for x in ("sorted(xs)[:0:-1]", "xs"))
    prompts, out = tmp_path / "prompts.jsonl", tmp_path / "out.jsonl"

    def run(rows, *flags):
        prompts.write_text("".join(json.dumps(r) + "\n" for r in rows))
        monkeypatch.setattr(sys, "argv", ["distill", "--prompts", str(prompts), "--out", str(out),
                                          "--api-url", "http://unused.invalid", "--no-resume", *flags])
        distill.main()
        return [json.loads(line) for line in out.read_text().splitlines()]

    monkeypatch.setattr(distill, "_call_chat_api", lambda url, key, model, prompt, *rest: (None, prompt, 1))
    tested = [{"prompt": p, "answer": "", "tests": TESTS} for p in (good, bad)]
    untested = [{"prompt": bad + " ", "answer": ""}]
    assert [r["prompt"] for r in run(tested + untested)] == [good]
    assert "1 of 3 rows have no tests: skipped" in capsys.readouterr().out

    with pytest.raises(SystemExit):  # nothing could be checked: stop before any answer is paid for
        run(untested)
    kept = run(tested + untested, "--allow-unverified")
    assert {r["prompt"]: r.get("verified") for r in kept} == {good: None, bad + " ": False}
    assert "verified coding traces" not in capsys.readouterr().out
