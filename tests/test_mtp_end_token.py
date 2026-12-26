"""The MTP generator yields the end token too. It must not get into a graded or stored answer."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("mlx_lm")

EOS = 0


class Tok:
    """One token per character."""

    eos_token_ids = [EOS]
    eos_token_id = EOS

    def apply_chat_template(self, messages, **kwargs):
        return [ord(c) for c in messages[0]["content"]]

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join("<|im_end|>" if i == EOS else chr(i) for i in ids)


def answers(text, finish="stop"):
    ids = [ord(c) for c in text] + ([EOS] if finish == "stop" else [])
    return lambda *args, **kwargs: (list(ids), NS(finish_reason=finish, acceptance_rate=0.5))


@pytest.mark.parametrize("style, text", [("direct", "42"), ("cot", "6 * 7 = 42\n#### 42")])
def test_gsm8k_scores_a_right_answer(style, text, monkeypatch):
    import speculative
    from scripts import eval_gsm8k

    monkeypatch.setattr(speculative, "mtp_speculative_generate", answers(text))
    args = NS(passes="1", style=style, thinking=False, reasoning_effort="low", mtp=True, max_tokens=99,
              model="m", checkpoint=None, parquet="p")
    out = io.StringIO()
    eval_gsm8k.run(args, None, Tok(), {EOS}, [{"question": "6 * 7?", "answer": "#### 42"}], "", out)
    row = json.loads(out.getvalue().splitlines()[0])
    assert (row["ok"], row["pred"], row["text"], row["tokens"]) == (True, "42", text, len(text))


@pytest.fixture
def no_model(monkeypatch):
    """Everything that would load a model, for the scripts that import it by name or late."""
    import looped_qwen38
    import mlx_lm
    import speculative

    model = NS(eval=lambda: None)
    monkeypatch.setattr(mlx_lm, "load", lambda path: (model, Tok()))
    monkeypatch.setattr(looped_qwen38, "LoopedQwen38", lambda *args: model)
    monkeypatch.setattr(speculative, "attach_mtp", lambda *args, **kwargs: None)
    monkeypatch.setattr(speculative, "resolve_mtp_file", lambda *args: "mtp.safetensors")


def test_eval_coding_passes_a_right_answer_without_a_code_fence(no_model, monkeypatch, tmp_path):
    from scripts import eval_coding

    monkeypatch.setattr(eval_coding, "LoopedQwen38", lambda *args: NS(eval=lambda: None))
    monkeypatch.setattr(eval_coding, "attach_mtp", lambda *args, **kwargs: None)
    monkeypatch.setattr(eval_coding, "resolve_mtp_file", lambda *args: "mtp.safetensors")
    task = {"prompt": "add", "tests": "assert add(2, 3) == 5\n", "subtask": "t"}
    monkeypatch.setattr(eval_coding, "build_coding_split", lambda *args: [task])
    monkeypatch.setattr(eval_coding, "mtp_speculative_generate", answers("def add(a, b):\n    return a + b"))
    monkeypatch.setattr(sys, "argv", ["eval_coding.py", "--mtp", "--passes", "1", "--n", "1", "--out", str(tmp_path)])
    eval_coding.main()
    row = json.loads((tmp_path / "coding_results.jsonl").read_text().splitlines()[0])
    assert (row["passed"], row["verdict"]) == (True, "ok")


def test_distilled_traces_do_not_end_with_the_token(no_model, monkeypatch):
    import speculative
    from scripts import distill_coding_traces as distill

    text = "short</think>\n\n```python\ndef add(a, b):\n    return a + b\n```"
    monkeypatch.setattr(speculative, "mtp_speculative_stream",
                        lambda *args, **kwargs: [NS(token=t) for t in answers(text)()[0]])
    args = NS(model="m", think_cap=0, no_mtp=False, mtp_weights=None, effort="low", max_tokens=99,
              num_draft_tokens=1, max_think_chars=100, allow_unverified=False)
    out = io.StringIO()
    kept = distill._run_mtp_engine(
        args, [(0, {"prompt": "add", "tests": "assert add(2, 3) == 5\n"})], 1, out, 0, 1, set())
    assert kept == 1 and "im_end" not in out.getvalue() and json.loads(out.getvalue())["answer"].endswith("```")
