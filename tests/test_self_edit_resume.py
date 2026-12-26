"""Resuming the T=3 self-edit study reports what that study measured, not numbers from another one."""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]

import qwen4_self_edit_study as study
from test_qwen4_zero_train_suite import _make_synthetic_v1_ckpt


class FakeLLM:
    def __init__(self):
        self.loaded = None

    def collective_rpc(self, name, args=()):
        if name == "reload_loop_adapters":
            self.loaded = Path(args[0]).stem

    def generate(self, *_a, **_k):
        text = "</think>```json\n{\"action\": \"PROPOSE\", \"theta\": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}\n```"
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[1], text=text)])]


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Runs one mode of the study with made-up accuracies: ``accuracy[adapter]``, else 50."""
    import qwen4_chat_utils

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=types.SimpleNamespace))
    monkeypatch.setattr(qwen4_chat_utils, "load_tokenizer_safe", lambda *_a: None)
    monkeypatch.setattr(qwen4_chat_utils, "make_vllm_prompt", lambda *_a, **_k: ({}, 1))
    monkeypatch.setattr(qwen4_chat_utils, "decode_tokens_keep_think", lambda _t, _ids, text: text)
    monkeypatch.setattr(study, "_init_qwen4_vllm", lambda *_a, **_k: FakeLLM())
    monkeypatch.setattr(study, "_verify_vllm_adapter_bind", lambda *_a: {"bind_ok": True})
    monkeypatch.setattr(study, "_eval_aux_router_suites_vllm", lambda *_a, **_k: {"acc_pct": 0.0})

    def evaluate(llm, _tok, _entries, *, n_seeds=1, **_):
        if n_seeds == 2 and run.dies_at_final:
            raise KeyboardInterrupt
        run.evaluated.append((llm.loaded, n_seeds))
        acc = run.accuracy.get(llm.loaded, 50.0)
        return {"acc_pct": acc, "mean_tokens": 1.0, "median_tokens": 1.0, "median_pass_tokens": 1.0, "rows": [],
                "failure_breakdown": {}, "subsets": {}, "tok_per_sec": 1.0, "cluster_scores": [acc]}

    monkeypatch.setattr(study, "_eval_cluster_split_vllm", evaluate)
    torch.manual_seed(0)
    ckpt = _make_synthetic_v1_ckpt(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    entry = {"cluster_id": "a", "kind": "aime", "prompt": "p"}
    (out / "frozen_splits_data.json").write_text(json.dumps(
        {"practice32": [entry], "val32": [entry], "final_clusters": [entry]}))

    def run(mode, **over):
        run.evaluated.clear()
        args = {"out_dir": out, "model": "m", "v10_ckpt": str(ckpt), "v11_ckpt": "", **over}
        {"study": study.run_t3_study, "resume": study.run_resume_t3_final}[mode](argparse.Namespace(**args))
        return json.loads((out / "t3_study_summary.json").read_text())

    run.accuracy, run.evaluated, run.dies_at_final, run.out, run.ckpt = {"lhs_3_alesha_v3": 75.0}, [], False, out, ckpt
    return run


def test_resume_finishes_the_study_that_was_interrupted(run):
    run.dies_at_final = True
    with pytest.raises(KeyboardInterrupt):
        run("study")
    run.dies_at_final = False
    summary = run("resume")
    assert summary["best_lhs"]["id"] == "lhs_3" and summary["best_lhs"]["practice32"]["acc_pct"] == 75.0
    assert summary["best_lhs"]["val32"]["acc_pct"] == 75.0 and summary["best_lhs"]["passed_val32_gate"] is True
    assert summary["practice32_v10"]["acc_pct"] == 50.0
    assert ("lhs_3_alesha_v3", 2) in run.evaluated, "the adapter that was selected goes into the final"
    run("resume")
    assert run.evaluated == [], "finished arms are not measured twice"


def test_resume_refuses_what_is_not_its_study(run):
    with pytest.raises(SystemExit, match="is missing"):
        run("resume")
    run("study")
    with pytest.raises(SystemExit, match="another study: model was 'm', now 'other'"):
        run("resume", model="other")
    selection = json.loads((run.out / "t3_study_selection.json").read_text())
    selection["best_lhs"]["edit"]["sha256"] = "0" * 64
    (run.out / "t3_study_selection.json").write_text(json.dumps(selection))
    with pytest.raises(SystemExit, match="not the adapter that was selected"):
        run("resume")


def test_final_arms_of_an_earlier_study_are_measured_again(run):
    run("study")
    run.accuracy = {"lhs_1_alesha_v3": 90.0}
    summary = run("study")
    assert summary["best_lhs"]["id"] == "lhs_1"
    assert summary["final_t3_arms"]["best_lhs_raw_t3"]["acc_pct"] == 90.0
