"""The multi-arm vLLM evaluation: same items in every process, results reused only for the same run."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def test_agentic_items_are_the_same_in_every_process():
    code = (
        "import hashlib, json, sys; sys.path[:0] = [%r, %r]\n"
        "from vllm_eval_v4_six_arm import build_stateful_agent_bench\n"
        "print(json.dumps([hashlib.sha256(json.dumps(i).encode()).hexdigest() for i in build_stateful_agent_bench()]))"
    ) % (str(ROOT), str(ROOT / "scripts"))
    items = [
        json.loads(subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": seed},
                                  capture_output=True, text=True, check=True).stdout)
        for seed in ("1", "2")
    ]
    different = [i for i, (a, b) in enumerate(zip(*items)) if a != b]
    assert not different, f"{len(different)} of {len(items[0])} items differ between two processes"


# --- What a result was measured on -------------------------------------------------------------

class FakeTokenizer:
    def encode(self, text, **_):
        return [7] if text == "</think>" else [1, 2, 3]

    def decode(self, ids, **_):
        return "reasoning</think>\\boxed{%d}" % ids[-1]


class FakeLLM:
    """Answers every question with the number in the adapter that is loaded."""
    generated: list = []

    def __init__(self, **_):
        self.answer = 0

    def collective_rpc(self, name, args=()):
        if name == "reload_loop_adapters":
            self.answer = 0 if args[0] == "none" else int(Path(args[0]).read_text())

    def generate(self, prompts, params):
        FakeLLM.generated.append(len(prompts))
        out = types.SimpleNamespace(token_ids=[5, 7, self.answer], finish_reason="stop", text="")
        return [types.SimpleNamespace(outputs=[out]) for _ in prompts]


def _suite(answers=("1", "2"), **over):
    return {"aime_2024": {"items": [{"id": i, "problem": f"question {i}", "answer": a, "question_id": f"q{i}"}
                                    for i, a in enumerate(answers)],
                          "thinking": True, "effort": "high", "max_tokens": 4096, "temp": 0.0, "top_p": 1.0,
                          "top_k": -1, **over}}


@pytest.fixture
def six(monkeypatch):
    import qwen4_chat_utils
    import vllm_eval_v4_six_arm as module

    vllm, plugins = types.ModuleType("vllm"), types.ModuleType("vllm.plugins")
    vllm.LLM, vllm.SamplingParams = FakeLLM, types.SimpleNamespace
    vllm.ModelRegistry = types.SimpleNamespace(get_supported_archs=lambda: ["LoopedQwen3_5ForCausalLM"])
    plugins.load_general_plugins = lambda: None
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.plugins", plugins)
    import torch

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: types.SimpleNamespace(total_memory=2**36))
    monkeypatch.setattr(qwen4_chat_utils, "load_tokenizer_safe", lambda *_a, **_k: FakeTokenizer())
    monkeypatch.setattr(qwen4_chat_utils, "encode_text_with_specials", lambda t, s, **_: t.encode(s))
    monkeypatch.setattr(qwen4_chat_utils, "make_vllm_prompt", lambda *_a, **_k: ({"prompt_token_ids": [1]}, 1))
    monkeypatch.setattr(module, "load_all_v4_suites", lambda *_a, **_k: _suite())
    monkeypatch.setenv("VLLM_EVAL_HF_SYNC_REPO", "")
    for name in ("VLLM_LOOPED_CONTROL_T1", "VLLM_LOOPED_NUM_PASSES", "VLLM_LOOPED_CD_OMEGA", "VLLM_LOOPED_CD_REF",
                 "VLLM_LOOPED_CKPT"):
        monkeypatch.setenv(name, "")
    FakeLLM.generated = []
    return module


def _work(six, out, ckpt, tag="v41_t2", omega=0.0, **over):
    args = dict(model="Qwen/x", out_dir=str(out), think_cap=4096, include_dsv41_all33=False, only_suites="",
                arms=f"{tag}|{ckpt}|{omega}", num_passes=2, control_t1=False, cd_ref="first", think_budget=0,
                stochastic_n=1, trust_unrecorded=False)
    before = len(FakeLLM.generated)
    six.run_worker(argparse.Namespace(**{**args, **over}))
    return len(FakeLLM.generated) > before, json.loads((out / f"aime_2024_{tag}.summary.json").read_text())


def _adapter(path, answer):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(answer))
    return path


def test_a_result_is_reused_for_the_same_run_only(six, tmp_path):
    out, ckpt = tmp_path / "out", _adapter(tmp_path / "ckpt.safetensors", 1)
    ran, first = _work(six, out, ckpt)
    assert ran and first["acc_pct"] == 50.0
    assert not _work(six, out, ckpt)[0], "the same run must not be evaluated twice"

    _adapter(ckpt, 9)  # new weights under the same name
    ran, second = _work(six, out, ckpt)
    assert ran and second["acc_pct"] == 0.0, "the old checkpoint's score was reported for the new one"
    kept = list((out / "other_runs").glob("*/aime_2024_v41_t2.summary.json"))
    assert [json.loads(p.read_text())["acc_pct"] for p in kept] == [50.0], "the old result must be kept"

    assert _work(six, out, ckpt, omega=0.2)[0], "another contrast strength"
    assert _work(six, out, ckpt, omega=0.2, num_passes=3)[0], "another depth"
    assert _work(six, out, ckpt, omega=0.2, num_passes=3, think_budget=2048)[0], "another budget"
    six.load_all_v4_suites = lambda *_a, **_k: _suite(answers=("1", "2", "3"))
    assert _work(six, out, ckpt, omega=0.2, num_passes=3, think_budget=2048)[0], "other questions"


def test_the_same_weights_in_another_place_are_the_same_run(six, tmp_path):
    a, b = _adapter(tmp_path / "a/ckpt.safetensors", 1), _adapter(tmp_path / "b/ckpt.safetensors", 1)
    assert _work(six, tmp_path / "out", a)[0]
    assert not _work(six, tmp_path / "out", b)[0]


def test_a_result_without_a_record_is_reused_only_when_told_to(six, tmp_path):
    out, ckpt = tmp_path / "out", _adapter(tmp_path / "ckpt.safetensors", 1)
    _work(six, out, ckpt)
    path = out / "aime_2024_v41_t2.summary.json"
    old = {k: v for k, v in json.loads(path.read_text()).items() if k != "identity"}
    path.write_text(json.dumps(old))
    assert not _work(six, out, ckpt, trust_unrecorded=True)[0]
    assert _work(six, out, ckpt)[0]


def _fake_hub(monkeypatch, root):
    hub = types.ModuleType("huggingface_hub")

    def snapshot_download(repo_id, allow_patterns):
        out = root / "download"
        shutil.rmtree(out, ignore_errors=True)
        for pattern in allow_patterns:
            for path in (root / "repo").glob(pattern):
                target = out / path.relative_to(root / "repo")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        out.mkdir(exist_ok=True)
        return str(out)

    hub.snapshot_download = snapshot_download
    hub.HfApi = lambda: types.SimpleNamespace(upload_folder=lambda **_: None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setenv("VLLM_EVAL_HF_SYNC_REPO", "someone/repo")
    monkeypatch.setenv("VLLM_EVAL_HF_SYNC_PREFIX", "p")
    return root / "repo/p/runs/eval_6arm"


def test_a_synced_result_of_another_checkpoint_is_not_taken_over(six, tmp_path, monkeypatch):
    synced = _fake_hub(monkeypatch, tmp_path)
    ckpt = _adapter(tmp_path / "ckpt.safetensors", 1)
    _work(six, synced, ckpt)
    assert not _work(six, tmp_path / "same", ckpt)[0]
    assert (tmp_path / "same/aime_2024_v41_t2.jsonl").exists()
    _adapter(ckpt, 9)
    ran, summary = _work(six, tmp_path / "new", ckpt)
    assert ran and summary["acc_pct"] == 0.0


# --- The scorecard ----------------------------------------------------------------------------

def _both_arms(six, out, ckpt, **over):
    _work(six, out, "none", tag="stock_t1", num_passes=1, control_t1=True)
    _work(six, out, ckpt, **over)


def _lines(report, text):
    return [line for line in report["markdown"].splitlines() if text in line]


def _aggregate(six, out, **over):
    return six.aggregate_scorecard(out, ["stock_t1", "v41_t2"], model_name="Qwen/x", **over)


def test_scorecard_compares_the_results_of_other_machines(six, tmp_path, monkeypatch):
    """main() on the last machine has only its own files; the rest comes from the hub."""
    synced = _fake_hub(monkeypatch, tmp_path)
    ckpt = _adapter(tmp_path / "ckpt.safetensors", 1)
    _both_arms(six, synced, ckpt)
    monkeypatch.setattr(sys, "argv", ["x", "--v41-ckpt", str(ckpt), "--out-dir", str(tmp_path / "out")])
    monkeypatch.setattr(six, "require_sandbox", lambda: None)
    monkeypatch.setattr(six.subprocess, "call", lambda *_a, **_k: 0)
    six.main()
    pairs = json.loads((tmp_path / "out/scorecard_v4.json").read_text())["paired_vs_stock_t1"]["v41_t2"]
    assert (pairs["total_w"], pairs["total_l"], sorted(pairs["suites"])) == (1, 0, ["aime_2024"])


def test_scorecard_reports_no_tie_where_nothing_was_compared(six, tmp_path):
    _both_arms(six, tmp_path, _adapter(tmp_path / "ckpt.safetensors", 1))
    (tmp_path / "aime_2024_stock_t1.jsonl").unlink()
    report = _aggregate(six, tmp_path)
    assert not _lines(report, "p=1.000")
    assert "no rows for `stock_t1`" in _lines(report, "**`v41_t2` vs `stock_t1`**")[0]


def test_scorecard_does_not_pair_different_questions(six, tmp_path):
    ckpt = _adapter(tmp_path / "ckpt.safetensors", 1)
    _work(six, tmp_path, "none", tag="stock_t1", num_passes=1, control_t1=True)
    six.load_all_v4_suites = lambda *_a, **_k: {"aime_2024": {**_suite()["aime_2024"], "items": [
        {"id": 0, "problem": "another question", "answer": "1"}]}}
    _work(six, tmp_path, ckpt)
    report = _aggregate(six, tmp_path)
    assert "different items" in _lines(report, "**`v41_t2` vs `stock_t1`**")[0]
    assert report["paired_vs_stock_t1"]["v41_t2"]["suites"] == {}


def test_scorecard_leaves_out_another_checkpoint(six, tmp_path):
    ckpt = _adapter(tmp_path / "ckpt.safetensors", 1)
    _both_arms(six, tmp_path, ckpt)
    now = {"stock_t1": None, "v41_t2": six.checkpoint_id(str(ckpt))}
    assert [a["arm"] for a in _aggregate(six, tmp_path, checkpoints=now)["arms"]] == ["stock_t1", "v41_t2"]
    report = _aggregate(six, tmp_path, checkpoints={**now, "v41_t2": "sha256:other"})
    assert [a["arm"] for a in report["arms"]] == ["stock_t1"]
    assert _lines(report, "Left out, measured on another checkpoint: `aime_2024` of `v41_t2`")


def test_scorecard_of_old_results_says_what_is_not_known(six, tmp_path):
    _both_arms(six, tmp_path, _adapter(tmp_path / "ckpt.safetensors", 1))
    paths = [tmp_path / f"aime_2024_{arm}.summary.json" for arm in ("stock_t1", "v41_t2")]
    paths[0].write_text(json.dumps({k: v for k, v in json.loads(paths[0].read_text()).items() if k != "identity"}))
    report = _aggregate(six, tmp_path)
    assert "recorded for only one of them" in _lines(report, "**`v41_t2` vs `stock_t1`**")[0]
    paths[1].write_text(json.dumps({k: v for k, v in json.loads(paths[1].read_text()).items() if k != "identity"}))
    report = _aggregate(six, tmp_path)
    assert report["paired_vs_stock_t1"]["v41_t2"]["total_w"] == 1
    assert _lines(report, "Checkpoint and settings not recorded: `aime_2024` of `stock_t1`")


# --- The fast/slow harness, which shares suites and graders -------------------------------------

@pytest.fixture
def fast_slow(six, monkeypatch):
    import scripts.eval_fast_slow_v22 as module
    import scripts.vllm_eval_v4_six_arm as shared

    monkeypatch.setattr(shared, "load_all_v4_suites", lambda *_a, **_k: _suite())

    def engine(**kw):
        llm = FakeLLM()
        llm.collective_rpc("reload_loop_adapters", (kw["loop_ckpt"] if kw["num_passes"] > 1 else "none",))
        return llm

    monkeypatch.setattr(module, "_init_vllm_engine", engine)
    return module


def _evaluate(module, out, ckpt, tag, passes, **over):
    args = dict(model="Qwen/x", v22_ckpt=str(ckpt), fast_sidecar="", fast_gear="", variant="", arm_tag=tag,
                num_passes=passes, effort_override="", cascade=False, slow_think_window=4096, probe_tokens=0,
                probe_entropy_thresh=0.18, think_cap=4096, think_budget=0, stochastic_n=1, only_suites="",
                trust_unrecorded=False, out_dir=str(out))
    before = len(FakeLLM.generated)
    module.evaluate_arm(argparse.Namespace(**{**args, **over}))
    return len(FakeLLM.generated) > before


def test_fast_slow_reuses_a_result_for_the_same_run_only(fast_slow, tmp_path):
    out, ckpt = tmp_path / "out", _adapter(tmp_path / "ckpt.safetensors", 1)
    for tag, passes in (("stock_t1", 1), ("v22_t3", 3)):
        assert _evaluate(fast_slow, out, ckpt, tag, passes)
        assert not _evaluate(fast_slow, out, ckpt, tag, passes)
    _adapter(ckpt, 9)
    assert _evaluate(fast_slow, out, ckpt, "v22_t3", 3), "the old checkpoint's score was kept for the new one"
    assert not _evaluate(fast_slow, out, ckpt, "stock_t1", 1), "a single pass does not use the loop adapter"
    assert _evaluate(fast_slow, out, ckpt, "stock_t1", 1, think_budget=2048)


def test_fast_slow_scorecard_says_what_was_not_compared(fast_slow, tmp_path):
    out, ckpt = tmp_path / "out", _adapter(tmp_path / "ckpt.safetensors", 1)
    for tag, passes in (("stock_t1", 1), ("v22_t3", 3)):
        _evaluate(fast_slow, out, ckpt, tag, passes)
    pair = lambda: fast_slow.build_scorecard(out, tmp_path / "s.md")["paired_comparisons"]["v22_t3_vs_stock_t1"]
    assert pair()["budgeted_wl"] == [1, 0]
    (out / "aime_2024_stock_t1.jsonl").unlink()
    assert pair() == {"not_compared": {"aime_2024": "rows missing"}}
    assert "+0 / -0" not in (tmp_path / "s.md").read_text()
