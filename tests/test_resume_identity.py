"""The per-row evaluators resume: answers of another checkpoint or other settings are not taken over."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

AIME = [{"id": i, "problem": f"question {i}", "answer": a} for i, a in enumerate(("1", "2"))]
SETTINGS = {"thinking": True, "effort": "xhigh", "max_tokens": 4096, "temp": 1.0, "top_p": 0.95, "top_k": 20}


class FakeTokenizer:
    def apply_chat_template(self, messages, **_):
        return messages[0]["content"]

    def encode(self, text, **_):
        return [1]


class FakeEngine:
    """vLLM's step interface: every answer is ``FakeLLM.answer``."""

    def __init__(self):
        self.queue = []

    def add_request(self, req_id, prompt, _params):
        FakeLLM.asked.append(prompt)
        self.queue.append(req_id)

    def step(self):
        done, self.queue = self.queue, []
        return [types.SimpleNamespace(finished=True, request_id=r, outputs=[_answer()]) for r in done]


def _answer():
    text = "reasoning</think>\\boxed{%s} def add" % FakeLLM.answer
    return types.SimpleNamespace(token_ids=[1] * 20, text=text, finish_reason="stop")


class FakeLLM:
    answer = "1"
    asked: list = []

    def __init__(self, **_):
        self.llm_engine = FakeEngine()

    def collective_rpc(self, name, args=()):
        if name == "reload_loop_adapters":
            FakeLLM.answer = Path(args[0]).read_text()

    def generate(self, prompts, _params):
        return [types.SimpleNamespace(outputs=[_answer()]) for _ in prompts]


@pytest.fixture(autouse=True)
def fake_vllm(monkeypatch):
    import torch
    import transformers

    vllm, plugins = types.ModuleType("vllm"), types.ModuleType("vllm.plugins")
    vllm.LLM, vllm.SamplingParams = FakeLLM, types.SimpleNamespace
    vllm.ModelRegistry = types.SimpleNamespace(get_supported_archs=lambda: ["LoopedQwen3_5ForCausalLM"])
    plugins.load_general_plugins = lambda: None
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.plugins", plugins)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: types.SimpleNamespace(total_memory=140 * 2**30))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_k: FakeTokenizer())
    for name in ("VLLM_LOOPED_CD_OMEGA", "VLLM_LOOPED_CLAMP_PASS_IDX", "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    FakeLLM.answer, FakeLLM.asked = "1", []


@pytest.fixture
def ckpt(tmp_path):
    path = tmp_path / "ckpt" / "ckpt_200.safetensors"
    path.parent.mkdir()
    path.write_text("1")
    return path


def _asked(run):
    before = len(FakeLLM.asked)
    run()
    return len(FakeLLM.asked) - before


def _last_summary(path):
    return [r for r in map(json.loads, path.read_text().splitlines()) if r.get("summary")][-1]


# --- vllm_eval_uncapped -----------------------------------------------------------------------

@pytest.fixture
def uncapped(monkeypatch, tmp_path, ckpt):
    import scripts.vllm_eval_uncapped as module

    suite = {"items": AIME, **SETTINGS, "depths": (1, 2, 3), "reuse_prev": True}
    monkeypatch.setattr(module, "load_suites_for_mode", lambda *_a, **_k: {"aime_2024_official": suite})

    def run(out="out", T=2, prev=None, **over):
        FakeLLM.answer = ckpt.read_text() if T > 1 else "2"
        out_dir = tmp_path / out
        out_dir.mkdir(exist_ok=True)
        module.run_worker_depth(model_id="Qwen/x", ckpt=str(ckpt), T=T, mode="full-external", cap_tokens=4096,
                                aime_trials=1, out_dir=out_dir, prev_dir=prev, cache_dir=tmp_path, **over)
        return _last_summary(out_dir / f"aime_2024_official_T{T}.jsonl")

    run.suite, run.out = suite, tmp_path / "out"
    return run


def test_uncapped_reuses_a_finished_suite_for_the_same_run_only(uncapped, ckpt, monkeypatch):
    assert _asked(uncapped) == 2
    assert _asked(uncapped) == 0
    ckpt.write_text("9")
    assert uncapped()["passed"] == 0, "the old checkpoint's answers were scored for the new one"
    kept = list((uncapped.out / "other_runs").glob("*/*.jsonl"))
    assert len(kept) == 1 and json.loads(kept[0].read_text().splitlines()[-1])["passed"] == 1
    monkeypatch.setenv("VLLM_LOOPED_CD_OMEGA", "0.25")
    assert _asked(uncapped) == 2, "contrast"
    monkeypatch.setenv("VLLM_LOOPED_CLAMP_PASS_IDX", "2")
    assert _asked(uncapped) == 2, "clamp"
    uncapped.suite["max_tokens"] = 8192
    assert _asked(uncapped) == 2, "cap"


def test_uncapped_resumes_a_stream_of_the_same_run_only(uncapped, ckpt):
    uncapped()
    (uncapped.out / "aime_2024_official_T2.jsonl").unlink()  # killed before the suite was finished
    assert _asked(uncapped) == 0
    (uncapped.out / "aime_2024_official_T2.jsonl").unlink()
    ckpt.write_text("9")
    assert uncapped()["passed"] == 0, "the stream of the old checkpoint was taken over"


def test_uncapped_takes_earlier_answers_from_the_same_checkpoint_only(uncapped, ckpt, tmp_path):
    uncapped("prev")
    uncapped.suite["max_tokens"] = 8192  # answers that ended before the smaller cap are the same under a larger one
    assert _asked(lambda: uncapped("a", prev=tmp_path / "prev")) == 0
    ckpt.write_text("9")
    assert uncapped("b", prev=tmp_path / "prev")["passed"] == 0


def test_uncapped_uses_unrecorded_answers_only_when_told_to(uncapped):
    uncapped()
    for path in uncapped.out.glob("*.jsonl"):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        path.write_text("".join(json.dumps({k: v for k, v in r.items() if k not in ("run", "identity")}) + "\n"
                                for r in rows))
    assert _asked(lambda: uncapped(trust_unrecorded=True)) == 0
    assert _asked(uncapped) == 2


# --- vllm_eval_grid ---------------------------------------------------------------------------

def test_grid_reuses_a_finished_suite_for_the_same_run_only(monkeypatch, tmp_path, ckpt):
    import scripts.vllm_eval_grid as grid

    monkeypatch.setattr(grid, "load_all_suites", lambda *_: {"aime_2024": {"items": AIME, **SETTINGS, "depths": (2,)}})

    def run():
        FakeLLM.answer = ckpt.read_text()
        grid.run_worker_depth("Qwen/x", str(ckpt), 2, tmp_path, tmp_path)
        return json.loads((tmp_path / "aime_2024_T2.jsonl").read_text().splitlines()[-1])

    assert run()["passed"] == 1
    ckpt.write_text("9")
    assert run()["passed"] == 0


# --- vllm_verify_v31 --------------------------------------------------------------------------

@pytest.fixture
def v31(monkeypatch, tmp_path, ckpt):
    import scripts.vllm_verify_v31 as module

    gpqa = [{"question": f"q{i}", "problem": f"q{i}", "answer": "1"} for i in range(4)]
    monkeypatch.setattr(module, "load_v31_datasets", lambda _: {
        "aime24": AIME, "aime25": AIME, "gpqa_all": gpqa, "gpqa_gate50_indices": [1, 3], "lcb_60": gpqa,
        "lcb_sub40": gpqa[:2], "lcb_sub40_to_60_idx": [0, 1], "he_items": gpqa, "hefix_items": gpqa,
        "mmlu_100": gpqa})
    monkeypatch.setattr(module, "build_prompt_for", lambda sname, it: f"{sname}: {it['problem']}")
    monkeypatch.setattr(module, "grade_item_for", lambda _s, it, text, _t: "{%s}" % it["answer"] in text)

    def run(**over):
        module.run_worker_t2(model_id="Qwen/x", ckpt_dir=ckpt.parent, out_dir=tmp_path, cache_dir=tmp_path,
                             hf_repo="", hf_out_prefix="", **over)

    run.module = module
    return run


def test_v31_pipeline_starts_again_with_another_checkpoint(v31, tmp_path, ckpt):
    scores = lambda: {p.name: _last_summary(p)["passed"] for p in tmp_path.glob("*_v31_T2*.jsonl")
                      if "stream" not in p.name}
    v31()
    before = scores()
    assert min(before.values()) > 0
    assert _asked(v31) == 0
    ckpt.write_text("9")
    v31()
    assert scores() == dict.fromkeys(before, 0), "scores of the old checkpoint were kept"


def test_v31_stage_counts_as_done_for_the_current_checkpoint_only(v31, tmp_path, ckpt):
    done = lambda model="Qwen/x": v31.module.t2_is_finished(tmp_path, ckpt.parent, model, trust_unrecorded=False)
    assert not done()
    v31()
    assert done() and not done("Qwen/y")
    later = ckpt.with_name("ckpt_400.safetensors")
    later.write_text("1")
    assert not done(), "the new checkpoint never took part in the tournament"
    v31()
    assert done() and "ckpt_400" in json.loads((tmp_path / "tournament_v31.json").read_text())["checkpoints"]
    later.unlink()
    ckpt.write_text("9")
    assert not done()


# --- A failed upload to Hugging Face ----------------------------------------------------------

@pytest.fixture
def hub_down(monkeypatch):
    import huggingface_hub

    refused = []

    def upload_file(self, *, path_in_repo, **_):
        refused.append(path_in_repo)
        raise OSError("429 Too Many Requests")

    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setattr(huggingface_hub.HfApi, "upload_file", upload_file)
    return refused


def _started_depths(module, monkeypatch, *argv):
    started = []
    flag = "--worker-depth" if "v31" in module.__name__ else "--worker-T"
    monkeypatch.setattr(module, "require_sandbox", lambda: None)
    monkeypatch.setattr(module.subprocess, "call", lambda cmd, env: started.append(cmd[cmd.index(flag) + 1]) or 0)
    monkeypatch.setattr(sys, "argv", ["x", "--hf-repo", "me/repo", *argv])
    module.main()
    return started


def test_v31_goes_on_when_an_upload_fails(v31, hub_down, monkeypatch, tmp_path, ckpt):
    v31.module.run_worker_t2(model_id="Qwen/x", ckpt_dir=ckpt.parent, out_dir=tmp_path, cache_dir=tmp_path,
                             hf_repo="me/repo", hf_out_prefix="p")
    assert (tmp_path / "gpqa_gate50_v31_T2_cd025.jsonl").exists(), "the last stage of the worker"
    assert {"p/tournament_v31.json", "p/gpqa_gate50_v31_T2.jsonl"} <= set(hub_down)
    hub_down.clear()
    args = ["--ckpt-dir", str(tmp_path / "none"), "--out-dir", str(tmp_path / "o"), "--hf-out-prefix", "p"]
    assert _started_depths(v31.module, monkeypatch, *args) == ["2", "3", "4"]
    assert hub_down == ["p/scoreboard_uncapped.json"] * 3


def test_grid_goes_on_when_an_upload_fails(hub_down, monkeypatch, tmp_path, ckpt):
    import scripts.vllm_eval_grid as grid

    (tmp_path / "aime_2024_T2.jsonl").write_text("")
    args = ["--ckpt", str(ckpt), "--out-dir", str(tmp_path), "--cache-dir", str(tmp_path / "c"), "--passes", "2,3,1"]
    assert _started_depths(grid, monkeypatch, *args) == ["2", "3", "1"]
    assert len(hub_down) == 3


# --- What a cap can tell ----------------------------------------------------------------------

def _row(i, tokens, finish, passed):
    return {"suite": "aime_2024_official", "T": 2, "i": i, "tokens": tokens, "finish": finish, "passed": passed,
            "passed_24k": passed, "passed_64k": passed, "finish_24k": finish, "finish_64k": finish}


def test_a_run_with_a_small_cap_reports_no_result_at_a_larger_one(v31, uncapped, monkeypatch, tmp_path):
    cut = types.SimpleNamespace(token_ids=[1] * 24576, text="still reasoning: def add", finish_reason="length")
    monkeypatch.setattr(sys.modules[__name__], "_answer", lambda real=_answer: cut if FakeLLM.answer == "cut" else real())
    v31()
    path = tmp_path / "gpqa_diamond_full_v31_T2.jsonl"
    assert _last_summary(path)["pass_at_1_64k"] == 1.0, "answers that ended are the same at every cap"
    (tmp_path / "ckpt/ckpt_200.safetensors").write_text("cut")
    v31()
    summary = _last_summary(path)
    assert (summary["passed"], summary["passed_24k"], summary["cap_hits_24k"]) == (0, 0, 4)
    assert summary["passed_64k"] is None and summary["pass_at_1_64k"] is None
    tournament = json.loads((tmp_path / "tournament_v31.json").read_text())["checkpoints"]["ckpt_200"]
    assert not [k for k in tournament if "64k" in k], "the tournament is decided at the cap that was run"
    assert tournament["cap_tokens"] == 24576


def test_scoreboard_does_not_compare_at_a_limit_that_was_not_run(tmp_path):
    from scripts.vllm_eval_uncapped import aggregate_uncapped_scoreboard

    runs = {"T1": [_row(0, 40000, "stop", True), _row(1, 100, "stop", False)],
            "v31_T2": [_row(0, 24576, "length", False), _row(1, 100, "stop", True)]}
    runs["T1"][0].update(passed_24k=False, finish_24k="length")
    for tag, rows in runs.items():
        summary = {"summary": True, "suite": "aime_2024_official", "T": tag, "tag": tag, "n": 2, "passed_64k": 1}
        (tmp_path / f"aime_2024_official_{tag}.jsonl").write_text("\n".join(map(json.dumps, [*rows, summary])))
    board = aggregate_uncapped_scoreboard(tmp_path)["aime_2024_official"]
    assert board["v31_T2_vs_T1_24k"] == {"wins": 1, "losses": 0, "net": 1}
    assert board["v31_T2_vs_T1_64k"] == {"not_measured": 1, "n": 2}
    assert board["depths"]["v31_T2"]["passed_64k"] is None and board["depths"]["T1"]["passed_64k"] == 1


# --- eval_public_coding and eval_public_mlx_serve ---------------------------------------------

@pytest.fixture
def aime_table(monkeypatch):
    import pyarrow.parquet as pq

    monkeypatch.setattr(pq, "read_table", lambda _: types.SimpleNamespace(to_pylist=lambda: list(AIME)))


def test_public_coding_resumes_the_same_run_only(aime_table, monkeypatch, tmp_path, ckpt):
    import scripts.eval_public_coding as module

    ckpt.with_suffix(".json").write_text("{}")
    model = types.SimpleNamespace(eval=lambda: None, load_adapters=lambda *_a, **_k: None)
    tok = types.SimpleNamespace(eos_token_id=0, eos_token_ids=[0], decode=lambda _: "\\boxed{%s}" % ckpt.read_text(),
                                encode=lambda *_a, **_k: [1], apply_chat_template=lambda *_a, **_k: [1])
    mx = types.SimpleNamespace(set_cache_limit=lambda _: None)
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx_lm", types.SimpleNamespace(load=lambda _: (model, tok)))
    monkeypatch.setitem(sys.modules, "looped_qwen38", types.SimpleNamespace(
        LoopConfig=types.SimpleNamespace(from_metadata=lambda *_a, **_k: None), LoopedQwen38=lambda *_: model))
    monkeypatch.setattr(module, "require_sandbox", lambda: None)
    asked = []
    monkeypatch.setattr(module, "run_batch_depth", lambda _m, _T, work, **_: (
        asked.extend(work), {i: ([1], "stop", 0.1) for i, _ in work})[1])

    def run():
        asked.clear()
        monkeypatch.setattr(sys, "argv", ["x", "--checkpoint", str(ckpt), "--benchmarks", "aime", "--passes", "2",
                                          "--out", str(tmp_path / "out")])
        module.main()
        return len(asked), _last_summary(tmp_path / "out/aime.jsonl")["passed"]

    assert run() == (2, 1)
    assert run() == (0, 1)
    ckpt.write_text("9")
    assert run() == (2, 0)
    ckpt.write_text("1")
    assert run() == (0, 1), "the first run's answers must still be in the file"


def test_public_serve_resumes_the_same_run_only(aime_table, monkeypatch, tmp_path):
    import scripts.eval_public_mlx_serve as module

    asked = []
    monkeypatch.setattr(module, "require_sandbox", lambda: None)
    monkeypatch.setattr(module, "_post_chat_completions", lambda _s, _m, prompt, *_a, **_k: (
        asked.append(prompt), ("\\boxed{1}", "stop", 5))[1])

    def run(*extra, model="pack-a"):
        asked.clear()
        monkeypatch.setattr(sys, "argv", ["x", "--api", "chat", "--model-id", model, "--benchmarks", "aime",
                                          "--T", "2", "--out", str(tmp_path), *extra])
        module.main()
        return len(asked)

    assert [run(), run(), run("--max-tokens", "99"), run(model="pack-b"), run()] == [2, 0, 2, 2, 0]


def test_public_serve_keeps_the_other_answers_when_one_request_fails(aime_table, monkeypatch, tmp_path):
    import scripts.eval_public_mlx_serve as module

    broken = {"question 0"}
    asked = []

    def post(_server, _model, prompt, *_a, **_k):
        asked.append(prompt)
        if any(b in prompt for b in broken):
            raise ConnectionResetError("dropped")
        return "\\boxed{2}", "stop", 5

    monkeypatch.setattr(module, "require_sandbox", lambda: None)
    monkeypatch.setattr(module, "_post_chat_completions", post)
    monkeypatch.setattr(sys, "argv", ["x", "--api", "chat", "--model-id", "m", "--benchmarks", "aime,aime", "--T", "2",
                                      "--concurrency", "1", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="failed"):
        module.main()
    rows = [json.loads(line) for line in (tmp_path / "aime.jsonl").read_text().splitlines()]
    assert [r["i"] for r in rows] == [1], "no summary, and the answer that was fine is kept"
    assert len(asked) == 3, "the next benchmark did not start"
    broken.clear()
    asked.clear()
    module.main()
    assert len(asked) == 1 and _last_summary(tmp_path / "aime.jsonl")["n"] == 2
