"""The parity script against a stand-in for vLLM that, like vLLM, registers plugins only when told to."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FAKE_VLLM = '''
from types import SimpleNamespace as NS
_archs = {"Qwen3_5ForCausalLM": 1}
class ModelRegistry:
    @staticmethod
    def get_supported_archs():
        return _archs.keys()
SamplingParams = lambda **kw: NS(**kw)
class LLM:
    def __init__(self, **kw): pass
    def generate(self, prompts, sp):
        return [NS(outputs=[NS(text="ok", token_ids=[1, 2])]) for _ in prompts]
'''


def test_plugin_is_loaded_before_the_check(tmp_path, monkeypatch):
    from scripts.verify_vllm_parity import run_one_depth

    package = tmp_path / "vllm"
    package.mkdir()
    (package / "__init__.py").write_text(FAKE_VLLM)
    (package / "plugins.py").write_text(
        "import vllm\ndef load_general_plugins():\n    vllm._archs['LoopedQwen3_5ForCausalLM'] = 1\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    result = run_one_depth("model", "ckpt", 2, 8, 4, tmp_path / "out.json")
    assert (result["T"], result["bench_tokens"], len(result["samples"])) == (2, 8, 4)
