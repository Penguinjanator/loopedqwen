"""`scripts/run_mlx.py` end to end on a tiny random model, with no download.

`mlx_lm.load` and `hf_hub_download` are replaced; everything else, the MTP
decoding that is on by default included, is the real code.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import mlx.core as mx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from looped_qwen38 import LoopedQwen38
from scripts import run_mlx
from speculative import attach_mtp
from test_loop_invariants import perturb
from test_v2_coding_and_speculative import make_loop_cfg, make_mini_qwen38
from train_drafter import _warmstart_mtp_from_last_fa_layer, export_merged_mtp_safetensors

PROMPT = [12, 24, 36, 48, 60, 72]


class TinyTokenizer:
    """Writes token 7 as "<7>"."""

    def __init__(self, eos: int):
        self.eos_token_id = eos
        self.eos_token_ids = [eos]

    def apply_chat_template(self, messages, **kwargs):
        return "prompt"

    def encode(self, text, **kwargs):
        return list(PROMPT)

    def decode(self, ids, **kwargs):
        return "".join(f"<{i}>" for i in ids)


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    ckpt = tmp_path / "ckpt.safetensors"
    model = LoopedQwen38(make_mini_qwen38(quantize_8bit=False, seed=21), make_loop_cfg(num_passes=3))
    perturb(model, scale=1e-2, seed=8)
    model.save_adapters(str(ckpt))
    mtp = attach_mtp(model, freeze_pretrained=False)
    _warmstart_mtp_from_last_fa_layer(mtp, model)
    mtp_file = tmp_path / "model-mtp.safetensors"
    export_merged_mtp_safetensors(mtp, mtp_file)

    def _run(*extra: str, eos: int = 511) -> list[int]:
        monkeypatch.setattr(
            "mlx_lm.load",
            lambda spec: (make_mini_qwen38(quantize_8bit=False, seed=21), TinyTokenizer(eos)),
        )
        monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda **kw: str(mtp_file))
        monkeypatch.setattr(
            sys, "argv",
            ["run_mlx.py", "--model", "tiny", "--checkpoint", str(ckpt), "--max-tokens", "12", *extra],
        )
        run_mlx.main()
        answer = capsys.readouterr().out.split("-" * 72)[1]
        return [int(t) for t in re.findall(r"<(\d+)>", answer)]

    return _run


def test_default_run_with_mtp_writes_the_greedy_answer(run):
    with_mtp = run()
    assert len(with_mtp) == 12
    assert with_mtp == run("--no-mtp")


def test_end_of_turn_token_is_not_printed(run):
    answer = run()
    eos = answer[5]
    assert run(eos=eos) == run("--no-mtp", eos=eos) == answer[: answer.index(eos)]
