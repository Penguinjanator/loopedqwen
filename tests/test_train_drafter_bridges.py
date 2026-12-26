"""`train_drafter.py --mode dflash_bridge` must save a checkpoint that can be served.

Runs the script's main() on a tiny random model; nothing is downloaded.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import train_drafter
from looped_qwen38 import LoopConfig, LoopedQwen38
from test_loop_invariants import perturb
from test_v2_coding_and_speculative import make_loop_cfg, make_mini_qwen38


def test_bridge_checkpoint_keeps_the_loop_adapter(tmp_path, monkeypatch):
    src = tmp_path / "ckpt.safetensors"
    model = LoopedQwen38(make_mini_qwen38(quantize_8bit=False, seed=21), make_loop_cfg(num_passes=3))
    perturb(model, scale=1e-2, seed=8)
    model.save_adapters(str(src), extra={"T_max": 3, "step": 600})
    # Adapters saved before LoopCD do not name an omega, and loaders then pick their default.
    src_meta = json.loads(src.with_suffix(".json").read_text())
    del src_meta["loop_config"]["loop_cd_omega"]
    src.with_suffix(".json").write_text(json.dumps(src_meta))

    monkeypatch.setattr("mlx_lm.load", lambda path: (make_mini_qwen38(quantize_8bit=False, seed=21), None))
    monkeypatch.setattr(
        train_drafter, "encode_retention",
        lambda tok, item, n, **kw: mx.random.randint(10, 400, (1, 8)),
    )
    monkeypatch.setattr(
        sys, "argv",
        ["train_drafter.py", "--mode", "dflash_bridge", "--checkpoint", str(src),
         "--steps", "2", "--lr", "0.01", "--out", str(tmp_path / "out")],
    )
    train_drafter.main()

    dst = tmp_path / "out" / "ckpt_with_dflash_bridges.safetensors"
    before, after = mx.load(str(src)), mx.load(str(dst))
    assert set(before) <= set(after)
    assert all(bool(mx.array_equal(before[k], after[k]).item()) for k in before)
    bridges = set(after) - set(before)
    assert bridges and all(k.startswith("dflash_bridges.") for k in bridges)
    assert any(float(mx.abs(after[k]).max().item()) > 0 for k in bridges if k.endswith("proj_b"))

    meta = json.loads(dst.with_suffix(".json").read_text())
    assert meta["T_max"] == 3  # the depth the adapter was trained for, not max_passes
    src_meta["loop_config"]["enable_dflash_bridges"] = True
    assert meta == src_meta
    served = LoopedQwen38(make_mini_qwen38(quantize_8bit=False, seed=21), LoopConfig.from_metadata(meta))
    served.load_adapters(str(dst), strict=True)


@pytest.mark.parametrize("strict", [False, True])
def test_file_with_bridges_only_is_refused(tmp_path, strict):
    # Older versions of the script saved these; serve_loop.py loads with strict=False.
    cfg = make_loop_cfg(num_passes=2)
    cfg.enable_dflash_bridges = True
    model = LoopedQwen38(make_mini_qwen38(quantize_8bit=False, seed=21), cfg)
    bridges = {k: v for k, v in model.trainable_state().items() if k.startswith("dflash_bridges.")}
    assert bridges
    mx.save_safetensors(str(tmp_path / "old.safetensors"), bridges)
    with pytest.raises(ValueError, match="only DFlash2 bridges"):
        model.load_adapters(str(tmp_path / "old.safetensors"), strict=strict)
