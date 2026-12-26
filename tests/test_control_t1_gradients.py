"""The matched single-pass control (`forward_control_t1`) must train its core LoRA.

Both trainers run it with `grad_checkpoint=True`. The checkpointed path has to give
the same gradients as the plain one; a raw `mx.checkpoint` around the frozen layer
returned zeros for the LoRA weights inside it, so only the coda LoRA learned.
Tiny random models on the CPU, no download.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from looped_qwen38 import LoopedQwen38
from looped_qwen38_flash import FlashLoopConfig, LoopedQwen38Flash
from test_flash_loop_invariants import init_tiny_model, make_tiny_flash_args
from test_v2_coding_and_speculative import make_loop_cfg, make_mini_qwen38


def _dense_model() -> LoopedQwen38:
    return LoopedQwen38(make_mini_qwen38(quantize_8bit=False, seed=5), make_loop_cfg(num_passes=1))


def _flash_model() -> LoopedQwen38Flash:
    cfg = FlashLoopConfig(
        core_start=4, core_end=8, num_passes=2, coda_lora_layers=4,
        mixer_rank=8, entry_rank=8, lora_rank=4, router_lora_rank=4,
    )
    return LoopedQwen38Flash(init_tiny_model(make_tiny_flash_args(), seed=17), cfg)


def _perturb_loras(model) -> None:
    mx.random.seed(3)
    upd = [
        (k, mx.random.normal(v.shape) * 0.02)
        for k, v in model.trainable_state().items()
        if k.endswith((".lora_b", ".pass_delta", ".rem_delta"))
    ]
    if hasattr(model, "_mark_adapters_dirty"):
        model._mark_adapters_dirty()
    model.load_weights(upd, strict=False)
    mx.eval(model.trainable_parameters())


def _grads(model, grad_checkpoint: bool) -> dict[str, mx.array]:
    model.cfg.grad_checkpoint = grad_checkpoint
    model.train()
    ids = mx.array([[5, 17, 42, 8, 91, 33, 60, 12]], dtype=mx.int32)
    anchor, _ = model.compute_prelude(ids)

    def loss_fn(m):
        h = m.forward_control_t1(anchor, logit_slice=slice(0, -1), skip_lm_head=True)
        return m.chunked_lm_ce_loss(h, ids[:, 1:], chunk_size=16)

    loss, grads = nn.value_and_grad(model, loss_fn)(model)
    flat = dict(tree_flatten(grads))
    mx.eval(loss, flat)
    return flat


@pytest.mark.parametrize("build", [_dense_model, _flash_model], ids=["dense", "flash"])
def test_control_t1_checkpointing_keeps_core_lora_gradients(build):
    # As training starts: lora_b is zero, and only its gradient can move it.
    model = build()
    g = _grads(model, grad_checkpoint=True)
    core_b = [k for k in g if k.startswith("core_steps.") and k.endswith(".lora_b")]
    assert core_b
    dead = [k for k in core_b if float(mx.abs(g[k]).max().item()) == 0.0]
    assert not dead, f"core lora_b without gradient: {dead[:4]}"

    # Later in training: checkpointing may not change any gradient.
    _perturb_loras(model)
    plain = _grads(model, grad_checkpoint=False)
    ckpt = _grads(model, grad_checkpoint=True)
    loras = [k for k in plain if ".lora_" in k or k.endswith(("pass_delta", "rem_delta"))]
    for k in loras:
        diff = float(mx.abs(plain[k] - ckpt[k]).max().item())
        assert diff <= 1e-5 + 1e-3 * float(mx.abs(plain[k]).max().item()), (k, diff)
