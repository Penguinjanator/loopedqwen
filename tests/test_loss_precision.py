"""The training loss is computed in float32, also when the model runs in bfloat16.

In bfloat16 a loss near 6 can only move in steps of 0.03, more than the margins
that decide about hinge losses and the best checkpoint. Tiny random models on the CPU.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from test_control_t1_gradients import _dense_model, _flash_model


@pytest.mark.parametrize("build", [_dense_model, _flash_model], ids=["dense", "flash"])
def test_loss_of_a_bfloat16_model_is_not_rounded(build):
    model = build()
    model.set_dtype(mx.bfloat16)
    mx.random.seed(1)
    h = mx.random.normal((1, 200, model.lm_head.weight.shape[1])).astype(mx.bfloat16)
    targets = mx.random.randint(0, model.lm_head.weight.shape[0], (1, 200))
    logits = model._project_logits(h)
    assert logits.dtype == mx.bfloat16
    exact = nn.losses.cross_entropy(logits.astype(mx.float32), targets).mean().item()
    assert model.chunked_lm_ce_loss(h, targets, chunk_size=64).item() == pytest.approx(exact, abs=1e-5)
