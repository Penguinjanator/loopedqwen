"""An interrupted training run is continued only by the command that started it."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import mlx.core as mx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]

import train_flash_loop
import train_loop
from looped_qwen38 import LoopConfig
from test_flash_loop_invariants import init_tiny_model, make_tiny_flash_args
from test_v2_coding_and_speculative import make_mini_qwen38


class Interrupted(Exception):
    pass


class FakeTokenizer:
    def encode(self, *_a, **_k):
        return [3]


@pytest.fixture
def train(monkeypatch, tmp_path):
    """Runs train_flash_loop.py on a tiny random model and made-up tokens."""
    monkeypatch.setattr(train_flash_loop, "load_qwen4_exp_model",
                        lambda _p: (init_tiny_model(make_tiny_flash_args(num_layers=12), seed=5), None))
    monkeypatch.setattr(train_flash_loop, "default_qwen4_loop_geometry", lambda _n: (4, 8, 4, ()))
    monkeypatch.setattr(train_flash_loop, "encode_supervised", lambda *_a, **_k: (mx.arange(2, 14)[None], 4))
    monkeypatch.setattr("qwen4_chat_utils.encode_text_with_specials", lambda *_a, **_k: [3])

    def train(*extra, stop_at=None, out=tmp_path / "out"):
        def lr_at(step, *a, **k):
            if step == stop_at:
                raise Interrupted
            return train_loop.lr_at(step, *a, **k)

        monkeypatch.setattr(train_flash_loop, "lr_at", lr_at)
        monkeypatch.setattr(sys, "argv", [
            "train", "--model", "tiny", "--out", str(out), "--steps", "12", "--grad-accum", "1", "--ret-frac", "0",
            "--lam-mtp", "0", "--lam-kl", "0", "--mixer-rank", "4", "--lora-rank", "2", "--router-lora-rank", "2",
            "--coda-lora-layers", "4", "--max-train-passes", "2", "--delta-chunk-size", "0", "--val-every", "0",
            "--n-coding", "20", "--n-per-latent-task", "4", *extra])
        train_flash_loop.main()

    return train


def _interrupt(train, *args):
    with pytest.raises(Interrupted):
        train(*args, stop_at=11)


def test_the_same_command_continues_and_says_so(train, capsys):
    _interrupt(train)
    train("--memory-limit-gb", "0", "--ckpt-every", "7")
    assert "[auto-resume] Restored exact trainer + AdamW state at step 10/12" in capsys.readouterr().out


@pytest.mark.parametrize("changed, named", [
    (["--train-control-t1"], "--train-control-t1 was False, now True"),
    (["--seed", "3"], "--seed was 0, now 3"),
])
def test_another_run_does_not_take_over_the_state(train, changed, named):
    _interrupt(train)
    with pytest.raises(SystemExit) as stop:
        train(*changed)
    assert named in str(stop.value) and "step 10" in str(stop.value)


def test_another_warm_start_adapter_is_another_run(train, tmp_path):
    first = tmp_path / "first"
    train("--steps", "1", out=first)
    adapter = tmp_path / "ckpt.safetensors"
    adapter.write_bytes((first / "ckpt_1.safetensors").read_bytes())
    _interrupt(train, "--resume", str(adapter))
    mx.save_safetensors(str(adapter), {k: v + 1 for k, v in mx.load(str(first / "ckpt_1.safetensors")).items()})
    with pytest.raises(SystemExit, match="--resume was"):
        train("--resume", str(adapter))


def test_a_dry_run_leaves_the_state_alone(train, capsys):
    _interrupt(train)
    train("--dry-run", "--seed", "3")
    capsys.readouterr()
    train()
    assert "at step 10/12" in capsys.readouterr().out


def test_the_best_checkpoint_from_before_the_interruption_is_kept(train, monkeypatch, tmp_path):
    from looped_qwen38_flash import LoopedQwen38Flash

    losses = iter([1.0, 0.5, 0.9])  # validations at steps 0 and 10, then at 12 after the restart
    real_loss = LoopedQwen38Flash.chunked_lm_ce_loss

    def loss(self, *a, **k):
        return real_loss(self, *a, **k) if self.training else mx.array(next(losses))

    monkeypatch.setattr(LoopedQwen38Flash, "chunked_lm_ce_loss", loss)
    args = ("--train-control-t1", "--val-every", "10", "--val-n", "1")
    _interrupt(train, *args)
    best = tmp_path / "out" / "ckpt_best.safetensors"
    before = best.read_bytes()
    train(*args)
    assert next(losses, None) is None and best.read_bytes() == before


def test_train_loop_refuses_before_it_loads_the_model(monkeypatch, tmp_path):
    (tmp_path / "_resume_state.safetensors").write_bytes(b"")
    args = ["train", "--out", str(tmp_path), "--auto-resume"]
    (tmp_path / "_resume_meta.pkl").write_bytes(pickle.dumps({"next_step": 10, "rng_state": None}))

    def load(_path):
        raise AssertionError("loaded the model")

    monkeypatch.setattr("mlx_lm.load", load)
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit, match="its arguments were not recorded"):
        train_loop.main()


def test_train_loop_continues_as_if_never_interrupted(monkeypatch, tmp_path):
    """The optimizer's moments used to start at zero again after every restart."""
    monkeypatch.setattr("mlx_lm.load", lambda _p: (make_mini_qwen38(quantize_8bit=False, seed=5), FakeTokenizer()))
    monkeypatch.setattr(train_loop, "LoopConfig", lambda **k: LoopConfig(core_start=4, core_end=8, **k))
    monkeypatch.setattr(train_loop, "encode_supervised", lambda *_a, **_k: (mx.arange(2, 14)[None], 4))

    def train(out, stop_at=None):
        def lr_at(step, *a, **k):
            if step == stop_at:
                raise Interrupted
            return real_lr_at(step, *a, **k)

        monkeypatch.setattr(train_loop, "lr_at", lr_at)
        monkeypatch.setattr(sys, "argv", [
            "train", "--out", str(out), "--auto-resume", "--steps", "12", "--grad-accum", "1", "--ret-frac", "0",
            "--lam-mtp", "0", "--lam-kl", "0", "--mixer-rank", "4", "--lora-rank", "2", "--coda-lora-rank", "2",
            "--coda-lora-layers", "4", "--max-train-passes", "2", "--delta-chunk-size", "0", "--memory-limit-gb", "0",
            "--n-coding", "20", "--n-per-latent-task", "4", "--cot-ret", ""])
        train_loop.main()
        return mx.load(str(out / "ckpt_12.safetensors"))

    real_lr_at = train_loop.lr_at
    through = train(tmp_path / "through")
    with pytest.raises(Interrupted):
        train(tmp_path / "stopped", stop_at=11)
    resumed = train(tmp_path / "stopped")
    assert through.keys() == resumed.keys()
    assert [k for k in through if not mx.array_equal(through[k], resumed[k])] == []
