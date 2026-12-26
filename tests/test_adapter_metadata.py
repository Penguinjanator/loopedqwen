"""The vLLM plugin runs an adapter with the settings in the .json beside it, or says that it has none."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "vllm_looped_qwen38")]

from test_loop_guards_and_compat import _isolated_mock_vllm, _make_qwen35_cfg


@pytest.fixture
def plugin(monkeypatch):
    for name in ("CKPT", "NUM_PASSES", "CD_OMEGA", "CONTROL_T1", "DELTA_RMS_MATCH", "HF_REPO"):
        monkeypatch.delenv(f"VLLM_LOOPED_{name}", raising=False)
    with _isolated_mock_vllm():
        import vllm_looped_qwen38.modeling_looped_qwen3_5 as module

        yield module


@pytest.fixture
def linked(tmp_path):
    """An adapter as hf_hub_download() returns it: both files are links to blobs named by their hash."""
    (tmp_path / "blobs").mkdir()
    (tmp_path / "snap").mkdir()
    meta = json.dumps({"T_max": 4, "loop_config": {"delta_rms_match": True}})
    for name, blob, text in (("ckpt_final.safetensors", "aa11", "x"), ("ckpt_final.json", "bb22", meta)):
        (tmp_path / "blobs" / blob).write_text(text)
        (tmp_path / "snap" / name).symlink_to(tmp_path / "blobs" / blob)
    return tmp_path / "snap/ckpt_final.safetensors"


def _config(plugin, monkeypatch, ckpt):
    from vllm.config import VllmConfig

    monkeypatch.setenv("VLLM_LOOPED_CKPT", str(ckpt))
    return plugin.resolve_loop_config(VllmConfig(_make_qwen35_cfg()))


def test_link_into_the_hugging_face_cache_keeps_its_settings(plugin, monkeypatch, linked):
    cfg = _config(plugin, monkeypatch, linked)
    assert (cfg.delta_rms_match, cfg.t_max) == (True, 4)
    monkeypatch.chdir(linked.parent)
    assert plugin.resolve_adapter_checkpoint(linked.name) == str(linked), "vLLM's workers can have another folder"


def test_missing_settings_are_reported(plugin, monkeypatch, linked, caplog):
    linked.with_suffix(".json").unlink()
    with caplog.at_level(logging.WARNING):
        assert _config(plugin, monkeypatch, linked).delta_rms_match is False
    assert "ckpt_final.json" in caplog.text


def test_evaluations_hand_on_the_link(linked):
    from scripts.vllm_verify_v31 import tournament_checkpoints

    ckpt = linked.with_name("ckpt_200.safetensors")
    ckpt.symlink_to(linked.resolve())
    assert tournament_checkpoints(linked.parent) == {"ckpt_200": str(ckpt)}


@pytest.mark.parametrize("spec, cached, error, starts", [
    ("v4", None, "gone", False),  # the published adapters have one
    ("me/repo:a.safetensors", None, "gone", True),
    ("me/repo:a.safetensors", None, "network", False),
    ("me/repo:a.safetensors", None, "offline", False),
    ("me/repo:a.safetensors", "known to be missing", "offline", True),
])
def test_settings_that_could_not_be_downloaded_stop_the_start(plugin, monkeypatch, spec, cached, error, starts):
    import huggingface_hub
    from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError

    failure = {"gone": EntryNotFoundError, "offline": LocalEntryNotFoundError, "network": ConnectionError}[error]

    def download(repo_id, filename):
        if filename.endswith(".json"):
            raise failure("no .json")
        return f"/cache/{filename}"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda *_a, **_k: huggingface_hub._CACHED_NO_EXIST if cached else None)
    if starts:
        assert plugin.resolve_adapter_checkpoint(spec) == "/cache/a.safetensors"
    else:
        with pytest.raises(failure):
            plugin.resolve_adapter_checkpoint(spec)
