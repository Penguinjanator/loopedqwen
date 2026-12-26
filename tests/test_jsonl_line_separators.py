"""Training traces and benchmark problems may contain U+2028, U+2029 or U+0085 inside a string.

The writers leave them as they are, and str.splitlines() cuts a row there, so
json.loads failed after a finished distillation. The rows end only at "\\n".
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from distill_qwen4_hard_frontier import merge_hard_with_existing

JSONL_READERS = [
    "build_qwen4_anchor_rows.py", "curate_qwen4_v11_rows.py", "distill_qwen4_hard_frontier.py", "distill_v3_direct.py",
    "qwen4_self_edit_study.py", "runpod_qwen4_35b_smart.py", "runpod_v3_train.py", "runpod_v4_open_channel.py",
    "vllm_eval_grid.py", "vllm_eval_uncapped.py", "vllm_eval_v4_six_arm.py",
    "eval_public_mlx_serve.py", "eval_public_coding.py", "eval_lowbit_loop_post.py", "eval_hard18_and_bonsai.py",
    "eval_m2_depth_grid.py", "eval_bonsai_comparative_mini.py", "floodgates_experiment.py",
]


def test_hard_frontier_merge_keeps_rows_with_unicode_line_separators(tmp_path):
    odd = "first\u2028second\u2029third\u0085end "
    rows = [
        {"id": str(i), "prompt": odd, "reasoning": odd * 60, "answer": odd, "mode": "think", "domain": "math"}
        for i in range(8)
    ]
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    hard, existing, merged = (tmp_path / f"{n}.jsonl" for n in ("hard", "existing", "merged"))
    hard.write_text(text, encoding="utf-8")
    existing.write_text(text, encoding="utf-8")
    merge_hard_with_existing(hard, existing, merged)
    out = [json.loads(line) for line in merged.read_text(encoding="utf-8").split("\n") if line]
    assert len(out) >= 8 and all(r["prompt"] == odd for r in out)


@pytest.mark.parametrize("name", JSONL_READERS)
def test_files_are_not_read_with_splitlines(name):
    source = (ROOT / "scripts" / name).read_text(encoding="utf-8")
    assert re.findall(r".*\.read_text\([^)]*\)\.splitlines\(\).*", source) == []
