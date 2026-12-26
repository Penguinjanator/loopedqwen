"""The multi-arm vLLM evaluation: same items in every process, results reused only for the same run."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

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
