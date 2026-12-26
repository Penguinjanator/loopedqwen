"""The synthetic tasks must need the skill they are named after."""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.latent_tasks import build  # noqa: E402


def test_pointer_chain_answer_cannot_be_read_off_by_counting():
    items = [i for i in build("test", 400, tasks=("B",)) if i["prompt"].startswith("Follow the pointer map")]
    assert len(items) > 100
    counted = 0
    for item in items:
        pairs = re.findall(r"(\d+)->(\d+)", item["prompt"])
        start, hops = map(int, re.search(r"node (\d+) and follow next (\d+)", item["prompt"]).groups())
        node, nxt = str(start), dict(pairs)
        for _ in range(hops):
            node = nxt[node]
        assert node == item["answer"]
        counted += pairs[hops - 1][1] == item["answer"]
    assert counted < len(items) / 4, f"counting pairs answers {counted} of {len(items)} items"
