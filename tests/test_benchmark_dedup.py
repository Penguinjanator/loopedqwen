"""Training data must not contain the benchmarks. Made-up problems in the files' real shape."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_v3_dataset import BenchmarkDedup  # noqa: E402

FORMAT = " The input is given from Standard Input in the following format. Print the answer as a single integer."
STORIES = [
    "Takahashi stacks painted crates by weight and wants to know how many towers stay below the ceiling beam.",
    "A ferry carries goats across a river with seven islands, never leaving two rams alone on any shore.",
    "Each lighthouse blinks with its own period; find the first second in which all of them are dark at once.",
    "Given a grid of mirrors, count the cells from which a laser fired upward returns to where it started.",
]


@pytest.fixture
def repo(tmp_path):
    bench = tmp_path / "data" / "public_benchmarks"
    bench.mkdir(parents=True)
    rows = [{"question_title": "t", "question_content": s + FORMAT, "platform": "atcoder"} for s in STORIES]
    (bench / "test6.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return tmp_path


def test_livecodebench_problems_are_found(repo):
    dedup = BenchmarkDedup(repo)
    assert dedup.is_contaminated(STORIES[1] + FORMAT)
    assert dedup.is_contaminated("Solve this in Python.\n" + STORIES[2] + "\nReturn the second.")


def test_the_usual_phrases_alone_are_no_copy(repo):
    other = "Count the pairs of socks that match after the red ones have been thrown out of the drawer."
    assert not BenchmarkDedup(repo).is_contaminated(other + FORMAT)


def test_a_benchmark_file_that_adds_nothing_is_an_error(repo):
    bench = repo / "data" / "public_benchmarks"
    (bench / "new.jsonl").write_text(json.dumps({"task_description": STORIES[0]}))
    with pytest.raises(ValueError, match="new.jsonl adds nothing"):
        BenchmarkDedup(repo)
    (bench / "new.jsonl").unlink()
    pq.write_table(pa.table({"body": STORIES}), bench / "new.parquet")
    with pytest.raises(ValueError, match="new.parquet adds nothing"):
        BenchmarkDedup(repo)


def test_missing_benchmarks_are_named(repo, capsys):
    BenchmarkDedup(repo)
    warning = next(l for l in capsys.readouterr().out.splitlines() if "WARNING" in l)
    assert "gpqa_diamond.jsonl" in warning and "test6.jsonl" not in warning
