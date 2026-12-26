"""What a stored result was measured on, so that it is reused only for the same run."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

UNRECORDED = "it does not say what it was measured on"
TRUST_UNRECORDED_HELP = (
    "Reuse results stored before they recorded their checkpoint and settings. You vouch that they match"
)
GRADING = 1  # raise it with every change to a grader that can change a score


@lru_cache(maxsize=None)
def _file_hash(path: str, size: int, mtime_ns: int) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def checkpoint_id(spec: Optional[str]) -> Optional[str]:
    """The contents of an adapter file and of its .json. A name that is no local file stays a name."""
    if not spec or str(spec).lower() == "none":
        return None
    path = Path(spec)
    if not path.is_file():
        return f"name:{spec}"
    files = [p for p in (path, path.with_suffix(".json")) if p.is_file()]
    stats = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    return "sha256:" + "+".join(_file_hash(*s)[:16] for s in stats)


def content_id(value: Any) -> str:
    """The same for the same benchmark items, settings or prompts, in every process."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def differences(stored: Optional[Dict[str, Any]], wanted: Dict[str, Any]) -> List[str]:
    """Why a stored result is not a result of the wanted run; empty when it is."""
    if not stored:
        return [UNRECORDED]
    return [f"{k} was {stored.get(k)!r}, now {wanted.get(k)!r}"
            for k in sorted(set(stored) | set(wanted)) if stored.get(k) != wanted.get(k)]


def summary_differences(summary_path: Path, wanted: Dict[str, Any]) -> List[str]:
    return differences(json.loads(summary_path.read_text()).get("identity"), wanted)


def is_of_run(row: Dict[str, Any], run: str, *, trust_unrecorded: bool = False) -> bool:
    """Whether a stored answer belongs to the run: ``content_id`` of its identity, kept in every row."""
    return row.get("run", run if trust_unrecorded else None) == run


def read_rows(path: Path) -> List[Dict[str, Any]]:
    """The rows of a .jsonl file. A line that a killed run left half written is skipped."""
    rows = []
    for line in path.read_text().split("\n") if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def summary_row(path: Path) -> Optional[Dict[str, Any]]:
    """The summary at the end of a finished .jsonl file."""
    return next((r for r in reversed(read_rows(path)) if r.get("summary")), None)


def finished_or_set_aside(path: Path, wanted: Dict[str, Any], *, trust_unrecorded: bool) -> bool:
    """``reusable_or_set_aside`` for a .jsonl file that holds its summary itself."""
    summary = summary_row(path)
    if summary is None:
        return False
    why = differences(summary.get("identity"), wanted)
    if not why or (why == [UNRECORDED] and trust_unrecorded):
        return True
    _set_aside([path], why)
    return False


def _set_aside(paths: List[Path], why: List[str]) -> None:
    keep = paths[0].parent / "other_runs" / content_id(paths[0].read_text())
    keep.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if path.exists():
            path.replace(keep / path.name)
    print(f"[not reused] {paths[0].name}: {'; '.join(why)}. Moved to {keep}", flush=True)


def reusable_or_set_aside(out_dir: Path, name: str, wanted: Dict[str, Any], *, trust_unrecorded: bool) -> bool:
    """Whether ``name``.summary.json in ``out_dir`` belongs to the wanted run.

    Results of another run are kept, but moved to ``out_dir``/other_runs/, where nothing reads them.
    """
    summary = out_dir / f"{name}.summary.json"
    if not summary.exists():
        return False
    why = summary_differences(summary, wanted)
    if not why or (why == [UNRECORDED] and trust_unrecorded):
        return True
    _set_aside([summary, out_dir / f"{name}.jsonl"], why)
    return False
