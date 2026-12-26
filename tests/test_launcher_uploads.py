"""A launcher that sends an evaluation script to a pod also sends the repository files it imports.

The pod's clone is of a published branch, so a file that is not sent is missing there or is an older one.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _repo_file(module: str):
    path = module.replace(".", "/") + ".py"
    return next((p for p in (path, f"scripts/{path}") if (ROOT / p).is_file()), None)


def _imports(rel: str) -> set:
    names = []
    for node in ast.parse((ROOT / rel).read_text()).body:
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names += [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
    return {p for p in map(_repo_file, names) if p}


def _needed(rel: str) -> set:
    todo, seen = [rel], {rel}
    while todo:
        new = _imports(todo.pop()) - seen
        seen |= new
        todo += new
    return seen


def _file_lists():
    for launcher in sorted((ROOT / "scripts").glob("runpod_*.py")):
        for node in ast.walk(ast.parse(launcher.read_text())):
            if isinstance(node, (ast.List, ast.Tuple)):
                files = [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
                yield files, f"{launcher.stem}-{len(files)}-files"


def _upload_lists():
    for files, name in _file_lists():
        evals = [f for f in files if "eval_" in f and f.endswith(".py") and (ROOT / f).is_file()]
        if evals:
            yield pytest.param(files, evals, id=name)


@pytest.mark.parametrize("files, evals", _upload_lists())
def test_evaluation_scripts_are_sent_with_what_they_import(files, evals):
    missing = set().union(*map(_needed, evals)) - set(files)
    assert not missing


@pytest.mark.parametrize("files", [
    pytest.param(files, id=name) for files, name in _file_lists() if "scripts/train_v3_rlvr.py" in files
])
def test_the_rlvr_trainer_is_sent_with_what_runs_model_code_for_it(files):
    """It imports the checker inside a function: an older one in the clone runs the code without the sandbox."""
    assert not (_needed("scripts/distill_v3_direct.py") | {"code_sandbox.py"}) - set(files)
