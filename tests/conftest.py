import os
import sys
from pathlib import Path

import pytest

LEGACY = Path(os.environ.get("PATTERNENHANCER_LEGACY", "/nonexistent"))


@pytest.fixture
def legacy(monkeypatch):
    """legacy("NCC1701") puts that original repository (and tricorder) on the path for this test only."""
    before = set(sys.modules)
    root = Path(__file__).parents[1]  # `python -m pytest` adds it, and our Bridge would hide the original one
    monkeypatch.setattr(sys, "path", [p for p in sys.path if Path(p).resolve() != root])

    def add(repo):
        if not (LEGACY / repo).is_dir():
            pytest.skip(f"original repository {repo} not found: set PATTERNENHANCER_LEGACY")
        monkeypatch.syspath_prepend(str(LEGACY / "tricorder"))
        monkeypatch.syspath_prepend(str(LEGACY / repo))

    yield add
    # the originals use generic top-level names (Bridge, Engineering, models, utils): forget them
    for name in set(sys.modules) - before:
        if name.split(".")[0] in ("Bridge", "Engineering", "models", "utils", "utilities", "losses", "tricorder"):
            del sys.modules[name]
