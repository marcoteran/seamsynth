"""Test bootstrap: make the src-layout package importable without install."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

CODEBASE_ROOT = Path(__file__).resolve().parents[1]
SRC = CODEBASE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
SCRIPTS = CODEBASE_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


@pytest.fixture
def repo_root() -> Path:
    """Repository root for tests that validate cross-tree provenance."""
    return CODEBASE_ROOT.parent
