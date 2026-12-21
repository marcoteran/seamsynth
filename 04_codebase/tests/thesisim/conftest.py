"""Shared pytest configuration of the thesisim tests (markers only; ADR-084)."""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Register the thesisim markers.

    ``slow`` marks tests that build real runs or render figure sets, videos or GUI
    sessions (about 20 s or more each). They run by default, so the repository gates stay
    complete; ``pytest -m "not slow" 04_codebase/tests/thesisim`` is the fast subset.
    ``benchmark`` marks optional performance measurements (none are collected by default
    yet).
    """
    config.addinivalue_line(
        "markers", "slow: builds real runs or renders; deselect with -m 'not slow'"
    )
    config.addinivalue_line("markers", "benchmark: optional performance measurement")
