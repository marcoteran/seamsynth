"""Oracle segment-label channel for explicitly labelled ``[ORACLE]`` arms (REQ-EST-054/056).

The thesis rule is that segment labels never reach runtime estimators, except in
explicitly labelled oracle upper-bound arms. This module is that single path.

- The import-linter contract forbids ``thesisim.estimation`` from importing it and
  allow-lists exactly one edge: ``thesisim.estimation.oracle_arms -> thesisim.oracle.segments``.
- At run time it refuses any consumer whose class is not a declared oracle arm.
- It reads only ``time_s`` and ``segment_label`` of the same bundle's hash-verified
  ``truth_log.parquet`` and maps them to ``indoor``/``transition``/``outdoor``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from thesisim.core.errors import ConfigError, LeakageError
from thesisim.models.sensor_log import verified_artifact

TRUTH_LOG = "truth_log.parquet"
CONTEXTS = ("indoor", "transition", "outdoor")


def declared_oracle_arm(cls: type[Any]) -> type[Any]:
    """Class decorator declaring an ``[ORACLE]`` arm, the only permitted consumer."""
    cls.oracle_segment_arm = True
    return cls


def context_of(segment: str | None) -> str:
    """Map a truth segment label (``indoor_A``, ``transition_B``, ``outdoor``) to a context."""
    if segment is None:
        raise ConfigError("Truth sample has no segment label")
    for context in CONTEXTS:
        if segment.startswith(context):
            return context
    raise ConfigError(f"Unknown segment label {segment!r}")


class OracleSegmentChannel:
    """True segment context at query times, for one declared oracle arm."""

    def __init__(self, bundle: Path, consumer: object) -> None:
        if getattr(type(consumer), "oracle_segment_arm", False) is not True:
            raise LeakageError(
                f"{type(consumer).__name__} is not a declared [ORACLE] arm; segment labels "
                "never reach ordinary estimators"
            )
        path, self.sha256 = verified_artifact(bundle, TRUTH_LOG)
        table = pq.read_table(path, columns=["time_s", "segment_label"])
        self.time_s = table.column("time_s").to_numpy()
        if self.time_s.size < 1 or np.any(np.diff(self.time_s) <= 0):
            raise ConfigError("Truth log times must be strictly increasing")
        self.context = [context_of(s) for s in table.column("segment_label").to_pylist()]
        self.queries = 0

    def at(self, time_s: float) -> str:
        """Context of the latest truth sample at or before ``time_s`` (clamped to the log)."""
        self.queries += 1
        i = int(np.searchsorted(self.time_s, time_s, side="right")) - 1
        return self.context[min(max(i, 0), len(self.context) - 1)]
