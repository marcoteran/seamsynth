"""Oracle-error-model channel for dummy position models (REQ-MDL-041..044).

Dummy models emulate a validated ML position model by adding a configured error to the
true position, so they must read truth. This module is their single path to it.

- It is a separate package. The import-linter contract forbids ``thesisim.models`` and
  ``thesisim.estimation`` from importing it, and allow-lists exactly one edge:
  ``thesisim.models.dummy -> thesisim.oracle.channel``.
- At run time the channel refuses any consumer whose class is not declared a dummy
  model. Ordinary estimators therefore cannot obtain it even through the API.
- It reads only ``truth_log.parquet`` of the same sensor bundle, after verifying the
  file's hash against the bundle manifest. It returns positions, building, room and zone
  membership, nothing else.

Everything produced through it is labelled ``DUMMY (oracle-error-model)``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from thesisim.core.errors import ConfigError, LeakageError
from thesisim.models.sensor_log import verified_artifact

LABEL = "DUMMY (oracle-error-model)"
TRUTH_LOG = "truth_log.parquet"
_COLUMNS = ["time_s", "body_position_enu_m", "building_id", "room_id", "zone_ids"]


def declared_dummy(cls: type[Any]) -> type[Any]:
    """Class decorator that declares a dummy model, the only permitted channel consumer."""
    cls.oracle_error_model_dummy = True
    return cls


class OracleErrorModelChannel:
    """Truth position and membership at query times, for one declared dummy consumer."""

    label = LABEL

    def __init__(self, bundle: Path, consumer: object) -> None:
        if getattr(type(consumer), "oracle_error_model_dummy", False) is not True:
            raise LeakageError(
                f"{type(consumer).__name__} is not a declared dummy model; the "
                "oracle-error-model channel is disabled for ordinary estimators"
            )
        path, self.sha256 = verified_artifact(bundle, TRUTH_LOG)
        table = pq.read_table(path, columns=_COLUMNS)
        self.time_s = table.column("time_s").to_numpy()
        if self.time_s.size < 1 or np.any(np.diff(self.time_s) <= 0):
            raise ConfigError("Truth log times must be strictly increasing")
        position = np.asarray(table.column("body_position_enu_m").to_pylist(), dtype=np.float64)
        self.xy = position[:, :2]
        self.building = table.column("building_id").to_pylist()
        self.room = table.column("room_id").to_pylist()
        self.zones = table.column("zone_ids").to_pylist()
        self.queries = 0

    def covers(self, time_s: float) -> bool:
        """Whether a truth sample brackets ``time_s`` (reports may outlive the walk)."""
        return bool(self.time_s[0] <= time_s <= self.time_s[-1])

    def _index(self, time_s: float) -> int:
        if not self.covers(time_s):
            raise ConfigError(f"Oracle query at {time_s} s is outside the truth log")
        return int(np.searchsorted(self.time_s, time_s, side="right")) - 1

    def position(self, time_s: float) -> tuple[float, float]:
        """True planar body position in ENU metres, linearly interpolated in time."""
        self.queries += 1
        i = self._index(time_s)
        if i == self.time_s.size - 1:
            return float(self.xy[i, 0]), float(self.xy[i, 1])
        w = (time_s - self.time_s[i]) / (self.time_s[i + 1] - self.time_s[i])
        xy = (1 - w) * self.xy[i] + w * self.xy[i + 1]
        return float(xy[0]), float(xy[1])

    def membership(self, time_s: float) -> tuple[str | None, str | None, tuple[str, ...]]:
        """Building, room and zones of the latest truth sample at or before ``time_s``."""
        self.queries += 1
        i = self._index(time_s)
        return self.building[i], self.room[i], tuple(self.zones[i] or ())
