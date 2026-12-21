"""Factor-graph backend base interface (ARCH-001 section 3).

Fixed-lag sliding window over six-state platform states; factor activation is
driven by the availability mask b_k (structural dropout handling: a missing
channel means a missing factor, not a reweighted one). The head-to-head vs
IMM-EKF runs under the EXP-FGO-06 fairness contract (identical inputs, causal
estimate, identical metrics, compute accounting, pre-registered aggregate).
"""

from __future__ import annotations

import abc
from typing import Any


class FactorGraphBackend(abc.ABC):
    """Abstract fixed-lag FGO backend over the shared measurement stream."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = dict(config or {})
        # Window length W is pre-registered (candidate 100 steps at 0.1 s);
        # sensitivity over {25, 50, 100, 200} is a declared EXP-FGO-06 ablation.
        self.window_length = int(self.config.get("window_length", 100))

    @abc.abstractmethod
    def add_step(
        self,
        measurement: dict[str, tuple[float, ...]],
        mask: dict[str, bool],
        meta: dict | None = None,
        *,
        time_s: float | None = None,
    ) -> None:
        """Add the new state variable and the factors active under the mask.

        ``meta`` carries receiver-side side information (e.g. UWB anchor
        indices for the D6-gated range factors); never ground-truth labels.
        ``time_s`` is the realized measurement timestamp. Backends must use
        successive realized timestamps for motion factors.
        """

    @abc.abstractmethod
    def solve(self) -> Any:
        """Optimize the current window and return the causal current-state estimate."""
