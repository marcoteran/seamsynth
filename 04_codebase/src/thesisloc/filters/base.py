"""Common estimator interface (ARCH-001 sections 1 and 2).

State contract (modern six-state vehicle model, ARCH-001 section 1.1):
x = [x, y, theta, theta_dot, v, phi]^T with units [m, m, rad, rad/s, m/s, rad].

Dropout contract (ARCH-001 section 1.5): the per-step availability mask b_k
selects measurement rows (H_k <- S_k H, R_k <- S_k R S_k^T); this masking is
the single dropout mechanism shared by ALL estimators.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EstimatorStep:
    """Per-step estimator output record.

    estimate: state estimate (length-6 tuple, units above).
    covariance: row-major covariance entries [state units squared].
    diagnostics: per-filter extras (NEES/NIS, model probabilities, lambda_i /
    gamma_i / D_j for MFKF, solver iterations for FGO).
    diverged: divergence flag per the ARCH-001 section 2 common conditions —
    divergence is a recorded outcome, never an exclusion.
    """

    time_s: float
    estimate: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    diverged: bool = False


class StateEstimator(abc.ABC):
    """Abstract estimator over the shared (f, h, Q, R, b_k) interface.

    Constructor stores config only (Q/R blocks, initialization x0/P0 —
    identical across filters per seed by experiment design).
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = dict(config or {})

    @abc.abstractmethod
    def predict(self, dt_s: float) -> None:
        """Time update over dt_s seconds."""

    @abc.abstractmethod
    def update(self, measurement: dict[str, tuple[float, ...]], mask: dict[str, bool]) -> None:
        """Measurement update using only channels with mask True (b_k row masking)."""

    @abc.abstractmethod
    def current_step(self) -> EstimatorStep:
        """Return the current estimate record."""
