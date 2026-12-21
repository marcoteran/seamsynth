"""Shared filter plumbing: config parsing, masked stacking, step records.

All filters consume one config dictionary shape so that per-seed comparisons
share identical (x0, P0, Q_w, R) blocks (ARCH-001 section 2 preamble). Every
numeric value is a declared config assumption — no legacy sigma is asserted
([SOURCE REVIEW]).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..models import vehicle
from .base import EstimatorStep

DEFAULT_Q_W = (1e-3, 1e-2, 1e-4)  # variances of [theta_ddot, v_dot, phi_ddot]
DEFAULT_R_VARIANCES: dict[str, tuple[float, ...]] = {
    "gnss": (4.0, 4.0),
    "rss": (9.0, 9.0),
    "imu": (1e-3, 1e-2),
    "odometer": (1e-2, 1e-3),
    "magnetometer": (1e-2,),  # D5-gated heading channel (declared assumption)
}


def parse_gaussian_config(config: dict[str, Any]) -> dict[str, Any]:
    """Normalize a filter config into arrays; validates Q/R shapes."""
    x0 = np.asarray(config.get("x0", np.zeros(vehicle.STATE_DIM)), dtype=float)
    if x0.shape != (vehicle.STATE_DIM,):
        raise ValueError(f"x0 must have shape ({vehicle.STATE_DIM},), got {x0.shape}")
    p0_raw = np.asarray(config.get("P0", np.ones(vehicle.STATE_DIM)), dtype=float)
    if p0_raw.ndim == 1:
        if p0_raw.shape != (vehicle.STATE_DIM,):
            raise ValueError(f"P0 diagonal must have length {vehicle.STATE_DIM}")
        P0 = np.diag(p0_raw)
    elif p0_raw.shape == (vehicle.STATE_DIM, vehicle.STATE_DIM):
        P0 = p0_raw
    else:
        raise ValueError(f"P0 must be a length-{vehicle.STATE_DIM} diagonal or full matrix")
    q_w = np.asarray(config.get("q_w", DEFAULT_Q_W), dtype=float)
    if q_w.shape != (vehicle.NOISE_DIM,):
        raise ValueError(f"q_w must have shape ({vehicle.NOISE_DIM},), got {q_w.shape}")
    r_variances = {
        channel: tuple(float(v) for v in variances)
        for channel, variances in {
            **DEFAULT_R_VARIANCES,
            **config.get("r_variances", {}),
        }.items()
    }
    for channel, variances in r_variances.items():
        expected = len(vehicle.CHANNEL_STATE_INDICES.get(channel, ()))
        if channel in vehicle.CHANNEL_STATE_INDICES and len(variances) != expected:
            raise ValueError(
                f"r_variances['{channel}'] must have {expected} entries, got {len(variances)}"
            )
    return {
        "x0": x0,
        "P0": P0,
        "q_w": q_w,
        "q_floor": float(config.get("q_floor", 1e-9)),
        "r_variances": r_variances,
        "trace_bound": float(config.get("trace_bound", 1e6)),
    }


def symmetrize(P: np.ndarray) -> np.ndarray:
    """Enforce covariance symmetry after arithmetic."""
    return 0.5 * (P + P.T)


def is_diverged(state: np.ndarray, covariance: np.ndarray, trace_bound: float) -> bool:
    """Common divergence conditions (ARCH-001 section 2): numerical failure or
    covariance-trace blow-up. Recorded as an outcome, never an exclusion."""
    if not (np.all(np.isfinite(state)) and np.all(np.isfinite(covariance))):
        return True
    return float(np.trace(covariance)) > trace_bound


def make_step(
    time_s: float,
    state: np.ndarray,
    covariance: np.ndarray,
    diagnostics: dict[str, Any],
    trace_bound: float,
) -> EstimatorStep:
    """Build the per-step output record with the divergence flag evaluated."""
    return EstimatorStep(
        time_s=time_s,
        estimate=tuple(float(v) for v in state),
        covariance=tuple(tuple(float(v) for v in row) for row in covariance),
        diagnostics=diagnostics,
        diverged=is_diverged(state, covariance, trace_bound),
    )
