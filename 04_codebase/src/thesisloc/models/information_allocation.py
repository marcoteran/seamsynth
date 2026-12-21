"""Information-gain allocation (IGA) for federated fusion (Part 2 successor, STEP 10F).

For a branch with measurement block (H, R) and the shared prior covariance P = L L^T, the
information gain is the Gaussian mutual information between the state and the branch
measurement given the prior,

    g = 1/2 log det(I + L^T H^T R^+ H L).

It depends on the branch only through its likelihood information H^T R^+ H and on the prior only
through P, so it is unchanged by any invertible re-representation of the observations, by an
invertible change of state coordinates applied covariantly, and by an exactly correlated
duplicate row whose singular R is modelled exactly (pseudo-inverse). The allocation normalises the
gains over the active branches (sum one), the same information budget as the fixed-weight parent.

Design record: ``02_audits/successor_part2/step10F_research_proof_2026-10-21.md`` (E0 until the
preregistered experiments EXP-INV-11 / EXP-IGA-12 are executed).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

PINV_RCOND = 1e-12


def branch_information(H: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Return the symmetric likelihood information H^T R^+ H of one branch."""
    H = np.atleast_2d(np.asarray(H, dtype=float))
    R = np.atleast_2d(np.asarray(R, dtype=float))
    if H.shape[0] != R.shape[0] or R.shape[0] != R.shape[1]:
        raise ValueError("H rows must match the square R")
    info = H.T @ np.linalg.pinv(R, rcond=PINV_RCOND, hermitian=True) @ H
    return 0.5 * (info + info.T)


def information_gain(P: np.ndarray, H: np.ndarray, R: np.ndarray) -> float:
    """Return g = 1/2 log det(I + L^T H^T R^+ H L) in nats (P = L L^T, positive definite)."""
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("P must be square")
    L = np.linalg.cholesky(0.5 * (P + P.T))
    M = branch_information(H, R)
    if M.shape != P.shape:
        raise ValueError("H columns must match the state dimension of P")
    A = np.eye(P.shape[0]) + L.T @ M @ L
    sign, logdet = np.linalg.slogdet(0.5 * (A + A.T))
    if sign <= 0.0 or not np.isfinite(logdet):
        raise FloatingPointError("I + L^T M L must be positive definite")
    return 0.5 * float(logdet)


def information_gain_factors(gains: Mapping[str, float]) -> dict[str, float]:
    """Normalise non-negative gains over the given (active) branches to sum one.

    Branches absent from ``gains`` are inactive and receive no factor. If every gain is zero
    (no branch carries information about the state) every factor is zero.
    """
    values = {str(name): float(value) for name, value in gains.items()}
    for name, value in values.items():
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"information gain of {name!r} must be finite and non-negative")
    total = sum(values.values())
    if total <= 0.0:
        return {name: 0.0 for name in values}
    return {name: value / total for name, value in values.items()}
