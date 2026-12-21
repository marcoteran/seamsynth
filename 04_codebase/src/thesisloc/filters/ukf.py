"""Unscented Kalman filter (baseline; ARCH-001 section 2.2; E1 basis METH-005).

Scaled unscented transform with corpus parameters alpha=1, kappa=0, beta=2;
2n+1 sigma points through the full nonlinear f; measurement update linear
(H selection) so the UT applies to prediction only; Cholesky with
eigenvalue-clipping fallback (logged) on square-root failure.

Day 6 status: working implementation (E0 code artifact; no scientific result
is claimed by this module).
"""

from __future__ import annotations

import numpy as np

from ..models import vehicle
from ._common import make_step, parse_gaussian_config, symmetrize
from .base import EstimatorStep, StateEstimator

UT_ALPHA = 1.0  # corpus value (METH-005, E1)
UT_KAPPA = 0.0
UT_BETA = 2.0


def _matrix_sqrt_with_fallback(P: np.ndarray) -> tuple[np.ndarray, bool]:
    """Cholesky square root; eigenvalue-clipping fallback on failure (logged)."""
    try:
        return np.linalg.cholesky(P), False
    except np.linalg.LinAlgError:
        eigenvalues, eigenvectors = np.linalg.eigh(symmetrize(P))
        clipped = np.clip(eigenvalues, 1e-12, None)
        return eigenvectors @ np.diag(np.sqrt(clipped)), True


class UnscentedKalmanFilter(StateEstimator):
    """UKF: UT prediction over f, linear (selection-matrix) measurement update."""

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        parsed = parse_gaussian_config(self.config)
        self.x = parsed["x0"].copy()
        self.P = parsed["P0"].copy()
        self.q_w = parsed["q_w"]
        self.q_floor = parsed["q_floor"]
        self.r_variances = parsed["r_variances"]
        self.trace_bound = parsed["trace_bound"]
        self.time_s = 0.0
        self._diag: dict = {
            "nis": None,
            "nis_dof": None,
            "active_channels": [],
            "sqrt_fallback": False,
        }

        n = vehicle.STATE_DIM
        lam = UT_ALPHA**2 * (n + UT_KAPPA) - n
        self._n = n
        self._lambda = lam
        self._wm = np.full(2 * n + 1, 1.0 / (2.0 * (n + lam)))
        self._wc = self._wm.copy()
        self._wm[0] = lam / (n + lam)
        self._wc[0] = lam / (n + lam) + (1.0 - UT_ALPHA**2 + UT_BETA)

    def _sigma_points(self) -> tuple[np.ndarray, bool]:
        root, fallback = _matrix_sqrt_with_fallback((self._n + self._lambda) * self.P)
        points = np.empty((2 * self._n + 1, self._n))
        points[0] = self.x
        for i in range(self._n):
            points[1 + i] = self.x + root[:, i]
            points[1 + self._n + i] = self.x - root[:, i]
        return points, fallback

    def predict(self, dt_s: float) -> None:
        points, fallback = self._sigma_points()
        propagated = np.array([vehicle.f_deterministic(p, dt_s) for p in points])
        mean = self._wm @ propagated
        deviations = propagated - mean
        cov = deviations.T @ (self._wc[:, None] * deviations)
        Q = vehicle.process_noise_Q(self.x, dt_s, self.q_w, self.q_floor)
        self.x = mean
        self.P = symmetrize(cov + Q)
        self.time_s += dt_s
        self._diag = {
            "nis": None,
            "nis_dof": None,
            "active_channels": [],
            "sqrt_fallback": fallback,
        }

    def update(self, measurement: dict[str, tuple[float, ...]], mask: dict[str, bool]) -> None:
        z, H, R, active = vehicle.stack_active_channels(measurement, mask, self.r_variances)
        self._diag["active_channels"] = active
        if z.size == 0:
            return  # dropout: prediction-only step (mask discipline, section 1.5)
        innovation = vehicle.wrap_angular_rows(z - H @ self.x, active)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        joseph = np.eye(vehicle.STATE_DIM) - K @ H
        self.P = symmetrize(joseph @ self.P @ joseph.T + K @ R @ K.T)
        self._diag["nis"] = float(innovation @ np.linalg.solve(S, innovation))
        # Masked innovation dimension for this step (Step 8 correction C-006).
        self._diag["nis_dof"] = int(z.size)

    def current_step(self) -> EstimatorStep:
        return make_step(self.time_s, self.x, self.P, dict(self._diag), self.trace_bound)
