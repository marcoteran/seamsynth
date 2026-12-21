"""Extended Kalman filter (baseline; ARCH-001 section 2.1; E1 basis METH-004
component, Teran2018b section 3).

Six-state vehicle model; first-order linearization F = df/dx at the current
estimate; Joseph-form update (E0 implementation choice, numerical symmetry);
deliberately dropout-naive beyond b_k row masking (section 1.5). Q uses the
Day 3 structured form G Q_w G^T + floor; the legacy 7-diagonal alternative
remains an EXP-REPRO-03 reproduction arm, not implemented here [MATH REVIEW].

Day 6 status: working implementation (E0 code artifact — implementation
correctness is test-backed; no scientific result is claimed by this module).
"""

from __future__ import annotations

import numpy as np

from ..models import vehicle
from ._common import make_step, parse_gaussian_config, symmetrize
from .base import EstimatorStep, StateEstimator


class ExtendedKalmanFilter(StateEstimator):
    """EKF over the shared (f, h, Q, R, b_k) interface.

    ``channels`` restricts which measurement channels this instance consumes
    (used by the federated local filters); default is all channels.
    """

    def __init__(self, config: dict | None = None, channels: tuple[str, ...] | None = None):
        super().__init__(config)
        parsed = parse_gaussian_config(self.config)
        self.x = parsed["x0"].copy()
        self.P = parsed["P0"].copy()
        self.q_w = parsed["q_w"]
        self.q_floor = parsed["q_floor"]
        self.r_variances = parsed["r_variances"]
        self.trace_bound = parsed["trace_bound"]
        self.channels = tuple(channels) if channels is not None else vehicle.CHANNELS
        capture = self.config.get("diagnostics_capture", False)
        if not isinstance(capture, bool):
            raise ValueError("diagnostics_capture must be Boolean")
        # Opt-in diagnostic logging: when True, update() additionally stores
        # copies of the innovation and its covariance. The estimator math is
        # identical in both settings (copies of already-computed arrays only).
        self.diagnostics_capture = capture
        self.time_s = 0.0
        self._diag: dict = {"nis": None, "nis_dof": None, "active_channels": []}

    def predict(self, dt_s: float) -> None:
        F = vehicle.jacobian_F(self.x, dt_s)
        Q = vehicle.process_noise_Q(self.x, dt_s, self.q_w, self.q_floor)
        self.x = vehicle.f_deterministic(self.x, dt_s)
        self.P = symmetrize(F @ self.P @ F.T + Q)
        self.time_s += dt_s

    def update(self, measurement: dict[str, tuple[float, ...]], mask: dict[str, bool]) -> None:
        restricted_mask = {ch: mask.get(ch, False) for ch in self.channels}
        z, H, R, active = vehicle.stack_active_channels(
            measurement, restricted_mask, self.r_variances
        )
        self._diag = {"nis": None, "nis_dof": None, "active_channels": active}
        if z.size == 0:
            return  # full dropout at this step: prediction-only, no imputation
        innovation = vehicle.wrap_angular_rows(z - H @ self.x, active)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        joseph = np.eye(vehicle.STATE_DIM) - K @ H
        self.P = symmetrize(joseph @ self.P @ joseph.T + K @ R @ K.T)
        self._diag["nis"] = float(innovation @ np.linalg.solve(S, innovation))
        # Degrees of freedom of THIS step's NIS: the masked innovation
        # dimension, which changes with dropout (Step 8 correction C-006).
        self._diag["nis_dof"] = int(z.size)
        if self.diagnostics_capture:
            self._diag["innovation"] = innovation.copy()
            self._diag["innovation_covariance"] = S.copy()

    def current_step(self) -> EstimatorStep:
        return make_step(self.time_s, self.x, self.P, dict(self._diag), self.trace_bound)

    def linearization(self, dt_s: float) -> np.ndarray:
        """Jacobian F at the current estimate (feeds EQ-007 O_L,k stacking)."""
        return vehicle.jacobian_F(self.x, dt_s)
