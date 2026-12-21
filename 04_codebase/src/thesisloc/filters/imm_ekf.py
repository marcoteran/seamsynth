"""IMM-EKF bridge baseline (ARCH-001 section 2.4; E1 basis METH-004).

M1: rectilinear EKF (six-state); M2: curvilinear EKF (augmented state with
phi_dot, 7 states); standard IMM cycle with a config Markov transition matrix
(pre-registered before comparative runs). State augmentation on M1->M2 entry
pads phi_dot with zero mean and a large config variance; truncation on exit
marginalizes phi_dot (row/column drop — exact Gaussian marginal). Combined
output = probability-weighted mixture in the common six-state space.

IMM adapts to maneuver regime, NOT to information content — exactly the
contrast CON-001 tests. Dropout handling is b_k row masking inside both model
filters (no observability accounting).

Day 6 status: working implementation (E0 code artifact; no scientific result
is claimed by this module).
"""

from __future__ import annotations

import math

import numpy as np

from ..models import vehicle
from ._common import make_step, parse_gaussian_config, symmetrize
from .base import EstimatorStep, StateEstimator

_PROB_FLOOR = 1e-12  # numerical floor; probability collapse is still recorded


class _ModelFilter:
    """One model-conditioned EKF (rectilinear n=6 or curvilinear n=7)."""

    def __init__(self, dim: int, x0: np.ndarray, P0: np.ndarray, q_w: np.ndarray, q_floor: float):
        self.dim = dim
        self.x = x0.copy()
        self.P = P0.copy()
        self.q_w = q_w
        self.q_floor = q_floor

    def predict(self, dt_s: float) -> None:
        if self.dim == vehicle.STATE_DIM:
            F = vehicle.jacobian_F(self.x, dt_s)
            Q = vehicle.process_noise_Q(self.x, dt_s, self.q_w, self.q_floor)
            self.x = vehicle.f_deterministic(self.x, dt_s)
        else:
            F = vehicle.jacobian_F_curvilinear(self.x, dt_s)
            Q = vehicle.process_noise_Q_curvilinear(self.x, dt_s, self.q_w, self.q_floor)
            self.x = vehicle.f_deterministic_curvilinear(self.x, dt_s)
        self.P = symmetrize(F @ self.P @ F.T + Q)

    def update(
        self, z: np.ndarray, H: np.ndarray, R: np.ndarray, active: list[str] | None = None
    ) -> float:
        """Masked EKF update; returns the Gaussian innovation log-likelihood."""
        innovation = vehicle.wrap_angular_rows(z - H @ self.x, active or [])
        S = H @ self.P @ H.T + R
        S_inv = np.linalg.inv(S)
        K = self.P @ H.T @ S_inv
        self.x = self.x + K @ innovation
        joseph = np.eye(self.dim) - K @ H
        self.P = symmetrize(joseph @ self.P @ joseph.T + K @ R @ K.T)
        _, logdet = np.linalg.slogdet(S)
        return -0.5 * (
            float(innovation @ S_inv @ innovation) + logdet + len(z) * math.log(2.0 * math.pi)
        )


def _to_dim(
    x: np.ndarray, P: np.ndarray, target_dim: int, phidot_pad_var: float
) -> tuple[np.ndarray, np.ndarray]:
    """Convert (x, P) between 6- and 7-state spaces (pad or marginalize phi_dot)."""
    dim = len(x)
    if dim == target_dim:
        return x.copy(), P.copy()
    if target_dim == vehicle.CURVILINEAR_STATE_DIM:  # augment: zero-mean, large-var pad
        x_out = np.zeros(target_dim)
        x_out[: vehicle.STATE_DIM] = x
        P_out = np.zeros((target_dim, target_dim))
        P_out[: vehicle.STATE_DIM, : vehicle.STATE_DIM] = P
        P_out[-1, -1] = phidot_pad_var
        return x_out, P_out
    # truncate: exact Gaussian marginal = drop phi_dot row/column
    return x[: vehicle.STATE_DIM].copy(), P[: vehicle.STATE_DIM, : vehicle.STATE_DIM].copy()


class ImmEkf(StateEstimator):
    """Two-model IMM-EKF over the shared (f, h, Q, R, b_k) interface."""

    def __init__(self, config: dict | None = None):
        super().__init__(config)
        parsed = parse_gaussian_config(self.config)
        self.r_variances = parsed["r_variances"]
        self.trace_bound = parsed["trace_bound"]
        self.phidot_pad_var = float(self.config.get("phidot_pad_var", 0.1))
        pi = np.asarray(self.config.get("transition_matrix", [[0.95, 0.05], [0.05, 0.95]]))
        if pi.shape != (2, 2) or not np.allclose(pi.sum(axis=1), 1.0):
            raise ValueError("transition_matrix must be 2x2 with rows summing to 1")
        self.transition_matrix = pi
        self.mu = np.asarray(self.config.get("initial_model_probs", [0.5, 0.5]), dtype=float)
        if self.mu.shape != (2,) or not math.isclose(float(self.mu.sum()), 1.0, rel_tol=1e-9):
            raise ValueError("initial_model_probs must be two probabilities summing to 1")

        x0, P0 = parsed["x0"], parsed["P0"]
        x0_c, P0_c = _to_dim(x0, P0, vehicle.CURVILINEAR_STATE_DIM, self.phidot_pad_var)
        self.models = [
            _ModelFilter(vehicle.STATE_DIM, x0, P0, parsed["q_w"], parsed["q_floor"]),
            _ModelFilter(
                vehicle.CURVILINEAR_STATE_DIM, x0_c, P0_c, parsed["q_w"], parsed["q_floor"]
            ),
        ]
        self.time_s = 0.0
        self._diag: dict = {
            "model_probs": self.mu.tolist(),
            "active_channels": [],
            "nis": None,
            "nis_dof": None,
        }

    def _mix(self) -> None:
        """Model-conditioned mixing with augmentation/truncation between dims."""
        c = self.transition_matrix.T @ self.mu  # predicted model probabilities
        c = np.clip(c, _PROB_FLOOR, None)
        mixed: list[tuple[np.ndarray, np.ndarray]] = []
        for j, model_j in enumerate(self.models):
            mu_ij = self.transition_matrix[:, j] * self.mu / c[j]
            x_mix = np.zeros(model_j.dim)
            parts = []
            for i, model_i in enumerate(self.models):
                x_ij, P_ij = _to_dim(model_i.x, model_i.P, model_j.dim, self.phidot_pad_var)
                parts.append((mu_ij[i], x_ij, P_ij))
                x_mix += mu_ij[i] * x_ij
            P_mix = np.zeros((model_j.dim, model_j.dim))
            for weight, x_ij, P_ij in parts:
                d = x_ij - x_mix
                P_mix += weight * (P_ij + np.outer(d, d))
            mixed.append((x_mix, symmetrize(P_mix)))
        for model, (x_mix, P_mix) in zip(self.models, mixed):
            model.x, model.P = x_mix, P_mix
        self.mu = c / c.sum()

    def predict(self, dt_s: float) -> None:
        self._mix()
        for model in self.models:
            model.predict(dt_s)
        self.time_s += dt_s

    def update(self, measurement: dict[str, tuple[float, ...]], mask: dict[str, bool]) -> None:
        # Mixture-level NIS, recorded BEFORE the model-conditioned updates so
        # that (x, P) here are the predicted combined moments — the same
        # convention the EKF/UKF use for their own NIS. Without this the
        # IMM-EKF reports no NIS at all, leaving the mandated comparison
        # baseline with an empty consistency column (Step 8 correction C-011).
        nis, nis_dof = self._mixture_nis(measurement, mask)

        log_likelihoods = np.zeros(2)
        active_names: list[str] = []
        for j, model in enumerate(self.models):
            z, H, R, active = vehicle.stack_active_channels(
                measurement, mask, self.r_variances, state_dim=model.dim
            )
            active_names = active
            if z.size == 0:
                continue  # dropout: prediction-only; likelihood contribution neutral
            log_likelihoods[j] = model.update(z, H, R, active)
        if active_names:
            log_posterior = np.log(np.clip(self.mu, _PROB_FLOOR, None)) + log_likelihoods
            log_posterior -= np.max(log_posterior)
            posterior = np.exp(log_posterior)
            self.mu = np.clip(posterior / posterior.sum(), _PROB_FLOOR, None)
            self.mu /= self.mu.sum()
        self._diag = {
            "model_probs": self.mu.tolist(),
            "active_channels": active_names,
            "nis": nis,
            "nis_dof": nis_dof,
        }

    def _mixture_nis(
        self, measurement: dict[str, tuple[float, ...]], mask: dict[str, bool]
    ) -> tuple[float | None, int | None]:
        """NIS of the combined (mixture) prediction against this step's stack.

        Uses the probability-weighted six-state moments, so the innovation
        covariance S = H P H^T + R carries the mixture spread across models,
        not just one model-conditioned covariance. Returns (None, None) on a
        full dropout step (no measurement, no update, no NIS) or if S is
        singular — an invalid step is recorded as invalid, never as a number.
        """
        z, H, R, active = vehicle.stack_active_channels(
            measurement, mask, self.r_variances, state_dim=vehicle.STATE_DIM
        )
        if z.size == 0:
            return None, None
        x_pred, P_pred = self._combined()
        innovation = vehicle.wrap_angular_rows(z - H @ x_pred, active)
        S = H @ P_pred @ H.T + R
        try:
            return float(innovation @ np.linalg.solve(S, innovation)), int(z.size)
        except np.linalg.LinAlgError:
            return None, None

    def _combined(self) -> tuple[np.ndarray, np.ndarray]:
        """Probability-weighted mixture in the common six-state space."""
        x_parts, P_parts = [], []
        for model in self.models:
            x6, P6 = _to_dim(model.x, model.P, vehicle.STATE_DIM, self.phidot_pad_var)
            x_parts.append(x6)
            P_parts.append(P6)
        x = sum(mu_j * xp for mu_j, xp in zip(self.mu, x_parts))
        P = np.zeros((vehicle.STATE_DIM, vehicle.STATE_DIM))
        for mu_j, xp, Pp in zip(self.mu, x_parts, P_parts):
            d = xp - x
            P += mu_j * (Pp + np.outer(d, d))
        return x, symmetrize(P)

    def current_step(self) -> EstimatorStep:
        x, P = self._combined()
        return make_step(self.time_s, x, P, dict(self._diag), self.trace_bound)
