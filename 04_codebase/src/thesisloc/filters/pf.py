"""Bootstrap (SIR) particle filter (baseline; ARCH-001 section 2.3; E1 basis
METH-006 — corpus names only 'Matlab Robotics Toolbox PF'; bootstrap SIR is
the E0 re-implementation decision).

N_p particles propagated through f with sampled process noise; masked Gaussian
likelihood weights; systematic resampling when N_eff < N_p/2; estimate =
weighted mean; covariance = weighted sample covariance. Process-noise draws
come from the seeded 'pf-process' child stream and resampling draws from the
'pf-resampling' child stream (simulation_architecture.md section 5).

Day 6 status: working implementation (E0 code artifact; no scientific result
is claimed by this module).
"""

from __future__ import annotations

import numpy as np

from ..models import vehicle
from ..utils.random import derive_child_seed
from ._common import make_step, parse_gaussian_config, symmetrize
from .base import EstimatorStep, StateEstimator


def systematic_resample(weights: np.ndarray, u0: float) -> np.ndarray:
    """Systematic resampling indices given one uniform draw u0 in [0, 1)."""
    n = len(weights)
    positions = (u0 + np.arange(n)) / n
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1.0  # guard against float round-off
    return np.searchsorted(cumulative, positions)


class BootstrapParticleFilter(StateEstimator):
    """Bootstrap SIR PF with seeded, deterministic sampling streams."""

    def __init__(self, config: dict | None = None, seed: int = 0):
        super().__init__(config)
        parsed = parse_gaussian_config(self.config)
        self.q_w = parsed["q_w"]
        self.r_variances = parsed["r_variances"]
        self.trace_bound = parsed["trace_bound"]
        self.n_particles = int(self.config.get("n_particles", 1000))
        if self.n_particles < 2:
            raise ValueError("n_particles must be >= 2")
        self._process_rng = np.random.default_rng(derive_child_seed(seed, "pf-process"))
        self._resample_rng = np.random.default_rng(derive_child_seed(seed, "pf-resampling"))
        init_rng = np.random.default_rng(derive_child_seed(seed, "pf-init"))
        self.particles = init_rng.multivariate_normal(
            parsed["x0"], parsed["P0"], size=self.n_particles
        )
        self.weights = np.full(self.n_particles, 1.0 / self.n_particles)
        self.time_s = 0.0
        self._diag: dict = {"n_eff": float(self.n_particles), "resampled": False}

    def predict(self, dt_s: float) -> None:
        noise = self._process_rng.normal(
            0.0, np.sqrt(self.q_w), size=(self.n_particles, vehicle.NOISE_DIM)
        )
        # Vectorized f_deterministic + G(x) w over all particles: identical
        # arithmetic to the per-particle EQ-005 transition (each G row has a
        # single nonzero entry, so the matmul reduces to elementwise products).
        p = self.particles
        x, y, theta, theta_dot, v, phi = (p[:, i] for i in range(vehicle.STATE_DIM))
        psi = theta + phi
        cos_psi, sin_psi = np.cos(psi), np.sin(psi)
        nxt = np.empty_like(p)
        nxt[:, 0] = x + dt_s * v * cos_psi - 0.5 * dt_s**2 * v * theta_dot * sin_psi
        nxt[:, 1] = y + dt_s * v * sin_psi + 0.5 * dt_s**2 * v * theta_dot * cos_psi
        nxt[:, 2] = theta + dt_s * theta_dot
        nxt[:, 3] = theta_dot
        nxt[:, 4] = v
        nxt[:, 5] = phi  # phi_dot == 0 reading (corpus-defect note, [MATH REVIEW])
        nxt[:, 0] += 0.5 * dt_s**2 * cos_psi * noise[:, 1]
        nxt[:, 1] += 0.5 * dt_s**2 * sin_psi * noise[:, 1]
        nxt[:, 2] += 0.5 * dt_s**2 * noise[:, 0]
        nxt[:, 3] += dt_s * noise[:, 0]
        nxt[:, 4] += dt_s * noise[:, 1]
        nxt[:, 5] += 0.5 * dt_s**2 * noise[:, 2]  # phi_ddot kick (declared reading)
        self.particles = nxt
        self.time_s += dt_s

    def update(self, measurement: dict[str, tuple[float, ...]], mask: dict[str, bool]) -> None:
        z, H, R, active = vehicle.stack_active_channels(measurement, mask, self.r_variances)
        self._diag = {"n_eff": None, "resampled": False, "active_channels": active}
        if z.size > 0:
            # Masked Gaussian log-likelihood: dropped channels simply leave it.
            predicted = self.particles @ H.T
            r_diag = np.diag(R)
            residuals = z - predicted
            # Wrap angular residual rows (e.g. the D5 magnetometer heading).
            offset = 0
            for channel in active:
                block = len(vehicle.CHANNEL_STATE_INDICES[channel])
                for row in vehicle.ANGULAR_CHANNELS.get(channel, ()):
                    col = offset + row
                    residuals[:, col] = np.mod(
                        residuals[:, col] + np.pi, 2.0 * np.pi
                    ) - np.pi
                offset += block
            log_weights = -0.5 * np.sum(residuals**2 / r_diag, axis=1)
            log_weights += np.log(self.weights + 1e-300)
            log_weights -= np.max(log_weights)
            self.weights = np.exp(log_weights)
            self.weights /= np.sum(self.weights)
        n_eff = 1.0 / float(np.sum(self.weights**2))
        self._diag["n_eff"] = n_eff
        if n_eff < self.n_particles / 2.0:
            u0 = float(self._resample_rng.uniform())
            indices = systematic_resample(self.weights, u0)
            self.particles = self.particles[indices]
            self.weights = np.full(self.n_particles, 1.0 / self.n_particles)
            self._diag["resampled"] = True

    def _moments(self) -> tuple[np.ndarray, np.ndarray]:
        mean = self.weights @ self.particles
        deviations = self.particles - mean
        cov = deviations.T @ (self.weights[:, None] * deviations)
        return mean, symmetrize(cov)

    def current_step(self) -> EstimatorStep:
        mean, cov = self._moments()
        return make_step(self.time_s, mean, cov, dict(self._diag), self.trace_bound)
