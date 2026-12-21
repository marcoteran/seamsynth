"""Factor definitions (ARCH-001 section 3.2).

Residuals are weighted by the information (inverse covariance) of their
source. Activation condition = the availability mask b_k: a factor is
instantiated only when its channel delivered a measurement (structural
dropout handling — a missing channel is a missing factor). RSS
pseudo-position factors are 2D only (Day 3 contract: no RSS-derived heading
factor). Magnetic (D5) and UWB (D6) factors remain advisor-gated interfaces.

Sign conventions (ARCH-001 section 3.2): measurement residual r = z - h(x);
motion residual r = x_{k+1} - f(x_k); prior residual r = x - x_prior.

Day 6 status: working residuals/Jacobians for prior, motion, IMU, odometer,
GNSS, and RSS factors (E0 code artifact; comparator role per D2, no FGO
novelty claimed).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..models import vehicle


@dataclass
class Factor:
    """Base factor: connected variable step indices + covariance block.

    covariance: row-major entries of Sigma for this factor's residual
    (units: squared units of the residual components).
    """

    steps: tuple[int, ...]
    covariance: tuple[tuple[float, ...], ...] = field(default=())

    def covariance_matrix(self) -> np.ndarray:
        cov = np.asarray(self.covariance, dtype=float)
        if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.size == 0:
            raise ValueError(f"{type(self).__name__} requires a square covariance block")
        return cov

    def sqrt_information(self) -> np.ndarray:
        """L such that Sigma^-1 = L L^T; whitening uses L^T r.

        Cached after the first call: a factor's covariance block is fixed at
        construction, so recomputing the Cholesky per solver iteration is
        pure waste (identical numbers, measured hot path).
        """
        cached = getattr(self, "_sqrt_info_cache", None)
        if cached is None:
            cached = np.linalg.cholesky(np.linalg.inv(self.covariance_matrix()))
            self._sqrt_info_cache = cached
        return cached

    def information_matrix(self) -> np.ndarray:
        """Cached inverse covariance used by the identity-loss fast path."""
        cached = getattr(self, "_information_cache", None)
        if cached is None:
            cached = np.linalg.inv(self.covariance_matrix())
            self._information_cache = cached
        return cached

    def residual(self, states) -> np.ndarray:
        """Residual r evaluated at the connected states (one array per step)."""
        raise NotImplementedError(f"{type(self).__name__} residual is not implemented.")

    def jacobians(self, states) -> list[np.ndarray]:
        """dr/dx_i for each connected state, same order as ``steps``."""
        raise NotImplementedError(f"{type(self).__name__} jacobians are not implemented.")


@dataclass
class PriorFactor(Factor):
    """Unary prior on the oldest window state; carries marginalization fill-in
    (dense 6x6 information from Schur-complement marginalization)."""

    prior_mean: tuple[float, ...] = ()

    def residual(self, states) -> np.ndarray:
        (x,) = states
        return np.asarray(x, dtype=float) - np.asarray(self.prior_mean, dtype=float)

    def jacobians(self, states) -> list[np.ndarray]:
        return [np.eye(vehicle.STATE_DIM)]


@dataclass
class MotionFactor(Factor):
    """Binary factor (x_k, x_{k+1}): r = x_{k+1} - f(x_k); Sigma = Q_k
    (structured per ARCH-001 section 1.3, PSD-floored)."""

    sampling_time_s: float = 0.1

    def residual(self, states) -> np.ndarray:
        x_k, x_next = (np.asarray(s, dtype=float) for s in states)
        return x_next - vehicle.f_deterministic(x_k, self.sampling_time_s)

    def jacobians(self, states) -> list[np.ndarray]:
        x_k = np.asarray(states[0], dtype=float)
        return [-vehicle.jacobian_F(x_k, self.sampling_time_s), np.eye(vehicle.STATE_DIM)]


@dataclass
class _UnaryChannelFactor(Factor):
    """Unary selection-channel factor: r = z - H_c x (linear h, section 1.4)."""

    measurement: tuple[float, ...] = ()
    channel: str = ""

    def _h_matrix(self) -> np.ndarray:
        cached = getattr(self, "_h_matrix_cache", None)
        if cached is None:
            cached = vehicle.channel_h_matrix(self.channel)
            self._h_matrix_cache = cached
        return cached

    def residual(self, states) -> np.ndarray:
        (x,) = states
        return np.asarray(self.measurement, dtype=float) - self._h_matrix() @ np.asarray(
            x, dtype=float
        )

    def jacobians(self, states) -> list[np.ndarray]:
        cached = getattr(self, "_jacobian_cache", None)
        if cached is None:
            cached = -self._h_matrix()
            self._jacobian_cache = cached
        return [cached]


@dataclass
class ImuFactor(_UnaryChannelFactor):
    """Unary rate factor: r = [theta_dot_IMU; v_IMU] - [theta_dot_k; v_k]
    (2x2 diagonal). Rate-level unary mirrors EQ-006 for comparability; IMU
    preintegration is a config-gated variant, default off."""

    channel: str = "imu"


@dataclass
class OdometerFactor(_UnaryChannelFactor):
    """Unary factor: r = [v_odo; phi_odo] - [v_k; phi_k] (2x2 diagonal)."""

    channel: str = "odometer"


@dataclass
class GnssFactor(_UnaryChannelFactor):
    """Unary factor: r = [x_GPS; y_GPS] - [x_k; y_k] (2x2; urban-canyon
    segments raise sigma per scenario script). Active only when b_k(GNSS)=1."""

    channel: str = "gnss"


@dataclass
class RssPositionFactor(_UnaryChannelFactor):
    """Unary factor: r = [x_RSS; y_RSS] - [x_k; y_k] (2x2, from the RSS front
    end). 2D only — no heading component (Day 3 contract)."""

    channel: str = "rss"


@dataclass
class UwbRangeFactor(Factor):
    """Unary per-anchor range factor (D6 arm): r = d_j - ||p_k - p_anchor||
    (scalar; ARCH-001 section 3.2). Anchor positions are known map constants
    (section 3.1). Active only for anchors that delivered a range (mask/meta
    discipline: an out-of-range anchor is a missing factor)."""

    range_m: float = 0.0
    anchor_m: tuple[float, float] = (0.0, 0.0)

    def _range_at(self, x: np.ndarray) -> float:
        return float(
            np.hypot(x[0] - self.anchor_m[0], x[1] - self.anchor_m[1])
        )

    def residual(self, states) -> np.ndarray:
        (x,) = (np.asarray(s, dtype=float) for s in states)
        return np.array([self.range_m - self._range_at(x)])

    def jacobians(self, states) -> list[np.ndarray]:
        # r = d - range(x)  =>  dr/dx0 = -(x0 - ax)/range (and likewise x1).
        (x,) = (np.asarray(s, dtype=float) for s in states)
        rng = self._range_at(x)
        J = np.zeros((1, vehicle.STATE_DIM))
        # Euclidean range is not differentiable at the anchor.  The explicit
        # zero subgradient keeps the optimizer finite and makes the guard
        # testable; derivative checks treat this point as guarded, not as a
        # differentiable point that happened to pass numerically.
        if rng <= 1e-9:
            return [J]
        J[0, 0] = -(x[0] - self.anchor_m[0]) / rng
        J[0, 1] = -(x[1] - self.anchor_m[1]) / rng
        return [J]


@dataclass
class MagneticHeadingFactor(Factor):
    """Unary heading factor (D5 arm): r = theta_mag - theta_k wrapped to
    [-pi, pi) (scalar; ARCH-001 section 3.2; interval convention per Step 8
    correction C-001)."""

    measurement_rad: float = 0.0

    def residual(self, states) -> np.ndarray:
        (x,) = (np.asarray(s, dtype=float) for s in states)
        raw = self.measurement_rad - float(x[2])
        return np.array([(raw + np.pi) % (2.0 * np.pi) - np.pi])

    def jacobians(self, states) -> list[np.ndarray]:
        (x,) = (np.asarray(s, dtype=float) for s in states)
        raw = self.measurement_rad - float(x[2])
        # The wrapped residual jumps at odd multiples of pi.  Returning -1 at
        # the seam would silently claim differentiability where none exists.
        if abs(abs((raw + np.pi) % (2.0 * np.pi) - np.pi) - np.pi) <= 1e-10:
            raise ValueError("magnetic heading residual is non-differentiable at the wrap seam")
        J = np.zeros((1, vehicle.STATE_DIM))
        J[0, 2] = -1.0
        return [J]


CHANNEL_FACTOR_TYPES: dict[str, type[_UnaryChannelFactor]] = {
    "imu": ImuFactor,
    "odometer": OdometerFactor,
    "gnss": GnssFactor,
    "rss": RssPositionFactor,
}
