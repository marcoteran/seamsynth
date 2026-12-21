"""Pedestrian step model ``x = [x, y, psi, s, b]`` shared by the native filters (ADR-052).

State: ENU position ``x, y`` (m), walking heading ``psi`` (rad, ENU yaw), step-length
scale bias ``s`` (dimensionless) and vertical gyro rate bias ``b`` (rad/s).

Step propagation with the measured PDR step length ``L``, measured heading increment
``dpsi`` and step interval ``dt`` (s)::

    psi' = psi + dpsi - b dt + w_psi
    x'   = x + (1 + s) (L + w_L) cos psi'
    y'   = y + (1 + s) (L + w_L) sin psi'
    s'   = s + w_s,    b' = b + w_b

with ``w_L ~ N(0, sigma_L^2)``, ``w_psi ~ N(0, sigma_psi^2)``, ``w_s ~ N(0, q_s)`` and
``w_b ~ N(0, q_b dt)``. Measurements are linear: position ``H = [I2 0]``, heading
``H = e_psi`` (wrapped innovation) and, during dwell, the zero-angular-rate update
``z = mean vertical gyro rate = b`` (``H = e_b``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from thesisim.estimation.interface import FloatArray, NisGate, wrap

STATE_NAMES = ("x", "y", "psi", "step_scale_bias", "gyro_yaw_bias")
STATE_UNITS = ("m", "m", "rad", "1", "rad/s")
DIM = 5
PSI, SCALE, BIAS = 2, 3, 4
H_POSITION = np.array([[1.0, 0, 0, 0, 0], [0, 1.0, 0, 0, 0]])
H_HEADING = np.array([[0, 0, 1.0, 0, 0]])
H_BIAS = np.array([[0, 0, 0, 0, 1.0]])


@dataclass(frozen=True, slots=True)
class StepNoise:
    """Per-step noise: length (m), heading (rad), scale random walk, bias rate density."""

    sigma_length_m: float
    sigma_heading_rad: float
    scale_walk: float
    bias_walk: float
    length_factor: float = 1.0


def propagate(x: FloatArray, length: float, dpsi: float, dt: float, factor: float) -> FloatArray:
    """Deterministic step transition (``factor`` scales the step, 0 for a standing mode)."""
    nxt = x.copy()
    psi = wrap(x[PSI] + dpsi - x[BIAS] * dt)
    d = factor * (1.0 + x[SCALE]) * length
    nxt[0] = x[0] + d * math.cos(psi)
    nxt[1] = x[1] + d * math.sin(psi)
    nxt[PSI] = psi
    return nxt


def jacobians(
    x: FloatArray, length: float, dpsi: float, dt: float, noise: StepNoise
) -> tuple[FloatArray, FloatArray]:
    """State Jacobian ``F`` and process covariance ``Q`` of :func:`propagate` at ``x``."""
    psi = wrap(x[PSI] + dpsi - x[BIAS] * dt)
    c, s = math.cos(psi), math.sin(psi)
    k = noise.length_factor
    d = k * (1.0 + x[SCALE]) * length
    f = np.eye(DIM)
    f[0, PSI], f[1, PSI] = -d * s, d * c
    f[0, SCALE], f[1, SCALE] = k * length * c, k * length * s
    f[0, BIAS], f[1, BIAS] = d * s * dt, -d * c * dt
    f[PSI, BIAS] = -dt
    g = np.zeros((DIM, 2))
    g[0, 0], g[1, 0] = k * (1.0 + x[SCALE]) * c, k * (1.0 + x[SCALE]) * s
    g[0, 1], g[1, 1], g[PSI, 1] = -d * s, d * c, 1.0
    q = g @ np.diag([noise.sigma_length_m**2, noise.sigma_heading_rad**2]) @ g.T
    q[SCALE, SCALE] += noise.scale_walk
    q[BIAS, BIAS] += noise.bias_walk * max(dt, 0.0)
    return f, q


@dataclass(slots=True)
class UpdateResult:
    """Outcome of one gated linear update."""

    applied: bool
    nis: float
    dof: int
    log_likelihood: float


def gated_update(
    x: FloatArray,
    p: FloatArray,
    z: FloatArray,
    h: FloatArray,
    r: FloatArray,
    gate: NisGate,
    angular_rows: tuple[int, ...] = (),
) -> tuple[FloatArray, FloatArray, UpdateResult]:
    """Joseph-form EKF update, rejected when the chi-square NIS gate fails."""
    innovation = z - h @ x
    for row in angular_rows:
        innovation[row] = wrap(float(innovation[row]))
    s = h @ p @ h.T + r
    s = 0.5 * (s + s.T)
    try:
        solved = np.linalg.solve(s, innovation)
        sign, logdet = np.linalg.slogdet(s)
    except np.linalg.LinAlgError:
        return x, p, UpdateResult(False, math.inf, len(z), -math.inf)
    nis = float(innovation @ solved)
    dof = int(z.size)
    loglik = -0.5 * (nis + logdet + dof * math.log(math.tau)) if sign > 0 else -math.inf
    if gate.enabled and nis > gate.threshold(dof):
        return x, p, UpdateResult(False, nis, dof, loglik)
    k = p @ h.T @ np.linalg.inv(s)
    x = x + k @ innovation
    x[PSI] = wrap(float(x[PSI]))
    joseph = np.eye(DIM) - k @ h
    p = joseph @ p @ joseph.T + k @ r @ k.T
    return x, 0.5 * (p + p.T), UpdateResult(True, nis, dof, loglik)


def initial_covariance(
    position_cov: FloatArray, heading_var: float, scale_var: float, bias_var: float
) -> FloatArray:
    """Block-diagonal initial covariance from a fix covariance and declared variances."""
    p = np.zeros((DIM, DIM))
    p[:2, :2] = position_cov
    p[PSI, PSI], p[SCALE, SCALE], p[BIAS, BIAS] = heading_var, scale_var, bias_var
    return p


def sigma_points(
    x: FloatArray, p: FloatArray, alpha: float, beta: float, kappa: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Scaled unscented sigma points with mean and covariance weights."""
    n = x.size
    lam = alpha**2 * (n + kappa) - n
    try:
        root = np.linalg.cholesky((n + lam) * p)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(0.5 * (p + p.T))
        root = vecs @ np.diag(np.sqrt(np.clip(vals, 0.0, None) * (n + lam)))
    points = np.vstack([x, x + root.T, x - root.T])
    wm = np.full(2 * n + 1, 1.0 / (2 * (n + lam)))
    wc = wm.copy()
    wm[0] = lam / (n + lam)
    wc[0] = wm[0] + (1 - alpha**2 + beta)
    return points, wm, wc


def unscented_mean(points: FloatArray, wm: FloatArray) -> FloatArray:
    """Weighted mean with a circular mean for the heading component."""
    mean = wm @ points
    mean[PSI] = math.atan2(float(wm @ np.sin(points[:, PSI])), float(wm @ np.cos(points[:, PSI])))
    return mean


def unscented_covariance(points: FloatArray, mean: FloatArray, wc: FloatArray) -> FloatArray:
    """Weighted covariance with wrapped heading deviations."""
    dev = points - mean
    dev[:, PSI] = (dev[:, PSI] + math.pi) % math.tau - math.pi
    cov = dev.T @ (wc[:, None] * dev)
    return 0.5 * (cov + cov.T)
