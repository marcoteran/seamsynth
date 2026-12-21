"""Six-state vehicle motion/measurement model (ARCH-001 sections 1.1-1.5).

Modern Day 3 contract: x = [x, y, theta, theta_dot, v, phi]^T with units
[m, m, rad, rad/s, m/s, rad]; process-noise input w = [theta_ddot, v_dot,
phi_ddot]^T (Day 3 P1 resolution). The corpus phi-row defect (phi_dot vs
phi_ddot, ARCH-001 section 1.2 [MATH REVIEW]) is handled with the declared
Day 3 reading: phi_dot == 0 in the deterministic part, phi driven only through
the noise input (second-order kick 0.5*t_s^2*phi_ddot). This reading is an E0
implementation choice pending the EXP-REPRO-03 derivation notebook.

Q uses the Day 3 structured form Q = G Q_w G^T + Q_floor (section 1.3);
the legacy 7-diagonal form is not implemented here (it belongs to the
EXP-REPRO-03 reproduction arm and remains [MATH REVIEW]).

Measurement model (section 1.4, modern channel set — no RSS-derived heading
per the Day 3 P1 resolution): every channel selects state components, so H is
a fixed selection matrix and the b_k mask reduces to row selection
(H_k <- S_k H, R_k <- S_k R S_k^T, section 1.5).
"""

from __future__ import annotations

import contextlib
import contextvars
import math
from collections.abc import Iterator, Mapping

import numpy as np

STATE_NAMES: tuple[str, ...] = ("x", "y", "theta", "theta_dot", "v", "phi")
STATE_DIM = 6
NOISE_DIM = 3  # w = [theta_ddot, v_dot, phi_ddot]

# Channel -> measured state indices (modern EQ-006 subset, 2D RSS contract).
# "magnetometer" (theta_mag -> theta) is the D5-gated modern extension
# (ARCH-001 section 1.4); it enters a run only when the scenario config
# enables the magnetometer synthesizer. UWB (D6) is nonlinear in the state
# and is handled by the factor-graph backend only, never by this linear map.
CHANNEL_STATE_INDICES: dict[str, tuple[int, ...]] = {
    "gnss": (0, 1),  # x_GPS, y_GPS
    "rss": (0, 1),  # x_RSS, y_RSS (2D pseudo-position only)
    "imu": (3, 4),  # theta_dot_IMU, v_IMU
    "odometer": (4, 5),  # v_odo, phi_odo
    "magnetometer": (2,),  # theta_mag (D5 gate; heading residuals are wrapped)
}
CHANNELS: tuple[str, ...] = tuple(CHANNEL_STATE_INDICES)

# Channels whose residual rows are angles and must be wrapped to [-pi, pi)
# (local row offsets within the channel's measurement block).
ANGULAR_CHANNELS: dict[str, tuple[int, ...]] = {"magnetometer": (0,)}


def wrap_angle(angle_rad: float) -> float:
    """Wrap an angle to [-pi, pi).

    The implemented convention is the half-open interval [-pi, pi): +pi maps
    to -pi (Step 8 correction C-001 — the previous docstring stated
    (-pi, pi], which the modulo arithmetic never produced; the two readings
    differ only on the measure-zero seam, so no numeric behavior changed).
    """
    return float((angle_rad + math.pi) % (2.0 * math.pi) - math.pi)


def wrap_angular_rows(residual: np.ndarray, active_channels: list[str]) -> np.ndarray:
    """Wrap the angular rows of a stacked residual/innovation vector.

    ``active_channels`` must be the channel order produced by
    :func:`stack_active_channels` for the same stack. Non-angular rows pass
    through unchanged.
    """
    wrapped = np.array(residual, dtype=float)
    offset = 0
    for channel in active_channels:
        block = len(CHANNEL_STATE_INDICES[channel])
        for row in ANGULAR_CHANNELS.get(channel, ()):
            wrapped[offset + row] = wrap_angle(wrapped[offset + row])
        offset += block
    return wrapped


def f_deterministic(state: np.ndarray, t_s: float) -> np.ndarray:
    """Noise-free EQ-005 transition (second-order terms with w at mean zero)."""
    x, y, theta, theta_dot, v, phi = state
    psi = theta + phi
    nxt = np.empty(STATE_DIM)
    nxt[0] = x + t_s * v * math.cos(psi) - 0.5 * t_s**2 * v * theta_dot * math.sin(psi)
    nxt[1] = y + t_s * v * math.sin(psi) + 0.5 * t_s**2 * v * theta_dot * math.cos(psi)
    nxt[2] = theta + t_s * theta_dot
    nxt[3] = theta_dot
    nxt[4] = v
    nxt[5] = phi  # phi_dot == 0 reading (corpus-defect note, [MATH REVIEW])
    return nxt


def jacobian_F(state: np.ndarray, t_s: float) -> np.ndarray:
    """First-order Jacobian F = df/dx of the deterministic transition."""
    _, _, theta, theta_dot, v, phi = state
    psi = theta + phi
    s, c = math.sin(psi), math.cos(psi)
    F = np.eye(STATE_DIM)
    dpos_dpsi_x = -t_s * v * s - 0.5 * t_s**2 * v * theta_dot * c
    dpos_dpsi_y = t_s * v * c - 0.5 * t_s**2 * v * theta_dot * s
    F[0, 2] = dpos_dpsi_x
    F[0, 5] = dpos_dpsi_x
    F[0, 3] = -0.5 * t_s**2 * v * s
    F[0, 4] = t_s * c - 0.5 * t_s**2 * theta_dot * s
    F[1, 2] = dpos_dpsi_y
    F[1, 5] = dpos_dpsi_y
    F[1, 3] = 0.5 * t_s**2 * v * c
    F[1, 4] = t_s * s + 0.5 * t_s**2 * theta_dot * c
    F[2, 3] = t_s
    return F


def noise_input_G(state: np.ndarray, t_s: float) -> np.ndarray:
    """Noise-input matrix G(x): maps w = [theta_ddot, v_dot, phi_ddot] to states."""
    _, _, theta, _, _, phi = state
    psi = theta + phi
    G = np.zeros((STATE_DIM, NOISE_DIM))
    G[0, 1] = 0.5 * t_s**2 * math.cos(psi)
    G[1, 1] = 0.5 * t_s**2 * math.sin(psi)
    G[2, 0] = 0.5 * t_s**2
    G[3, 0] = t_s
    G[4, 1] = t_s
    G[5, 2] = 0.5 * t_s**2  # phi via phi_ddot kick (declared E0 reading)
    return G


def process_noise_Q(
    state: np.ndarray, t_s: float, q_w_diag: np.ndarray, q_floor: float = 1e-9
) -> np.ndarray:
    """Structured process noise Q = G Q_w G^T + eps*I (ARCH-001 section 1.3)."""
    q_w = np.asarray(q_w_diag, dtype=float)
    if q_w.shape != (NOISE_DIM,):
        raise ValueError(f"q_w_diag must have shape ({NOISE_DIM},), got {q_w.shape}")
    G = noise_input_G(state, t_s)
    return G @ np.diag(q_w) @ G.T + q_floor * np.eye(STATE_DIM)


def channel_h_matrix(channel: str, state_dim: int = STATE_DIM) -> np.ndarray:
    """Selection matrix H_c for one channel (rows select state components)."""
    idx = CHANNEL_STATE_INDICES[channel]
    H = np.zeros((len(idx), state_dim))
    for row, col in enumerate(idx):
        H[row, col] = 1.0
    return H


# Opt-in measurement-unit representation (Part 2 successor, HYP-013, STEP 10F).
# None (the default) leaves every channel in its native units, so all historical
# behaviour is byte-identical. Inside ``measurement_units(scales)`` each active
# channel c with per-row scales s is represented as z -> s z, H -> diag(s) H,
# R -> diag(s) R diag(s): a physically equivalent re-representation that leaves
# the likelihood information H^T R^-1 H and every NIS unchanged.
_MEASUREMENT_UNITS: contextvars.ContextVar[dict[str, tuple[float, ...]] | None] = (
    contextvars.ContextVar("measurement_units", default=None)
)


@contextlib.contextmanager
def measurement_units(scales: Mapping[str, tuple[float, ...]]) -> Iterator[None]:
    """Represent the listed channels in scaled units for the duration of the block."""
    validated: dict[str, tuple[float, ...]] = {}
    for channel, values in scales.items():
        if channel not in CHANNEL_STATE_INDICES:
            raise ValueError(f"unknown channel {channel!r}")
        if channel in ANGULAR_CHANNELS:
            raise ValueError(f"angular channel {channel!r} cannot be rescaled (residual wrapping)")
        row_scales = tuple(float(v) for v in values)
        if len(row_scales) != len(CHANNEL_STATE_INDICES[channel]) or not all(
            math.isfinite(v) and v > 0.0 for v in row_scales
        ):
            raise ValueError(f"channel {channel!r} needs one positive finite scale per row")
        validated[str(channel)] = row_scales
    token = _MEASUREMENT_UNITS.set(validated)
    try:
        yield
    finally:
        _MEASUREMENT_UNITS.reset(token)


def stack_active_channels(
    measurement: dict[str, tuple[float, ...]],
    mask: dict[str, bool],
    r_variances: dict[str, tuple[float, ...]],
    state_dim: int = STATE_DIM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build masked (z_k, H_k, R_k) from available channels (section 1.5).

    A channel enters only if mask[channel] is True AND a measurement value is
    present — dropout is row deletion, never imputation (RQ2-002). Returns
    (z, H, R, active_channel_names); empty arrays when nothing is available.
    """
    z_rows: list[float] = []
    h_rows: list[np.ndarray] = []
    r_diag: list[float] = []
    active: list[str] = []
    for channel in CHANNEL_STATE_INDICES:
        if not mask.get(channel, False) or channel not in measurement:
            continue
        values = measurement[channel]
        idx = CHANNEL_STATE_INDICES[channel]
        variances = r_variances[channel]
        if len(values) != len(idx) or len(variances) != len(idx):
            raise ValueError(
                f"channel '{channel}' expects {len(idx)} components, "
                f"got {len(values)} values / {len(variances)} variances"
            )
        units = _MEASUREMENT_UNITS.get()
        scales = units.get(channel) if units is not None else None
        if scales is None:
            z_rows.extend(float(v) for v in values)
            h_rows.append(channel_h_matrix(channel, state_dim))
            r_diag.extend(float(v) for v in variances)
        else:
            z_rows.extend(s * float(v) for s, v in zip(scales, values, strict=True))
            h_rows.append(np.diag(scales) @ channel_h_matrix(channel, state_dim))
            r_diag.extend(s * s * float(v) for s, v in zip(scales, variances, strict=True))
        active.append(channel)
    if not z_rows:
        return (
            np.empty(0),
            np.empty((0, state_dim)),
            np.empty((0, 0)),
            [],
        )
    return np.array(z_rows), np.vstack(h_rows), np.diag(r_diag), active


# --- Curvilinear (maneuver) variant for IMM M2 (ARCH-001 sections 1.1, 2.4) ---

CURVILINEAR_STATE_DIM = 7  # [x, y, theta, theta_dot, v, phi, phi_dot]


def f_deterministic_curvilinear(state: np.ndarray, t_s: float) -> np.ndarray:
    """Noise-free curvilinear transition: phi integrates the phi_dot state."""
    x, y, theta, theta_dot, v, phi, phi_dot = state
    psi = theta + phi
    nxt = np.empty(CURVILINEAR_STATE_DIM)
    nxt[0] = x + t_s * v * math.cos(psi) - 0.5 * t_s**2 * v * theta_dot * math.sin(psi)
    nxt[1] = y + t_s * v * math.sin(psi) + 0.5 * t_s**2 * v * theta_dot * math.cos(psi)
    nxt[2] = theta + t_s * theta_dot
    nxt[3] = theta_dot
    nxt[4] = v
    nxt[5] = phi + t_s * phi_dot
    nxt[6] = phi_dot
    return nxt


def jacobian_F_curvilinear(state: np.ndarray, t_s: float) -> np.ndarray:
    """Jacobian of the curvilinear transition (7x7)."""
    F = np.eye(CURVILINEAR_STATE_DIM)
    F[:STATE_DIM, :STATE_DIM] = jacobian_F(state[:STATE_DIM], t_s)
    F[5, 6] = t_s
    return F


def process_noise_Q_curvilinear(
    state: np.ndarray, t_s: float, q_w_diag: np.ndarray, q_floor: float = 1e-9
) -> np.ndarray:
    """Structured Q for the curvilinear model (phi_ddot drives phi_dot and phi)."""
    q_w = np.asarray(q_w_diag, dtype=float)
    if q_w.shape != (NOISE_DIM,):
        raise ValueError(f"q_w_diag must have shape ({NOISE_DIM},), got {q_w.shape}")
    _, _, theta, _, _, phi, _ = state
    psi = theta + phi
    G = np.zeros((CURVILINEAR_STATE_DIM, NOISE_DIM))
    G[0, 1] = 0.5 * t_s**2 * math.cos(psi)
    G[1, 1] = 0.5 * t_s**2 * math.sin(psi)
    G[2, 0] = 0.5 * t_s**2
    G[3, 0] = t_s
    G[4, 1] = t_s
    G[5, 2] = 0.5 * t_s**2
    G[6, 2] = t_s
    return G @ np.diag(q_w) @ G.T + q_floor * np.eye(CURVILINEAR_STATE_DIM)
