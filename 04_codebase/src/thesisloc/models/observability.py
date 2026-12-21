"""EQ-007/EQ-008/EQ-009 observability machinery + legacy rank re-derivation.

Implements the Day 7 resolution of the [MATH REVIEW] items blocked since Day 3
(ARCH-001 sections 2.6, 5.1-5.2), following the clean derivation recorded in
``04_codebase/notebooks/exp_repro_03_derivations.md`` (EXP-REPRO-03 task 3).
Nothing here invents math beyond the corpus sources:

* EQ-007 (E1, Teran2018b section 4.1 / MFKF paper eq. matrixform): stacked
  non-stationary observability matrix
  ``O_L,k = [H_k; H_{k+1} Phi_{k+1,k}; ...; H_{k+n-1} Phi_{k+n-1,k} ]``.
* EQ-008 (E1, MFKF paper eq. modcriterion): scalar degree of observability
  ``D_j = E[(x_k^j)^2] / ( E[(y_k^j)^2] * sum_l (alpha_{l,k}^j)^2 )`` with
  ``y_k = O_L,k^+ z*_k`` and ``alpha^j`` = row j of the pseudo-inverse.
* EQ-009 (E1, MFKF paper L495-497/L600-640): per-LF average
  ``lambda_i = (1/n) sum_j D_j`` and correction factors ``gamma_i``
  (no-feedback: gamma_i = lambda_i / sum(lambda), sum = 1; feedback:
  gamma_i = N lambda_i / sum(lambda), sum = N, with beta_i = 1/N).

Declared estimator definitions (E0 implementation decisions, recorded in the
derivation notebook — the corpus leaves both expectations undefined):

* ``E[(x_k^j)^2]`` is the sliding-window sample second moment of the FUSED
  state estimate component j (window length = config, pre-registered).
* ``E[(y_k^j)^2]`` is the sliding-window sample second moment of the
  measurement-only reconstruction ``y_k = O_L,k^+ z*_k`` component j.
* ``O_L,k^+`` is the SVD pseudo-inverse with rank tolerance (ARCH-001 section
  2.6 step 2); per-step rank is recorded (EXP-DROP-02 hook).
* When component j is not reconstructible from the window measurements
  (``sum_l alpha_{l,k}^j ~ 0``) the corpus ratio is 0/0; the declared reading
  is ``D_j = 0`` (an unobservable component carries zero degree).

The legacy 7-state rank battery (RES-009 re-derivation) lives at the bottom;
it reproduces the Day 3 CHK-001 preliminary check under the EXP-REPRO-03
standard and issues the corrected ranking (RES-009 numbers stay quarantined).

Every use of the degree-of-observability criterion inherits the
own-vs-Neusypin-school boundary (METH-009, advisor decision D3): the criterion
itself is adopted, never claimed as owned.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

# Tolerances (declared numerical constants, not tuning knobs).
RANK_RTOL = 1e-10  # SVD rank tolerance relative to the largest singular value
ALPHA_SQ_FLOOR = 1e-12  # below this, component j is unreconstructible -> D_j = 0
MOMENT_FLOOR = 1e-12  # variance floor guarding the EQ-008 denominator
LAMBDA_SUM_FLOOR = 1e-12  # EQ-009 fallback trigger (all LFs unobservable)


@dataclass
class WindowRecord:
    """One analysis step inside the EQ-007 window.

    F_from_prev: state-transition Jacobian Phi_{k_j, k_j-1} (linearized at the
    estimate, METH-010 local-linearization caveat). The first record of a
    window contributes only its H (Phi product starts at identity).
    H: masked measurement matrix for this LF's channel set at this step
    (rows only for channels that actually delivered a measurement).
    z: the matching masked measurement vector.
    """

    F_from_prev: np.ndarray
    H: np.ndarray
    z: np.ndarray


def stack_observability(records: list[WindowRecord]) -> tuple[np.ndarray, np.ndarray]:
    """Build (O_L,k, z*_k) from n window records (EQ-007, oldest first).

    ``O_L,k`` is expressed at the state of the FIRST record's step (the window
    start), exactly the corpus stacking; the causal implementation uses the
    last n executed steps, so the window start is step k-n+1 at analysis time
    k (derivation notebook, section 'Causal window').
    """
    if not records:
        raise ValueError("observability window must contain at least one record")
    state_dim = records[0].F_from_prev.shape[0]
    phi_prod = np.eye(state_dim)
    blocks: list[np.ndarray] = []
    z_rows: list[np.ndarray] = []
    for j, record in enumerate(records):
        if j > 0:
            phi_prod = record.F_from_prev @ phi_prod
        if record.H.size:
            blocks.append(record.H @ phi_prod)
            z_rows.append(record.z)
    if not blocks:
        return np.empty((0, state_dim)), np.empty(0)
    return np.vstack(blocks), np.concatenate(z_rows)


def numeric_rank(matrix: np.ndarray, rtol: float = RANK_RTOL) -> int:
    """Tolerance-based numerical rank via SVD (records rank deficiency)."""
    if matrix.size == 0:
        return 0
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    if singular_values.size == 0:
        return 0
    cutoff = rtol * float(singular_values[0]) if singular_values[0] > 0 else 0.0
    return int(np.sum(singular_values > max(cutoff, 0.0)))


@dataclass
class WindowAnalysis:
    """Output of one EQ-007/EQ-008 window analysis for one local filter."""

    rank: int
    n_rows: int
    y: np.ndarray  # measurement-only state reconstruction O^+ z* (window start)
    alpha_row_sq: np.ndarray  # per-component sum_l (alpha_{l}^j)^2 (EQ-008 denom)


def analyze_window(records: list[WindowRecord], state_dim: int) -> WindowAnalysis:
    """EQ-007 stack + SVD pseudo-inverse + per-component alpha row norms.

    An empty window (no executed steps yet, e.g. the first analysis cadence
    before any push) is the zero-information case, not an error: it returns
    rank 0, which drives every D_j to the declared zero reading and routes the
    step to the fixed-weight fallback in :func:`fusion_correction_factors`
    (Step 8 correction C-012).
    """
    if not records:
        return WindowAnalysis(
            rank=0, n_rows=0, y=np.zeros(state_dim), alpha_row_sq=np.zeros(state_dim)
        )
    O_stack, z_star = stack_observability(records)
    if O_stack.shape[0] == 0:
        return WindowAnalysis(
            rank=0,
            n_rows=0,
            y=np.zeros(state_dim),
            alpha_row_sq=np.zeros(state_dim),
        )
    O_pinv = np.linalg.pinv(O_stack, rcond=RANK_RTOL)
    return WindowAnalysis(
        rank=numeric_rank(O_stack),
        n_rows=int(O_stack.shape[0]),
        y=O_pinv @ z_star,
        alpha_row_sq=np.sum(O_pinv**2, axis=1),
    )


class DegreeOfObservabilityEstimator:
    """Sliding-window EQ-008 estimator for one local filter.

    Maintains the window records (F, masked H, masked z) plus the second-
    moment histories of the fused estimate and of the reconstruction y, and
    emits per-component degrees D_j, the LF average lambda (EQ-009), and the
    per-step rank of O_L,k. Window lengths are pre-registered config values.
    """

    def __init__(self, state_dim: int, order_window: int, moment_window: int):
        if order_window < 1 or moment_window < 1:
            raise ValueError("window lengths must be >= 1")
        self.state_dim = state_dim
        self.order_window = order_window  # n sub-steps of the EQ-007 stack
        self._records: deque[WindowRecord] = deque(maxlen=order_window)
        self._y_sq: deque[np.ndarray] = deque(maxlen=moment_window)
        self._x_sq: deque[np.ndarray] = deque(maxlen=moment_window)
        self.last_rank: int = 0
        self.last_D: np.ndarray = np.zeros(state_dim)
        # Read-only record of the last analyze() call's intermediate
        # quantities (diagnostic logging surface; never re-enters the math).
        self.last_intermediates: dict = {}

    def push(self, F_from_prev: np.ndarray, H_masked: np.ndarray, z_masked: np.ndarray) -> None:
        """Record one executed step (masked to what actually arrived)."""
        self._records.append(
            WindowRecord(
                F_from_prev=np.asarray(F_from_prev, dtype=float),
                H=np.asarray(H_masked, dtype=float).reshape(-1, self.state_dim),
                z=np.asarray(z_masked, dtype=float).reshape(-1),
            )
        )

    def analyze(self, fused_estimate: np.ndarray) -> tuple[np.ndarray, float, int]:
        """Run EQ-008 at the current step; returns (D vector, lambda, rank).

        ``fused_estimate`` feeds the declared E[(x^j)^2] estimator (fused
        global estimate second moment). Both moment histories update here so
        the analysis cadence and the moment window stay aligned.
        """
        analysis = analyze_window(list(self._records), self.state_dim)
        self.last_rank = analysis.rank
        self._x_sq.append(np.asarray(fused_estimate, dtype=float) ** 2)
        if analysis.n_rows > 0:
            self._y_sq.append(analysis.y**2)
        x_moment = np.mean(np.asarray(self._x_sq), axis=0)
        if self._y_sq:
            y_moment = np.mean(np.asarray(self._y_sq), axis=0)
        else:
            y_moment = np.zeros(self.state_dim)
        D = np.zeros(self.state_dim)
        for j in range(self.state_dim):
            denom = y_moment[j] * analysis.alpha_row_sq[j]
            if analysis.alpha_row_sq[j] < ALPHA_SQ_FLOOR or denom < MOMENT_FLOOR:
                D[j] = 0.0  # unreconstructible component: declared D_j = 0 reading
            else:
                D[j] = float(x_moment[j] / denom)
        self.last_D = D
        lam = float(np.mean(D))  # EQ-009: lambda_i = (1/n) sum_j D_j
        self.last_intermediates = {
            "x_second_moment": np.asarray(x_moment, dtype=float),
            "y_second_moment": np.asarray(y_moment, dtype=float),
            "alpha_row_sq": np.asarray(analysis.alpha_row_sq, dtype=float),
            "y_reconstruction": np.asarray(analysis.y, dtype=float),
            "stack_rows": int(analysis.n_rows),
        }
        return D, lam, analysis.rank


def fusion_correction_factors(
    lambda_values: list[float], feedback: bool
) -> tuple[list[float], bool]:
    """Correction factors gamma_i from LF-average observability (EQ-009, E1).

    No-feedback: gamma_i = lambda_i / sum(lambda) with sum(gamma) = 1.
    Feedback: gamma_i = N * lambda_i / sum(lambda) with sum(gamma) = N and
    beta_i = 1/N (information-conservation condition, MFKF paper L618-631).

    Fallback (declared, ARCH-001 section 2.6 failure condition): when
    sum(lambda) ~ 0 (all LFs unobservable over the window) the factors revert
    to fixed FKF weights (uniform 1/N, or 1 with feedback) and the fallback
    flag is returned True — held fusion, never a crash.
    """
    lambdas = [float(v) for v in lambda_values]
    if not lambdas:
        raise ValueError("at least one local-filter lambda is required")
    if any(v < 0 for v in lambdas):
        raise ValueError("lambda values must be non-negative")
    n_filters = len(lambdas)
    total = sum(lambdas)
    if total < LAMBDA_SUM_FLOOR:
        fixed = 1.0 if feedback else 1.0 / n_filters
        return [fixed] * n_filters, True
    scale = float(n_filters) if feedback else 1.0
    return [scale * v / total for v in lambdas], False


# --------------------------------------------------------------------------
# Legacy-model rank battery (EXP-REPRO-03 task 3; RES-009 re-derivation).
# --------------------------------------------------------------------------

LEGACY7_STATE_NAMES: tuple[str, ...] = ("x", "y", "theta", "theta_dot", "v", "phi", "s")
LEGACY7_STATE_DIM = 7

# EQ-006 channel map for the committed 7-state model (BLE emits x, y, theta).
LEGACY7_CHANNEL_STATE_INDICES: dict[str, tuple[int, ...]] = {
    "gps": (0, 1),
    "ble": (0, 1, 2),
    "imu": (3, 4),  # theta_dot_IMU, v_IMU
    "odometer": (4, 5),  # v_odo, phi_odo
}

# RES-009 sensor configurations (Teran2018b Table 2 rows), corpus order.
RES009_CONFIGURATIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("gps_only", ("gps",)),
    ("odometer_only", ("odometer",)),
    ("imu_only", ("imu",)),
    ("imu_odometer", ("imu", "odometer")),
    ("gps_odometer", ("gps", "odometer")),
    ("gps_imu", ("gps", "imu")),
    ("all_sensors", ("gps", "ble", "imu", "odometer")),
)

# Historical RES-009 ranks (E1, QUARANTINED — reference for the discrepancy
# report only; never citable as an observability result).
RES009_HISTORICAL_RANKS: dict[str, int] = {
    "gps_only": 5,
    "odometer_only": 3,
    "imu_only": 7,
    "imu_odometer": 5,
    "gps_odometer": 5,
    "gps_imu": 7,
    "all_sensors": 7,
}


def legacy7_jacobian(state: np.ndarray, t_s: float) -> np.ndarray:
    """Jacobian of the committed EQ-005 7-state deterministic transition.

    Uses the Day 3 declared reading of the corpus phi-row defect (phi_dot == 0
    in the deterministic part; ARCH-001 section 1.2 [MATH REVIEW]) — the
    deterministic Jacobian is IDENTICAL under the alternative reading (phi_dot
    as a noise input), because either way phi_dot contributes no state
    dependence, so the rank battery is reading-invariant (notebook section
    'Reading invariance').
    """
    x, y, theta, theta_dot, v, phi, s = state
    psi = theta + phi + s
    sn, cs = math.sin(psi), math.cos(psi)
    F = np.eye(LEGACY7_STATE_DIM)
    dpos_dpsi_x = -t_s * v * sn - 0.5 * t_s**2 * v * theta_dot * cs
    dpos_dpsi_y = t_s * v * cs - 0.5 * t_s**2 * v * theta_dot * sn
    for col in (2, 5, 6):  # theta, phi, s all enter through psi only
        F[0, col] = dpos_dpsi_x
        F[1, col] = dpos_dpsi_y
    F[0, 3] = -0.5 * t_s**2 * v * sn
    F[0, 4] = t_s * cs - 0.5 * t_s**2 * theta_dot * sn
    F[1, 3] = 0.5 * t_s**2 * v * cs
    F[1, 4] = t_s * sn + 0.5 * t_s**2 * theta_dot * cs
    F[2, 3] = t_s
    return F


def channel_h_rows(
    channel_map: dict[str, tuple[int, ...]], channels: tuple[str, ...], state_dim: int
) -> np.ndarray:
    """Stacked selection-matrix rows for the given channels."""
    rows: list[np.ndarray] = []
    for channel in channels:
        for idx in channel_map[channel]:
            row = np.zeros(state_dim)
            row[idx] = 1.0
            rows.append(row)
    return np.vstack(rows) if rows else np.empty((0, state_dim))


def observability_matrix_lti(H: np.ndarray, F: np.ndarray, order: int) -> np.ndarray:
    """EQ-007 stack with a frozen Jacobian: M = [H; HF; ...; HF^(n-1)]
    (Teran2018b section 6 evaluation recipe, METH-010 local-linearization)."""
    blocks = []
    power = np.eye(F.shape[0])
    for _ in range(order):
        blocks.append(H @ power)
        power = F @ power
    return np.vstack(blocks)


def rank_battery(
    jacobian_at,
    channel_map: dict[str, tuple[int, ...]],
    configurations: tuple[tuple[str, tuple[str, ...]], ...],
    state_dim: int,
    seed: int,
    n_states: int = 8,
    t_s: float = 0.1,
) -> dict[str, dict[str, int | list[int]]]:
    """Numeric rank battery over seeded random nonzero evaluation states.

    ``jacobian_at(state, t_s)`` supplies the model Jacobian. Ranks are
    computed at ``n_states`` generic nonzero states (nonzero v and theta_dot,
    avoiding measure-zero degeneracies); per-configuration output records the
    per-state ranks and their maximum (the generic rank).
    """
    rng = np.random.default_rng(seed)
    states = []
    for _ in range(n_states):
        state = rng.uniform(-1.0, 1.0, size=state_dim)
        state[4] = rng.uniform(0.5, 2.0)  # v != 0
        state[3] = rng.uniform(0.1, 0.5)  # theta_dot != 0
        states.append(state)
    results: dict[str, dict[str, int | list[int]]] = {}
    for name, channels in configurations:
        H = channel_h_rows(channel_map, channels, state_dim)
        ranks = [
            numeric_rank(observability_matrix_lti(H, jacobian_at(s, t_s), state_dim))
            for s in states
        ]
        results[name] = {"ranks_per_state": ranks, "generic_rank": max(ranks)}
    return results
