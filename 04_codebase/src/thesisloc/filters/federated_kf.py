"""Federated KF (parent architecture) and MFKF (candidate mechanism).

Sources: ARCH-001 sections 2.5-2.7; E1 basis METH-007/008/009, EQ-008/009/010.
The degree-of-observability criterion is Neusypin-school lineage (METH-009);
every use inherits the own-vs-adopted boundary (advisor decision D3). The
CON-001 claim is heterogeneous-multimodal-dropout adaptation with online
transition reconfiguration — never criterion ownership.

Day 7 implementation state (the Day 6 [MATH REVIEW] blocks are resolved by the
EXP-REPRO-03 derivation notebook, ``notebooks/exp_repro_03_derivations.md``):

* ``FederatedKalmanFilter`` — safe fusion (Day 3 contract): local MEASUREMENT-
  information increments fused over one shared prediction prior,

      Y_g = Y_prior + sum_i gamma_i dY_i,   y_g = y_prior + sum_i gamma_i dy_i,

  with DISJOINT channel-to-local-filter assignment, so shared prior/process/
  proprioceptive information is never double-counted. Unit weights make this
  algebraically the centralized information-filter update (test-checked).

  Step 9 adds three predeclared safe-fusion comparators without changing that
  default: normalized unequal fixed weights, normalized equal weights, and
  causal inverse predicted-innovation-trace weights. All four rules operate
  on the same disjoint measurement-information increments. The global prior
  innovation and its masked dimension are recorded before local updates so
  NIS remains comparable to the centralized Gaussian baselines.

* Feedback variant (EQ eq:covarmarices) — IMPLEMENTED with the derivation-
  notebook reading of the source display defect: the source writes
  ``P_i^-1 = beta_i P_N^-1`` where the internally consistent quantity (per
  eq. updtbytimecov, which uses P_g) is the GLOBAL posterior, so the reset is

      x_i <- x_g,   P_i <- N * P_g,   Q_i <- N * Q_g,   beta_i = 1/N.

  Feedback is suspended while any divergence flag is active (ARCH-001
  section 2.7 declared mitigation) so a diverged global cannot silently
  contaminate the locals.

* ``ModifiedFederatedKalmanFilter`` (MFKF) — IMPLEMENTED: per-LF windowed
  EQ-008 degree-of-observability analysis (SVD pseudo-inverse of the EQ-007
  stack over the last n executed steps, masked to what actually arrived),
  EQ-009 correction factors gamma_i applied to the local measurement-
  information increments. No-feedback: sum(gamma) = 1; feedback:
  gamma_i = N lambda_i / sum(lambda) with beta_i = 1/N (the information-
  conservation spine of HYP-004). Fallback on sum(lambda) -> 0: hold
  fixed-weight FKF fusion with a recorded flag.

* EQ-010 naive full-posterior summation — implemented ONLY as the labeled
  legacy/reference arm (``fusion_rule="eq010_naive"``): P_g^-1 = sum_i P_i^-1
  over full local posteriors. This double-counts the shared prior/process/
  proprioceptive information (derivation notebook, section 'EQ-010 double
  counting'); it exists for the EXP-REPRO-03 reproduction battery and for
  sensitivity arms, never as a headline protocol.
"""

from __future__ import annotations

import time
from collections.abc import Mapping

import numpy as np

from ..models import vehicle
from ..models.observability import (
    DegreeOfObservabilityEstimator,
    WindowRecord,
    analyze_window,
    fusion_correction_factors,
)
from ._common import is_diverged, make_step, parse_gaussian_config, symmetrize
from .base import EstimatorStep, StateEstimator
from .consistency_admission import ConsistencyAdmissionController
from .ekf import ExtendedKalmanFilter

__all__ = [
    "LOCAL_FILTER_PARTITION",
    "FederatedKalmanFilter",
    "ConsistencyAnchoredFederatedKalmanFilter",
    "ModifiedFederatedKalmanFilter",
    "WEIGHTING_RULES",
    "degree_of_observability",
    "fusion_correction_factors",
]

LOCAL_FILTER_PARTITION: tuple[str, ...] = (
    "proprioceptive+gnss",  # LF1
    "proprioceptive+rss",  # LF2
    "proprioceptive-only",  # LF3
    "proprioceptive+magnetometer",  # LF4 (D5 gate: config enable_magnetometer)
    # LF5 (+UWB, D6) remains FGO-only: UWB ranges are nonlinear in the state
    # and are not wired into the linear-selection filter bank (documented).
)

_PROPRIOCEPTIVE: tuple[str, ...] = ("imu", "odometer")

FUSION_RULES: tuple[str, ...] = ("safe", "eq010_naive")
WEIGHTING_RULES: tuple[str, ...] = (
    "unit_information",
    "fixed",
    "equal",
    "covariance_adaptive",
)

_WEIGHT_SUM_ATOL = 1e-12
_INNOVATION_TRACE_FLOOR = 1e-12


def _validated_fixed_weights(
    raw: object, local_names: tuple[str, ...]
) -> dict[str, float]:
    """Validate predeclared normalized likelihood-increment weights.

    Fixed Step 9 weights are keyed by the stable local-filter identifiers so
    that enabling another local filter cannot silently change which constant
    applies to which information increment. They are normalized likelihood
    powers and therefore must be finite, non-negative, and sum to one.
    """
    if not isinstance(raw, Mapping):
        raise ValueError(
            "fixed weighting_rule requires fusion_weights to be a mapping "
            f"with exactly these keys: {local_names}"
        )
    if set(raw) != set(local_names):
        raise ValueError(
            "fusion_weights keys must exactly match the active local filters "
            f"{local_names}; got {tuple(raw)}"
        )
    weights: dict[str, float] = {}
    for name in local_names:
        value = raw[name]
        if isinstance(value, bool):
            raise ValueError(f"fusion_weights[{name!r}] must be a real number, not bool")
        try:
            weight = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"fusion_weights[{name!r}] must be a finite non-negative number"
            ) from error
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError(
                f"fusion_weights[{name!r}] must be a finite non-negative number"
            )
        weights[name] = weight
    if not np.isclose(sum(weights.values()), 1.0, rtol=0.0, atol=_WEIGHT_SUM_ATOL):
        raise ValueError("fusion_weights must sum to 1 for the fixed weighting_rule")
    return weights


def _partition(enable_magnetometer: bool) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """(fusion assignment, local diagnostic channel sets) per the E1 pattern.

    Fusion assignment is DISJOINT (safe protocol); local diagnostic filters
    follow the E1 partition pattern (proprio core + one external per LF).
    """
    assignment: dict[str, tuple[str, ...]] = {
        "LF1": ("gnss",),
        "LF2": ("rss",),
        "LF3": _PROPRIOCEPTIVE,
    }
    local_channels: dict[str, tuple[str, ...]] = {
        "LF1": _PROPRIOCEPTIVE + ("gnss",),
        "LF2": _PROPRIOCEPTIVE + ("rss",),
        "LF3": _PROPRIOCEPTIVE,
    }
    if enable_magnetometer:
        assignment["LF4"] = ("magnetometer",)
        local_channels["LF4"] = _PROPRIOCEPTIVE + ("magnetometer",)
    return assignment, local_channels


def degree_of_observability(
    window_records: list[WindowRecord],
    x_second_moment: np.ndarray,
    state_dim: int = vehicle.STATE_DIM,
) -> tuple[np.ndarray, int]:
    """Scalar per-component degree of observability D_j (EQ-008, E1).

    One-shot functional form (the filter path uses the stateful
    ``DegreeOfObservabilityEstimator``): builds the EQ-007 stack from the
    window records, reconstructs y = O^+ z*, and evaluates the EQ-008 ratio
    with the given x second-moment vector and the single-window y second
    moment. Returns (D vector, rank of O_L,k). Declared estimator definitions
    per the derivation notebook (unreconstructible component -> D_j = 0).
    """
    analysis = analyze_window(window_records, state_dim)
    x_moment = np.asarray(x_second_moment, dtype=float)
    y_moment = analysis.y**2
    D = np.zeros(state_dim)
    for j in range(state_dim):
        denom = y_moment[j] * analysis.alpha_row_sq[j]
        if analysis.alpha_row_sq[j] < 1e-12 or denom < 1e-12:
            D[j] = 0.0
        else:
            D[j] = float(x_moment[j] / denom)
    return D, analysis.rank


class FederatedKalmanFilter(StateEstimator):
    """FKF over the shared (f, h, Q, R, b_k) interface (ARCH-001 section 2.5).

    Config keys (all declared assumptions): ``fusion_rule`` ("safe" default,
    "eq010_naive" legacy reference arm), ``weighting_rule`` (unit-information
    default, fixed, equal, or covariance-adaptive), ``fusion_weights`` (exact
    LF-keyed mapping required by the fixed rule), ``enable_magnetometer`` (D5
    gate, default False), and opt-in ``profile_fusion_runtime``. ``feedback``
    applies the corpus global-to-local reset with beta_i = 1/N under the
    derivation-notebook P_g reading.
    """

    def __init__(self, config: dict | None = None, feedback: bool = False):
        super().__init__(config)
        self.feedback = bool(feedback)
        parsed = parse_gaussian_config(self.config)
        self.x = parsed["x0"].copy()
        self.P = parsed["P0"].copy()
        self.q_w = parsed["q_w"]
        self.q_floor = parsed["q_floor"]
        self.r_variances = parsed["r_variances"]
        self.trace_bound = parsed["trace_bound"]
        self.fusion_rule = str(self.config.get("fusion_rule", "safe"))
        if self.fusion_rule not in FUSION_RULES:
            raise ValueError(
                f"unknown fusion_rule {self.fusion_rule!r}; valid: {FUSION_RULES} "
                "(eq010_naive is the labeled legacy/reference arm only)"
            )
        self.enable_magnetometer = bool(self.config.get("enable_magnetometer", False))
        self._assignment, self._local_channels = _partition(self.enable_magnetometer)
        self.n_locals = len(self._assignment)
        self.weighting_rule = str(
            self.config.get("weighting_rule", "unit_information")
        )
        if self.weighting_rule not in WEIGHTING_RULES:
            raise ValueError(
                f"unknown weighting_rule {self.weighting_rule!r}; "
                f"valid: {WEIGHTING_RULES}"
            )
        self._fixed_weights = (
            _validated_fixed_weights(
                self.config.get("fusion_weights"), tuple(self._assignment)
            )
            if self.weighting_rule == "fixed"
            else None
        )
        profile_runtime = self.config.get("profile_fusion_runtime", False)
        if not isinstance(profile_runtime, bool):
            raise ValueError("profile_fusion_runtime must be Boolean")
        self.profile_fusion_runtime = profile_runtime
        capture = self.config.get("diagnostics_capture", False)
        if not isinstance(capture, bool):
            raise ValueError("diagnostics_capture must be Boolean")
        # Opt-in diagnostic logging (Step 9B): when True, per-step diagnostics
        # additionally carry copies of per-local-filter posteriors,
        # innovations, and score-to-weight intermediates. Every recorded value
        # is a copy of an already-computed quantity; the estimator math is
        # identical in both settings. The key propagates to the local EKFs
        # through the shared config dict below.
        self.diagnostics_capture = capture
        self.time_s = 0.0
        self._diag: dict = {
            "active_channels": [],
            "local": {},
            "fusion_rule": self.fusion_rule,
            "weighting_rule": self.weighting_rule,
            "nis": None,
            "nis_dof": None,
            "nis_active_channels": [],
        }
        # Window Jacobians for the MFKF EQ-007 stack; empty until the first
        # predict so an update arriving first falls back to identity Phi
        # (Step 8 correction C-002: was set only inside predict(), so an
        # update-before-predict call crashed with AttributeError).
        self._pre_predict_jacobians: dict[str, np.ndarray] = {}
        local_cfg = dict(self.config)
        if self.feedback:
            # Q_i^-1 = beta_i Q_g^-1 with beta_i = 1/N  =>  Q_i = N Q_g.
            local_cfg["q_w"] = tuple(float(v) * self.n_locals for v in self.q_w)
            local_cfg["q_floor"] = self.q_floor * self.n_locals
        self.local_filters: dict[str, ExtendedKalmanFilter] = {
            name: ExtendedKalmanFilter(dict(local_cfg), channels=channels)
            for name, channels in self._local_channels.items()
        }

    # ------------------------------------------------------------------ steps
    def predict(self, dt_s: float) -> None:
        F = vehicle.jacobian_F(self.x, dt_s)
        Q = vehicle.process_noise_Q(self.x, dt_s, self.q_w, self.q_floor)
        self.x = vehicle.f_deterministic(self.x, dt_s)
        self.P = symmetrize(F @ self.P @ F.T + Q)
        self.time_s += dt_s
        self._pre_predict_jacobians = {
            name: lf.linearization(dt_s) for name, lf in self.local_filters.items()
        }
        for lf in self.local_filters.values():
            lf.predict(dt_s)

    def _local_updates(self, measurement, mask) -> dict[str, dict]:
        """Independent local updates (fault-tolerance telemetry)."""
        local_diag: dict[str, dict] = {}
        for name, lf in self.local_filters.items():
            lf.update(measurement, mask)
            step = lf.current_step()
            local_diag[name] = {
                "diverged": step.diverged,
                "cov_trace": float(np.trace(np.asarray(step.covariance))),
            }
            if self.diagnostics_capture:
                diagnostics = step.diagnostics
                local_diag[name].update(
                    {
                        "x": np.asarray(step.estimate, dtype=float),
                        "P": np.asarray(step.covariance, dtype=float),
                        "nis": diagnostics.get("nis"),
                        "nis_dof": diagnostics.get("nis_dof"),
                        "active_channels": list(
                            diagnostics.get("active_channels", [])
                        ),
                        "innovation": diagnostics.get("innovation"),
                        "innovation_covariance": diagnostics.get(
                            "innovation_covariance"
                        ),
                    }
                )
        return local_diag

    def _gamma_weights(self, measurement, mask) -> tuple[dict[str, float], dict]:
        """Return the predeclared baseline's likelihood-increment weights."""
        names = tuple(self._assignment)
        if self.weighting_rule == "unit_information":
            return {name: 1.0 for name in names}, {}
        active_names = tuple(
            name
            for name, channels in self._assignment.items()
            if any(
                mask.get(channel, False) and channel in measurement
                for channel in channels
            )
        )
        if self.weighting_rule == "fixed":
            # The constants are frozen priors. Availability is causal, so
            # normalize only over locals that contribute an assigned
            # measurement increment at this step (protocol amendment A-003).
            fixed = self._fixed_weights or {}
            active_total = sum(fixed[name] for name in active_names)
            if active_names and active_total <= 0.0:
                raise FloatingPointError(
                    "active fixed-weight priors have zero total and cannot "
                    "be normalized"
                )
            return {
                name: (
                    fixed[name] / active_total
                    if name in active_names and active_total > 0.0
                    else 0.0
                )
                for name in names
            }, {}
        if self.weighting_rule == "equal":
            equal = 1.0 / len(active_names) if active_names else 0.0
            return {
                name: equal if name in active_names else 0.0 for name in names
            }, {}

        # Covariance-adaptive baseline: causal inverse predicted-innovation
        # trace, normalized over local filters that actually have an active
        # disjoint measurement increment at this step. No truth, dropout
        # script, posterior, or MFKF observability quantity enters this rule.
        inverse_traces: dict[str, float] = {}
        for name, channels in self._assignment.items():
            local_mask = {channel: mask.get(channel, False) for channel in channels}
            z, H, R, _ = vehicle.stack_active_channels(
                measurement, local_mask, self.r_variances
            )
            if z.size == 0:
                continue
            innovation_trace = float(np.trace(H @ self.P @ H.T + R))
            if not np.isfinite(innovation_trace) or innovation_trace <= 0.0:
                raise FloatingPointError(
                    f"invalid predicted innovation trace for {name}: "
                    f"{innovation_trace}"
                )
            inverse_traces[name] = 1.0 / max(
                innovation_trace, _INNOVATION_TRACE_FLOOR
            )
        total = sum(inverse_traces.values())
        gammas = {
            name: (inverse_traces.get(name, 0.0) / total if total > 0.0 else 0.0)
            for name in names
        }
        return gammas, {
            "covariance_adaptive_inverse_traces": inverse_traces,
            "covariance_adaptive_no_active_measurement": not inverse_traces,
        }

    def _prediction_innovation_diagnostics(self, measurement, mask) -> dict:
        """Global prediction-innovation NIS before any local update/fusion.

        The stack contains exactly the disjoint channels used by safe global
        fusion. Its degrees of freedom therefore follow the effective mask at
        this step. A complete measurement loss records ``None`` rather than a
        fabricated zero statistic.
        """
        assigned_channels = {
            channel for channels in self._assignment.values() for channel in channels
        }
        global_mask = {
            channel: mask.get(channel, False) for channel in assigned_channels
        }
        z, H, R, active = vehicle.stack_active_channels(
            measurement, global_mask, self.r_variances
        )
        if z.size == 0:
            return {
                "nis": None,
                "nis_dof": None,
                "nis_active_channels": [],
            }
        innovation = vehicle.wrap_angular_rows(z - H @ self.x, active)
        innovation_covariance = H @ self.P @ H.T + R
        try:
            nis = float(
                innovation
                @ np.linalg.solve(innovation_covariance, innovation)
            )
        except np.linalg.LinAlgError:
            return {
                "nis": None,
                "nis_dof": None,
                "nis_active_channels": active,
                "nis_failure": "singular_prediction_innovation_covariance",
            }
        return {
            "nis": nis,
            "nis_dof": int(z.size),
            "nis_active_channels": active,
        }

    def _fuse_safe(self, measurement, mask, gammas: dict[str, float]) -> list[str]:
        """Safe fusion: gamma-weighted measurement-information increments over
        the one shared prediction prior (Day 3 P1 resolution)."""
        Y_prior = np.linalg.inv(self.P)
        y_prior = Y_prior @ self.x
        Y_g = Y_prior.copy()
        y_g = y_prior.copy()
        active_all: list[str] = []
        for name, channels in self._assignment.items():
            lf_mask = {ch: mask.get(ch, False) for ch in channels}
            z, H, R, active = vehicle.stack_active_channels(measurement, lf_mask, self.r_variances)
            if z.size == 0:
                continue  # this LF's external set is fully masked: no increment
            innovation_z = vehicle.wrap_angular_rows(z - H @ self.x, active) + H @ self.x
            R_inv = np.linalg.inv(R)
            gamma = gammas[name]
            Y_g += gamma * (H.T @ R_inv @ H)
            y_g += gamma * (H.T @ R_inv @ innovation_z)
            active_all.extend(active)
        self.P = symmetrize(np.linalg.inv(Y_g))
        self.x = self.P @ y_g
        return active_all

    def _fuse_eq010_naive(self, gammas: dict[str, float]) -> list[str]:
        """EQ-010 legacy/reference arm: full local-posterior summation.

        P_g^-1 = sum_i gamma_i P_i^-1;  P_g^-1 x_g = sum_i gamma_i P_i^-1 x_i.
        DOUBLE-COUNTS shared prior/process/proprioceptive information by
        construction (derivation notebook) — labeled reference only.
        """
        Y_g = np.zeros_like(self.P)
        y_g = np.zeros(self.x.shape)
        for name in self._assignment:
            lf = self.local_filters[name]
            gamma = gammas[name]
            Y_i = np.linalg.inv(lf.P)
            Y_g += gamma * Y_i
            y_g += gamma * (Y_i @ lf.x)
        self.P = symmetrize(np.linalg.inv(Y_g))
        self.x = self.P @ y_g
        return []

    def _apply_feedback_reset(self) -> bool:
        """Global-to-local reset x_i <- x_g, P_i <- N P_g (beta_i = 1/N).

        Suspended while any divergence flag is active (declared mitigation);
        returns whether the reset was applied.
        """
        if is_diverged(self.x, self.P, self.trace_bound):
            return False
        for lf in self.local_filters.values():
            if is_diverged(lf.x, lf.P, lf.trace_bound):
                return False
        P_reset = symmetrize(self.n_locals * self.P)
        for lf in self.local_filters.values():
            lf.x = self.x.copy()
            lf.P = P_reset.copy()
        return True

    def update(self, measurement: dict[str, tuple[float, ...]], mask: dict[str, bool]) -> None:
        nis_diag = self._prediction_innovation_diagnostics(measurement, mask)
        local_diag = self._local_updates(measurement, mask)
        fusion_started_ns = (
            time.perf_counter_ns() if self.profile_fusion_runtime else None
        )
        gammas, gamma_diag = self._gamma_weights(measurement, mask)
        if self.fusion_rule == "eq010_naive":
            active_all = self._fuse_eq010_naive(gammas)
        else:
            active_all = self._fuse_safe(measurement, mask, gammas)
        feedback_applied = self._apply_feedback_reset() if self.feedback else False
        self._diag = {
            "active_channels": active_all,
            "local": local_diag,
            "fusion_rule": self.fusion_rule,
            "weighting_rule": self.weighting_rule,
            "gamma": {k: float(v) for k, v in gammas.items()},
            "feedback_applied": feedback_applied,
            **nis_diag,
            **gamma_diag,
        }
        if fusion_started_ns is not None:
            self._diag["runtime_profile"] = {
                "fusion_time_s": (time.perf_counter_ns() - fusion_started_ns) / 1e9
            }

    def current_step(self) -> EstimatorStep:
        return make_step(self.time_s, self.x, self.P, dict(self._diag), self.trace_bound)


class ModifiedFederatedKalmanFilter(FederatedKalmanFilter):
    """MFKF: FKF plus EQ-008/EQ-009 observability-degree correction factors
    applied to the local measurement-information increments (CON-001 mechanism
    under test; adopted criterion, D3 boundary).

    Config keys (pre-registered): ``do_order_window`` (n sub-steps of the
    EQ-007 stack; default = state dimension per the corpus 'system order'),
    ``do_moment_window`` (sliding second-moment window, default 20).
    """

    def __init__(self, config: dict | None = None, feedback: bool = False):
        super().__init__(config, feedback=feedback)
        # The MFKF rule is defined exclusively by EQ-008/EQ-009 below; the
        # newly added baseline selector must not alter historical MFKF gamma
        # behavior or its zero-observability fallback.
        self.weighting_rule = "observability_adaptive"
        self._diag["weighting_rule"] = self.weighting_rule
        order_window = int(self.config.get("do_order_window", vehicle.STATE_DIM))
        moment_window = int(self.config.get("do_moment_window", 20))
        self._do = {
            name: DegreeOfObservabilityEstimator(
                state_dim=vehicle.STATE_DIM,
                order_window=order_window,
                moment_window=moment_window,
            )
            for name in self._assignment
        }

    def _gamma_weights(self, measurement, mask) -> tuple[dict[str, float], dict]:
        """EQ-008 window analysis per LF -> lambda_i -> EQ-009 gamma_i."""
        lambdas: dict[str, float] = {}
        D_all: dict[str, list[float]] = {}
        ranks: dict[str, int] = {}
        for name, do_estimator in self._do.items():
            lf_channels = self._local_channels[name]
            lf_mask = {ch: mask.get(ch, False) for ch in lf_channels}
            z, H, _, _ = vehicle.stack_active_channels(measurement, lf_mask, self.r_variances)
            F_prev = self._pre_predict_jacobians.get(name, np.eye(vehicle.STATE_DIM))
            do_estimator.push(F_prev, H, z)
            D, lam, rank = do_estimator.analyze(self.x)
            lambdas[name] = lam
            D_all[name] = [float(v) for v in D]
            ranks[name] = rank
        names = list(self._assignment)
        gamma_list, fallback = fusion_correction_factors(
            [lambdas[n] for n in names], feedback=self.feedback
        )
        gammas = dict(zip(names, gamma_list))
        diag = {
            "lambda": {k: float(v) for k, v in lambdas.items()},
            "D": D_all,
            "obs_rank": ranks,
            "gamma_fallback_fixed_weights": fallback,
        }
        if self.diagnostics_capture:
            diag["score_intermediates"] = {
                name: {
                    key: (value.copy() if isinstance(value, np.ndarray) else value)
                    for key, value in self._do[name].last_intermediates.items()
                }
                for name in names
            }
            diag["lambda_sum"] = float(sum(lambdas.values()))
        return gammas, diag


class ConsistencyAnchoredFederatedKalmanFilter(FederatedKalmanFilter):
    """MECH-9BD-01 causal innovation-calibrated information admission.

    Each disjoint local likelihood increment is admitted with
    ``gamma_i = clip(1 / u_bar_i, gamma_min, 1)`` only after the accumulated
    effective-degrees-of-freedom and local EQ-007 full-rank gates open.
    Unlike the failed MFKF score map, these factors are not normalized across
    local filters and never depend on lambda or D.
    """

    _FORBIDDEN_CONFIG_KEYS = frozenset(
        {
            "truth",
            "truth_states",
            "oracle_labels",
            "future_measurements",
            "dropout_script",
            "scenario_id",
            "segment_labels",
        }
    )

    def __init__(self, config: dict | None = None, feedback: bool = False):
        raw_config = dict(config or {})
        forbidden = sorted(self._FORBIDDEN_CONFIG_KEYS.intersection(raw_config))
        if forbidden:
            raise ValueError(
                "MECH-9BD-01 rejects non-causal/oracle estimator config keys: "
                f"{forbidden}"
            )
        if feedback:
            raise ValueError("MECH-9BD-01 is frozen as a no-feedback mechanism")
        if str(raw_config.get("fusion_rule", "safe")) != "safe":
            raise ValueError("MECH-9BD-01 requires safe information fusion")
        raw_config["fusion_rule"] = "safe"
        raw_config["weighting_rule"] = "unit_information"
        super().__init__(raw_config, feedback=False)
        self.weighting_rule = "consistency_anchored_innovation_admission"
        self._diag["weighting_rule"] = self.weighting_rule

        rho = float(self.config.get("cia_rho", 0.94))
        gamma_min = float(self.config.get("cia_gamma_min", 0.05))
        min_dof = float(self.config.get("cia_min_accumulated_dof", 20.0))
        rank_gate = self.config.get("cia_rank_gate_enabled", True)
        force_gate_open = self.config.get("cia_force_gate_open", False)
        if not isinstance(force_gate_open, bool):
            raise ValueError("cia_force_gate_open must be Boolean")
        self._cia_force_gate_open = force_gate_open
        self._admission = ConsistencyAdmissionController(
            tuple(self._assignment),
            rho=rho,
            gamma_min=gamma_min,
            min_accumulated_dof=0.0 if force_gate_open else min_dof,
            rank_gate_enabled=False if force_gate_open else rank_gate,
        )
        order_window = int(self.config.get("do_order_window", vehicle.STATE_DIM))
        moment_window = int(self.config.get("do_moment_window", 20))
        self._do = {
            name: DegreeOfObservabilityEstimator(
                state_dim=vehicle.STATE_DIM,
                order_window=order_window,
                moment_window=moment_window,
            )
            for name in self._assignment
        }

    def _gamma_weights(self, measurement, mask) -> tuple[dict[str, float], dict]:
        """Apply the frozen per-local backward recursion and rank gate."""
        gammas: dict[str, float] = {}
        u_bar: dict[str, float] = {}
        epsilon_all: dict[str, float | None] = {}
        measurement_dof: dict[str, int] = {}
        accumulated_dof: dict[str, float] = {}
        gates: dict[str, bool] = {}
        ranks: dict[str, int] = {}
        lambdas: dict[str, float] = {}
        D_all: dict[str, list[float]] = {}
        active: dict[str, bool] = {}

        for name, do_estimator in self._do.items():
            diagnostic_channels = self._local_channels[name]
            diagnostic_mask = {
                channel: mask.get(channel, False)
                for channel in diagnostic_channels
            }
            z_obs, H_obs, _, _ = vehicle.stack_active_channels(
                measurement, diagnostic_mask, self.r_variances
            )
            F_prev = self._pre_predict_jacobians.get(
                name, np.eye(vehicle.STATE_DIM)
            )
            do_estimator.push(F_prev, H_obs, z_obs)
            D, lam, rank = do_estimator.analyze(self.x)
            ranks[name] = int(rank)
            lambdas[name] = float(lam)
            D_all[name] = [float(value) for value in D]

            assigned_channels = self._assignment[name]
            assigned_mask = {
                channel: mask.get(channel, False)
                for channel in assigned_channels
            }
            z, H, R, assigned_active = vehicle.stack_active_channels(
                measurement, assigned_mask, self.r_variances
            )
            is_active = bool(z.size)
            epsilon: float | None = None
            if is_active:
                innovation = vehicle.wrap_angular_rows(
                    z - H @ self.x, assigned_active
                )
                innovation_covariance = H @ self.P @ H.T + R
                epsilon = float(
                    innovation
                    @ np.linalg.solve(innovation_covariance, innovation)
                )
            step = self._admission.update(
                name,
                epsilon=epsilon,
                measurement_dof=int(z.size),
                active=is_active,
                full_rank=rank == vehicle.STATE_DIM,
            )
            gammas[name] = step.gamma
            u_bar[name] = step.u_bar
            epsilon_all[name] = step.epsilon
            measurement_dof[name] = step.measurement_dof
            accumulated_dof[name] = step.accumulated_dof
            gates[name] = step.gate_open
            active[name] = step.active

        applied_budget = float(
            sum(gammas[name] for name, is_active in active.items() if is_active)
        )
        return gammas, {
            "u_bar": u_bar,
            "epsilon": epsilon_all,
            "local_nis_dof": measurement_dof,
            "accumulated_dof": accumulated_dof,
            "admission_gate": gates,
            "applied_information_budget": applied_budget,
            "lambda": lambdas,
            "D": D_all,
            "obs_rank": ranks,
            "cia_rank_gate_enabled": self._admission.rank_gate_enabled,
            "cia_force_gate_open": self._cia_force_gate_open,
            "gamma_sum_unconstrained": float(sum(gammas.values())),
        }
