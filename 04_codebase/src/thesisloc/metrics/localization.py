"""Localization error metrics (ARCH-001 section 2 common set).

Implemented: pure metric arithmetic (2D RMSE, error percentiles), per-segment
scoring, dropout-event summaries, NEES/NIS consistency statistics, and the
TGT-003 transition spike ratio (Day 7, EXP-BENCH-05 scope). The
pre-registered aggregate gate (TGT-005) is mechanically enforced by
``aggregate_metric``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Point2D = tuple[float, float]

# State components that are angles in the six-state vehicle contract
# (thesisloc.models.vehicle.STATE_NAMES): theta (2) and phi (5). NEES error
# rows at these indices are wrapped before the quadratic form.
ANGULAR_STATE_INDICES: tuple[int, ...] = (2, 5)


def rmse_2d(estimates: Sequence[Point2D], truths: Sequence[Point2D]) -> float:
    """Root-mean-square 2D position error [m] over paired samples."""
    if len(estimates) != len(truths):
        raise ValueError("estimates and truths must have equal length")
    if not estimates:
        raise ValueError("cannot compute RMSE of an empty sequence")
    total = 0.0
    for (ex, ey), (tx, ty) in zip(estimates, truths):
        total += (ex - tx) ** 2 + (ey - ty) ** 2
    return math.sqrt(total / len(estimates))


def horizontal_errors(estimates: Sequence[Point2D], truths: Sequence[Point2D]) -> list[float]:
    """Per-sample 2D Euclidean position errors [m]."""
    if len(estimates) != len(truths):
        raise ValueError("estimates and truths must have equal length")
    return [
        math.hypot(ex - tx, ey - ty) for (ex, ey), (tx, ty) in zip(estimates, truths)
    ]


def error_percentile(errors: Sequence[float], percentile: float) -> float:
    """Error CDF percentile (p50/p90/p95 of TGT-005), linear interpolation."""
    if not errors:
        raise ValueError("cannot compute a percentile of an empty sequence")
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be in [0, 100]")
    ordered = sorted(errors)
    if len(ordered) == 1:
        return ordered[0]
    rank = (percentile / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def aggregate_metric(metric_values: dict[str, float], preregistered: str) -> float:
    """Return the pre-registered aggregate metric value — and nothing else.

    Mechanical enforcement of the RES-008 lesson (TGT-005): a headline
    aggregate may only be emitted if it was declared in the config before the
    run. Placeholder declarations (e.g. 'PENDING-D4') are rejected.
    """
    if not preregistered or preregistered.upper().startswith("PENDING"):
        raise ValueError(
            "no pre-registered aggregate metric declared (TGT-005 gate); "
            "refusing to emit a headline aggregate"
        )
    if preregistered not in metric_values:
        raise KeyError(f"pre-registered aggregate '{preregistered}' not among computed metrics")
    return metric_values[preregistered]


def mae_2d(estimates: Sequence[Point2D], truths: Sequence[Point2D]) -> float:
    """Mean absolute 2D position error [m] over paired samples."""
    errors = horizontal_errors(estimates, truths)
    if not errors:
        raise ValueError("cannot compute MAE of an empty sequence")
    return sum(errors) / len(errors)


def summarize_by_segment(
    errors: Sequence[float], segments: Sequence[str]
) -> dict[str, dict[str, float]]:
    """Per-segment error summaries (CON-003 per-segment scoring object).

    Segment labels come from ground truth and are used for SCORING ONLY —
    this function never feeds any runtime estimator or detector. Returns per
    label: n, rmse, mae, p50/p90/p95.
    """
    if len(errors) != len(segments):
        raise ValueError("errors and segments must have equal length")
    grouped: dict[str, list[float]] = {}
    for error, label in zip(errors, segments):
        grouped.setdefault(str(label), []).append(float(error))
    summary: dict[str, dict[str, float]] = {}
    for label, values in grouped.items():
        summary[label] = {
            "n": float(len(values)),
            "rmse": math.sqrt(sum(v**2 for v in values) / len(values)),
            "mae": sum(values) / len(values),
            "p50": error_percentile(values, 50),
            "p90": error_percentile(values, 90),
            "p95": error_percentile(values, 95),
        }
    return summary


def nees_series(
    estimator_steps, truth_states, angular_indices: Sequence[int] = ANGULAR_STATE_INDICES
) -> list[float | None]:
    """Per-step NEES (x_hat - x)^T P^-1 (x_hat - x) over the full state.

    ``estimator_steps`` are EstimatorStep records; ``truth_states`` the true
    state tuples (scoring only). Steps with a non-finite, singular, or
    non-positive-definite covariance yield None (NEES is non-negative by
    definition for a PD covariance, so an invalid P must be recorded as an
    invalid step — counted by the consistency summary, never dropped silently
    and never emitted as a meaningless number).

    ``angular_indices`` names the state components that are angles; their error
    rows are wrapped to [-pi, pi) before the quadratic form (Step 8 correction
    C-009). Without this, an estimate and a truth that straddle the +/-pi seam
    produce an error of ~2*pi for a physically near-zero heading difference,
    inflating NEES by orders of magnitude. The innovation path already wraps
    (``vehicle.wrap_angular_rows``); the state-error path must match it.
    Defaults to the six-state vehicle contract (theta, phi). Pass an empty
    tuple for a state vector with no angular components.
    """
    import numpy as np

    from ..models.vehicle import wrap_angle

    values: list[float | None] = []
    for step, truth in zip(estimator_steps, truth_states):
        err = np.asarray(step.estimate, dtype=float) - np.asarray(truth, dtype=float)
        for idx in angular_indices:
            if idx < err.size:
                err[idx] = wrap_angle(float(err[idx]))
        P = np.asarray(step.covariance, dtype=float)
        if not (np.all(np.isfinite(err)) and np.all(np.isfinite(P))):
            values.append(None)
            continue
        try:
            # Cholesky enforces positive definiteness (the ARCH-001 numerical
            # failure condition); a degenerate particle covariance fails here.
            L = np.linalg.cholesky(0.5 * (P + P.T))
            w = np.linalg.solve(L, err)
            values.append(float(w @ w))
        except np.linalg.LinAlgError:
            values.append(None)
    return values


def consistency_summary(
    series: Sequence[float | None],
    dof: int | Sequence[int | None],
    confidence: float = 0.95,
) -> dict[str, float | None]:
    """NEES/NIS consistency statistics against the chi-square band.

    ``dof`` is either a constant (NEES over a fixed state subset, or NIS
    under a fixed measurement set) or a PER-STEP sequence aligned with
    ``series``. The per-step form is required whenever sensor masking changes
    the innovation dimension over a run: pooling NIS values with different
    degrees of freedom against a single chi-square band tests the wrong
    distribution (Step 8 correction C-006). Use :func:`nis_dof_series` to
    obtain the per-step sequence from estimator diagnostics.

    Constant-``dof`` returns: mean, ``median`` (robust companion — prefer it
    as the headline whenever the series may diverge, see C-010), fraction of
    valid steps inside the two-sided ``confidence`` band, the band edges,
    dof, and the invalid-step count. With a varying ``dof`` each step is tested against
    its OWN band; ``band_low``/``band_high`` are then None, ``dof`` is None,
    and ``dof_min``/``dof_max``/``normalized_mean`` are added —
    ``normalized_mean`` is the mean of NIS_k/dof_k, whose consistent value is
    1.0 regardless of how the mask varies. A time-averaged mean far above
    ``dof`` indicates overconfidence (ARCH-001 section 2 divergence
    condition 2).
    """
    from scipy.stats import chi2

    varying = not isinstance(dof, int)
    if varying:
        dof_list = list(dof)  # type: ignore[arg-type]
        if len(dof_list) != len(series):
            raise ValueError(
                f"per-step dof sequence has length {len(dof_list)}, "
                f"expected {len(series)} to match the value series"
            )
        pairs = [
            (v, d)
            for v, d in zip(series, dof_list)
            if v is not None and d is not None and d > 0
        ]
    else:
        pairs = [(v, int(dof)) for v in series if v is not None]

    invalid = len(series) - len(pairs)
    if not pairs:
        summary: dict[str, float | None] = {
            "mean": None,
            "median": None,
            "fraction_in_band": None,
            "invalid_steps": float(invalid),
        }
        if varying:
            # Keep the varying-dof result schema stable even when an
            # estimator does not define NIS (for example the bootstrap PF).
            # Downstream experiment aggregation can then record the metric as
            # unavailable instead of crashing or fabricating a value.
            summary.update(
                {
                    "band_low": None,
                    "band_high": None,
                    "dof": None,
                    "dof_min": None,
                    "dof_max": None,
                    "normalized_mean": None,
                }
            )
        return summary

    alpha = 1.0 - confidence
    bands = {d: (float(chi2.ppf(alpha / 2.0, d)), float(chi2.ppf(1.0 - alpha / 2.0, d)))
             for d in {d for _, d in pairs}}
    inside = sum(1 for v, d in pairs if bands[d][0] <= v <= bands[d][1])
    values = [v for v, _ in pairs]
    summary: dict[str, float | None] = {
        "mean": sum(values) / len(values),
        # Robust companion to the mean (Step 8 correction C-010). A diverged
        # filter produces a heavy-tailed NEES series in which a handful of
        # collapsed-covariance steps dominate the arithmetic mean, making it
        # an uninterpretable headline number. The median and the in-band
        # fraction stay bounded and carry the finding honestly.
        "median": error_percentile(values, 50),
        "fraction_in_band": inside / len(pairs),
        "invalid_steps": float(invalid),
    }
    if varying:
        dofs = [d for _, d in pairs]
        summary.update(
            {
                "band_low": None,
                "band_high": None,
                "dof": None,
                "dof_min": float(min(dofs)),
                "dof_max": float(max(dofs)),
                "normalized_mean": sum(v / d for v, d in pairs) / len(pairs),
            }
        )
    else:
        low, high = bands[int(dof)]
        summary.update(
            {"band_low": low, "band_high": high, "dof": float(int(dof))}
        )
    return summary


def nis_series(estimator_steps) -> list[float | None]:
    """Per-step NIS from estimator diagnostics (None when no update ran)."""
    return [step.diagnostics.get("nis") for step in estimator_steps]


def nis_dof_series(estimator_steps) -> list[int | None]:
    """Per-step NIS degrees of freedom = masked innovation dimension.

    Read from the estimator's recorded ``nis_dof`` diagnostic; steps with no
    measurement update yield None. Pair with :func:`nis_series` and pass both
    to :func:`consistency_summary` so that dropout-varying degrees of freedom
    are tested against the correct chi-square band per step.
    """
    return [step.diagnostics.get("nis_dof") for step in estimator_steps]


def transition_spike_ratio(
    errors: Sequence[float],
    segments: Sequence[str],
    transition_labels: Sequence[str] = ("transition_A", "transition_B"),
) -> float | None:
    """TGT-003 spike ratio: transition-segment p95 error over the p50 of the
    adjacent steady-state (non-transition) segments (declared metric
    definition, pre-registered in the EXP-BENCH-05 config). None when the
    trace lacks either segment kind.
    """
    transition = [e for e, s in zip(errors, segments) if s in set(transition_labels)]
    steady = [e for e, s in zip(errors, segments) if s not in set(transition_labels)]
    if not transition or not steady:
        return None
    steady_p50 = error_percentile(steady, 50)
    if steady_p50 <= 0:
        return None
    return error_percentile(transition, 95) / steady_p50


def summarize_dropout_events(
    times_s: Sequence[float],
    errors: Sequence[float],
    events: Sequence[dict],
    recovery_threshold_m: float,
) -> list[dict[str, float | str | None]]:
    """Per-dropout-event summaries from the scripted event log.

    For each event: peak error inside the dropout window and post-dropout
    recovery time (first time after the window at which the error falls below
    ``recovery_threshold_m``; None if it never does within the trace).
    """
    if len(times_s) != len(errors):
        raise ValueError("times_s and errors must have equal length")
    summaries: list[dict[str, float | str | None]] = []
    for event in events:
        onset = float(event["onset_s"])
        end = onset + float(event["duration_s"])
        during = [e for t, e in zip(times_s, errors) if onset <= t < end]
        recovery_s: float | None = None
        for t, e in zip(times_s, errors):
            if t >= end and e <= recovery_threshold_m:
                recovery_s = t - end
                break
        summaries.append(
            {
                "channel": str(event["channel"]),
                "mode": str(event.get("mode", "hard")),
                "onset_s": onset,
                "duration_s": float(event["duration_s"]),
                "peak_error_during_m": max(during) if during else None,
                "recovery_time_s": recovery_s,
            }
        )
    return summaries
