"""Pure S5 metric arithmetic for one run (REQ-EVL-002..015, REQ-EST-055).

Every function here is deterministic and truth-aware by design: S5 scores estimates against
ground truth after the run. Nothing here feeds an S4 estimator. Units: metres, seconds,
radians. ``thesisloc.metrics.localization`` is reused unchanged where its semantics match
(percentiles, per-segment summaries, NEES, chi-square consistency, transition spike ratio,
event recovery); the differences are documented in ``reference/evaluation.md``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.stats import chi2  # type: ignore[import-untyped]

from thesisloc.metrics.localization import (
    consistency_summary,
    error_percentile,
    nees_series,
    summarize_dropout_events,
    transition_spike_ratio,
)

FloatArray = NDArray[np.float64]
CONTEXTS = ("indoor", "transition", "outdoor")
PERCENTILES = (50, 75, 90, 95)


def context_of(segment: str) -> str:
    """Map a truth segment label (``indoor_A``, ``transition_B``, ``outdoor``) to a context."""
    for context in CONTEXTS:
        if segment.startswith(context):
            return context
    raise ValueError(f"Unknown segment label {segment!r}")


@dataclass(frozen=True, slots=True)
class Truth:
    """Regular truth grid: times, horizontal body positions, segments and route distance."""

    time_s: FloatArray
    xy: FloatArray
    segment: tuple[str, ...]
    route_m: FloatArray

    def __post_init__(self) -> None:
        n = self.time_s.size
        if n < 2 or np.any(np.diff(self.time_s) <= 0):
            raise ValueError("Truth needs at least two strictly increasing times")
        if self.xy.shape != (n, 2) or len(self.segment) != n or self.route_m.shape != (n,):
            raise ValueError("Truth arrays must share one length")

    def inside(self, t: FloatArray) -> NDArray[np.bool_]:
        """Times within the truth horizon (closed interval)."""
        return np.asarray((t >= self.time_s[0]) & (t <= self.time_s[-1]), dtype=np.bool_)

    def position(self, t: FloatArray) -> FloatArray:
        """Linearly interpolated horizontal position at ``t`` (inside the horizon)."""
        return np.column_stack(
            [np.interp(t, self.time_s, self.xy[:, 0]), np.interp(t, self.time_s, self.xy[:, 1])]
        )

    def route(self, t: FloatArray) -> FloatArray:
        """Interpolated route distance walked at ``t``."""
        return np.interp(t, self.time_s, self.route_m)

    def segment_at(self, t: FloatArray) -> list[str]:
        """Segment of the latest truth sample at or before ``t`` (the oracle-channel rule)."""
        i = np.searchsorted(self.time_s, t, side="right") - 1
        i = np.clip(i, 0, self.time_s.size - 1)
        return [self.segment[k] for k in i]

    def runs(self) -> list[tuple[str, float, float]]:
        """Contiguous segment runs ``(label, onset_s, end_s)``; end is the next onset."""
        out: list[tuple[str, float, float]] = []
        start = 0
        for k in range(1, len(self.segment) + 1):
            if k == len(self.segment) or self.segment[k] != self.segment[start]:
                end = float(self.time_s[k]) if k < len(self.segment) else float(self.time_s[-1])
                out.append((self.segment[start], float(self.time_s[start]), end))
                start = k
        return out

    def context_changes(self) -> list[tuple[float, str, str]]:
        """True context changes ``(time_s, from, to)`` on the truth grid."""
        contexts = [context_of(s) for s in self.segment]
        return [
            (float(self.time_s[k]), contexts[k - 1], contexts[k])
            for k in range(1, len(contexts))
            if contexts[k] != contexts[k - 1]
        ]


def error_statistics(errors: Sequence[float]) -> dict[str, float | int | None]:
    """n, mean, median, RMSE, P50/P75/P90/P95, max and empirical CE95 [m].

    Percentiles use ``thesisloc`` ``error_percentile`` (linear interpolation). CE95 is the
    empirical radius containing 95 % of the horizontal errors, so it equals P95 by
    construction; it is reported under its own name because REQ-EVL-005 lists it.
    """
    values = [float(e) for e in errors]
    if not values:
        return dict(
            n=0,
            mean_m=None,
            median_m=None,
            rmse_m=None,
            max_m=None,
            ce95_m=None,
            **{f"p{p}_m": None for p in PERCENTILES},
        )
    arr = np.asarray(values)
    stats: dict[str, float | int | None] = dict(
        n=len(values),
        mean_m=float(arr.mean()),
        median_m=error_percentile(values, 50),
        rmse_m=float(math.sqrt(float(np.mean(arr**2)))),
        max_m=float(arr.max()),
    )
    for p in PERCENTILES:
        stats[f"p{p}_m"] = error_percentile(values, p)
    stats["ce95_m"] = stats["p95_m"]
    return stats


def availability(valid_times: FloatArray, grid: FloatArray, max_age_s: float) -> FloatArray:
    """Per grid time: 1 if a valid output exists in ``(g - max_age_s, g]``, else 0."""
    if valid_times.size == 0:
        return np.zeros(grid.size)
    t = np.sort(valid_times)
    i = np.searchsorted(t, grid, side="right") - 1
    latest = np.where(i >= 0, t[np.clip(i, 0, None)], -np.inf)
    return ((grid - latest) < max_age_s).astype(np.float64)


def max_excursion(points: FloatArray, path: FloatArray) -> float | None:
    """Largest distance [m] from an estimate to the true walked path (a polyline).

    Unlike the maximum error, this ignores timing: an estimate that lags along the true
    path has a large error but no excursion.
    """
    if points.size == 0:
        return None
    line = shapely.LineString(path)
    return float(np.max(shapely.distance(line, shapely.points(points))))


def drift_per_distance(errors: FloatArray, route_m: FloatArray) -> float | None:
    """Dead-reckoning drift: final error over the distance walked since the first output."""
    if errors.size < 2:
        return None
    walked = float(route_m[-1] - route_m[0])
    if walked <= 0:
        return None
    return float(errors[-1] / walked)


class _Step:
    """Minimal ``EstimatorStep`` shape for ``thesisloc`` ``nees_series``."""

    __slots__ = ("estimate", "covariance")

    def __init__(self, estimate: FloatArray, covariance: FloatArray) -> None:
        self.estimate, self.covariance = estimate, covariance


def position_nees(est: FloatArray, cov: FloatArray, truth: FloatArray) -> list[float | None]:
    """Horizontal-position NEES (2 dof) through ``thesisloc`` ``nees_series``, no angles."""
    steps = [_Step(est[k], cov[k].reshape(2, 2)) for k in range(est.shape[0])]
    values: list[float | None] = nees_series(steps, [tuple(p) for p in truth], angular_indices=())
    return values


def nees_consistency(series: Sequence[float | None], confidence: float) -> dict[str, Any]:
    """Per-step chi-square(2) band plus the N-step ANEES band.

    The ANEES band ``[chi2(a/2, 2N)/N, chi2(1-a/2, 2N)/N]`` assumes independent steps;
    time-correlated errors make it optimistic. Both are reported, never one alone.
    """
    if not series:
        return dict(steps=0)
    summary = consistency_summary(list(series), 2, confidence)
    valid = [v for v in series if v is not None]
    alpha = 1.0 - confidence
    n = len(valid)
    out: dict[str, Any] = dict(
        steps=len(series),
        anees=summary["mean"],
        nees_median=summary["median"],
        nees_fraction_in_band=summary["fraction_in_band"],
        nees_band_low=summary.get("band_low"),
        nees_band_high=summary.get("band_high"),
        nees_invalid=int(summary["invalid_steps"] or 0),
    )
    if n:
        out["anees_band_low"] = float(chi2.ppf(alpha / 2.0, 2 * n) / n)
        out["anees_band_high"] = float(chi2.ppf(1.0 - alpha / 2.0, 2 * n) / n)
    return out


def nis_consistency(
    values: Sequence[float | None], dofs: Sequence[int | None], confidence: float
) -> dict[str, Any]:
    """``thesisloc`` ``consistency_summary`` with per-update dof (attempted updates)."""
    if not values:
        return dict(updates=0)
    summary = consistency_summary(list(values), list(dofs), confidence)
    return dict(
        updates=len(values),
        nis_normalized_mean=summary["normalized_mean"],
        nis_median=summary["median"],
        nis_fraction_in_band=summary["fraction_in_band"],
        nis_dof_min=summary["dof_min"],
        nis_dof_max=summary["dof_max"],
        nis_invalid=int(summary["invalid_steps"] or 0),
    )


def divergence(flags: Sequence[bool]) -> tuple[int, int]:
    """(onsets, diverged outputs): onsets count false->true changes in time order."""
    onsets = sum(1 for k, f in enumerate(flags) if f and (k == 0 or not flags[k - 1]))
    return onsets, sum(1 for f in flags if f)


def spike_ratio(errors: Sequence[float], segments: Sequence[str]) -> float | None:
    """``thesisloc`` TGT-003 spike ratio over every ``transition*`` label present."""
    labels = tuple(sorted({s for s in segments if s.startswith("transition")}))
    if not labels:
        return None
    ratio: float | None = transition_spike_ratio(list(errors), list(segments), labels)
    return ratio


def recovery(
    times: FloatArray,
    errors: FloatArray,
    events: Sequence[dict[str, Any]],
    threshold_m: float,
    window_s: float,
) -> list[dict[str, Any]]:
    """Per event: ``thesisloc`` peak/recovery plus mean error just before and after.

    ``recovery_time_s`` is measured from the end of the event window to the first output at
    or below ``threshold_m`` (``None`` if never); the windows are ``[onset - W, onset)`` and
    ``[end, end + W)``.
    """
    rows: list[dict[str, Any]] = summarize_dropout_events(
        list(times), list(errors), list(events), threshold_m
    )
    for row, event in zip(rows, events, strict=True):
        onset = float(event["onset_s"])
        end = onset + float(event["duration_s"])
        pre = errors[(times >= onset - window_s) & (times < onset)]
        post = errors[(times >= end) & (times < end + window_s)]
        row["pre_mean_error_m"] = float(pre.mean()) if pre.size else None
        row["post_mean_error_m"] = float(post.mean()) if post.size else None
    return rows


def detector_metrics(times: FloatArray, labels: Sequence[str], truth: Truth) -> dict[str, Any]:
    """Accuracy, 3-class confusion, switches, false switches and latency of one detector.

    - A switch is a change of the decision between consecutive outputs; it is false when its
      new label differs from the true context at the switch time.
    - For each true context change at ``t_e`` into context ``c``, latency is the first
      output time ``>= t_e`` whose label is ``c``, before the next true change; otherwise
      the change is missed.
    """
    true = [context_of(s) for s in truth.segment_at(times)]
    n = len(labels)
    index = {c: i for i, c in enumerate(CONTEXTS)}
    confusion = [[0] * 3 for _ in CONTEXTS]
    for t_label, d_label in zip(true, labels, strict=True):
        confusion[index[t_label]][index[d_label]] += 1
    correct = sum(confusion[i][i] for i in range(3))
    switches = [k for k in range(1, n) if labels[k] != labels[k - 1]]
    false_switches = sum(1 for k in switches if labels[k] != true[k])
    changes = truth.context_changes()
    latencies: list[dict[str, Any]] = []
    for j, (t_e, before, after) in enumerate(changes):
        horizon = changes[j + 1][0] if j + 1 < len(changes) else math.inf
        hit = next(
            (float(times[k]) for k in range(n) if t_e <= times[k] < horizon and labels[k] == after),
            None,
        )
        latencies.append(
            dict(
                time_s=t_e,
                from_context=before,
                to_context=after,
                latency_s=None if hit is None else hit - t_e,
            )
        )
    found = [x["latency_s"] for x in latencies if x["latency_s"] is not None]
    recall = {
        c: (confusion[i][i] / sum(confusion[i]) if sum(confusion[i]) else None)
        for i, c in enumerate(CONTEXTS)
    }
    return dict(
        outputs=n,
        accuracy=correct / n if n else None,
        confusion=dict(classes=list(CONTEXTS), rows_true_columns_decided=confusion),
        recall=recall,
        switches=len(switches),
        false_switches=false_switches,
        true_changes=len(changes),
        missed_changes=len(latencies) - len(found),
        latency_mean_s=float(np.mean(found)) if found else None,
        latency_median_s=float(np.median(found)) if found else None,
        latency_max_s=float(np.max(found)) if found else None,
        latencies=latencies,
    )
