"""S5 scorer for one run: every estimator, overall, per segment and per context (REQ-EVL).

The scorer aligns each estimator output with interpolated truth, then computes the per-run
metrics of master prompt §6.10, the transition metrics deferred from M6 (REQ-EST-055) and the
detector metrics. Estimators are scored in alphabetical order and never ranked. Oracle arms
are scored like every other output and flagged on every row.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import Field

from thesisim.core.config import ConfigModel
from thesisim.evaluation.metrics import (
    CONTEXTS,
    FloatArray,
    Truth,
    availability,
    context_of,
    detector_metrics,
    divergence,
    drift_per_distance,
    error_statistics,
    max_excursion,
    nees_consistency,
    nis_consistency,
    position_nees,
    recovery,
    spike_ratio,
)

DEAD_RECKONING = ("pdr_only", "pedometer", "vio")
METRIC_COLUMNS: tuple[str, ...] = (
    "n_outputs",
    "n_valid",
    "n_scored",
    "n_outside_truth",
    "mean_m",
    "median_m",
    "rmse_m",
    "p50_m",
    "p75_m",
    "p90_m",
    "p95_m",
    "max_m",
    "ce95_m",
    "availability",
    "time_to_first_output_s",
    "max_excursion_m",
    "drift_per_distance",
    "nees_steps",
    "anees",
    "anees_band_low",
    "anees_band_high",
    "nees_fraction_in_band",
    "nis_updates",
    "nis_normalized_mean",
    "nis_fraction_in_band",
    "divergence_onsets",
    "diverged_outputs",
    "transition_spike_ratio",
)
INTEGER_COLUMNS = frozenset(
    {
        "n_outputs",
        "n_valid",
        "n_scored",
        "n_outside_truth",
        "nees_steps",
        "nis_updates",
        "divergence_onsets",
        "diverged_outputs",
    }
)


class EvaluationConfig(ConfigModel):
    """Declared analysis choices of S5 (not physical parameters; ADR-058)."""

    confidence: float = Field(default=0.95, gt=0.5, lt=1.0)
    availability_rate_hz: float = Field(default=10.0, gt=0.0, le=1000.0)
    max_age_s: float = Field(default=2.0, gt=0.0, le=3600.0)
    recovery_threshold_m: float = Field(default=3.0, gt=0.0, le=1e4)
    transition_window_s: float = Field(default=10.0, gt=0.0, le=3600.0)


@dataclass(slots=True)
class RunScore:
    """Scored tables of one run (all deterministic)."""

    metrics: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    detectors: dict[str, Any] = field(default_factory=dict)
    flags: dict[str, list[str]] = field(default_factory=dict)


def _nis(cells: Sequence[str | None], times: FloatArray) -> tuple[list[Any], list[Any], FloatArray]:
    values: list[float | None] = []
    dofs: list[int | None] = []
    at: list[float] = []
    for cell, t in zip(cells, times, strict=True):
        if not cell:
            continue
        for _channel, nis, dof in json.loads(cell):
            ok = nis is not None and math.isfinite(float(nis))
            values.append(float(nis) if ok else None)
            dofs.append(int(dof))
            at.append(float(t))
    return values, dofs, np.asarray(at, dtype=np.float64)


def _row(
    name: str, meta: dict[str, Any], scope_kind: str, scope: str, values: dict[str, Any]
) -> dict[str, Any]:
    row: dict[str, Any] = dict(
        estimator=name,
        label=meta["label"],
        kind=meta["kind"],
        oracle=meta["oracle"],
        scope_kind=scope_kind,
        scope=scope,
    )
    for column in METRIC_COLUMNS:
        value = values.get(column)
        row[column] = (
            None if value is None else int(value) if column in INTEGER_COLUMNS else float(value)
        )
    return row


class _Series:
    """Rows of one estimator, in the bundle's deterministic time order."""

    def __init__(self, columns: dict[str, list[Any]], index: list[int], truth: Truth) -> None:
        self.t = np.asarray([columns["time_s"][k] for k in index], dtype=np.float64)
        self.valid = np.asarray([bool(columns["valid"][k]) for k in index])
        self.diverged = [bool(columns["diverged"][k]) for k in index]
        self.nis_cells = [columns["nis"][k] for k in index]
        pos = [columns["position_enu_m"][k] for k in index]
        cov = [columns["covariance_m2"][k] for k in index]
        self.scored = self.valid & truth.inside(self.t)
        keep = np.flatnonzero(self.scored)
        self.ts = self.t[keep]
        self.xy = np.asarray([pos[k] for k in keep], dtype=np.float64).reshape(-1, 2)
        self.truth_xy = truth.position(self.ts)
        self.err = np.hypot(*(self.xy - self.truth_xy).T) if keep.size else np.empty(0)
        self.seg = truth.segment_at(self.ts) if keep.size else []
        has_cov = [k for k in keep if cov[k] is not None]
        self.cov_pos = np.searchsorted(keep, has_cov)
        self.nees: list[float | None] = []
        if has_cov:
            self.nees = position_nees(
                self.xy[self.cov_pos],
                np.asarray([cov[k] for k in has_cov], dtype=np.float64),
                self.truth_xy[self.cov_pos],
            )


def _scope_values(
    s: _Series,
    mask: np.ndarray[Any, np.dtype[np.bool_]],
    out_mask: np.ndarray[Any, np.dtype[np.bool_]],
    grid_avail: FloatArray,
    nis: tuple[list[Any], list[Any], FloatArray],
    nis_mask: np.ndarray[Any, np.dtype[np.bool_]],
    config: EvaluationConfig,
) -> dict[str, Any]:
    """Metrics restricted to one scope: ``mask`` over scored outputs, others by time."""
    values: dict[str, Any] = dict(error_statistics(s.err[mask].tolist()))
    values["n_scored"] = values.pop("n")
    values["n_outputs"] = int(out_mask.sum())
    values["n_valid"] = int((s.valid & out_mask).sum())
    values["n_outside_truth"] = int((s.valid & ~s.scored & out_mask).sum())
    values["availability"] = float(grid_avail.mean()) if grid_avail.size else None
    nees_mask = mask[s.cov_pos] if s.cov_pos.size else np.zeros(0, dtype=bool)
    nees = [v for v, m in zip(s.nees, nees_mask, strict=True) if m]
    consistency = nees_consistency(nees, config.confidence)
    values["nees_steps"] = consistency.get("steps")
    for key in ("anees", "anees_band_low", "anees_band_high", "nees_fraction_in_band"):
        values[key] = consistency.get(key)
    vals = [v for v, m in zip(nis[0], nis_mask, strict=True) if m]
    dofs = [d for d, m in zip(nis[1], nis_mask, strict=True) if m]
    nis_summary = nis_consistency(vals, dofs, config.confidence)
    values["nis_updates"] = nis_summary.get("updates")
    values["nis_normalized_mean"] = nis_summary.get("nis_normalized_mean")
    values["nis_fraction_in_band"] = nis_summary.get("nis_fraction_in_band")
    flags = [f for f, m in zip(s.diverged, out_mask, strict=True) if m]
    values["divergence_onsets"], values["diverged_outputs"] = divergence(flags)
    return values


def _member(scope_kind: str, scope: str, segment: str) -> bool:
    """Whether a truth segment label belongs to a segment or context scope."""
    return segment == scope if scope_kind == "segment" else context_of(segment) == scope


def score_run(
    columns: dict[str, list[Any]],
    specs: dict[str, Any],
    truth: Truth,
    detectors: dict[str, list[Any]],
    dropouts: Sequence[dict[str, Any]],
    config: EvaluationConfig,
) -> RunScore:
    """Score every estimator of one run against truth (see module docstring)."""
    result = RunScore()
    by_name: dict[str, list[int]] = {}
    for k, name in enumerate(columns["estimator"]):
        by_name.setdefault(name, []).append(k)
    step = 1.0 / config.availability_rate_hz
    grid = truth.time_s[0] + step * np.arange(
        math.floor((truth.time_s[-1] - truth.time_s[0]) / step + 1e-9) + 1
    )
    grid_seg = truth.segment_at(grid)
    transitions = [
        dict(channel=label, mode="transition", onset_s=onset, duration_s=end - onset)
        for label, onset, end in truth.runs()
        if label.startswith("transition")
    ]
    segments = sorted(set(truth.segment))
    for name in sorted(by_name):
        index = by_name[name]
        meta = dict(
            label=columns["label"][index[0]],
            kind=str(specs.get(name, {}).get("kind", "unknown")),
            oracle=bool(columns["oracle"][index[0]]),
        )
        s = _Series(columns, index, truth)
        nis = _nis(s.nis_cells, s.t)
        nis_seg = truth.segment_at(nis[2]) if nis[2].size else []
        avail = availability(s.t[s.valid], grid, config.max_age_s)
        out_seg = truth.segment_at(s.t)
        all_out = np.ones(s.t.size, dtype=bool)
        overall = _scope_values(
            s,
            np.ones(s.err.size, dtype=bool),
            all_out,
            avail,
            nis,
            np.ones(len(nis[0]), dtype=bool),
            config,
        )
        first = s.t[s.valid]
        overall["time_to_first_output_s"] = (
            float(first.min() - truth.time_s[0]) if first.size else None
        )
        overall["max_excursion_m"] = max_excursion(s.xy, truth.xy)
        if meta["kind"] in DEAD_RECKONING:
            overall["drift_per_distance"] = drift_per_distance(s.err, truth.route(s.ts))
        overall["transition_spike_ratio"] = spike_ratio(s.err.tolist(), s.seg)
        result.metrics.append(_row(name, meta, "overall", "all", overall))
        scopes = [("segment", g) for g in segments] + [("context", c) for c in CONTEXTS]
        for scope_kind, scope in scopes:

            def where(
                labels: Sequence[str], kind: str = scope_kind, value: str = scope
            ) -> np.ndarray[Any, np.dtype[np.bool_]]:
                return np.asarray([_member(kind, value, g) for g in labels], dtype=np.bool_)

            values = _scope_values(
                s,
                where(s.seg),
                where(out_seg),
                avail[where(grid_seg)],
                nis,
                where(nis_seg),
                config,
            )
            result.metrics.append(_row(name, meta, scope_kind, scope, values))
        nees_at: dict[int, float | None] = {
            int(p): v for p, v in zip(s.cov_pos, s.nees, strict=True)
        }
        for k in range(s.err.size):
            result.errors.append(
                dict(
                    estimator=name,
                    oracle=meta["oracle"],
                    time_s=float(s.ts[k]),
                    error_m=float(s.err[k]),
                    segment=s.seg[k],
                    context=context_of(s.seg[k]),
                    nees=nees_at.get(k),
                )
            )
        for kind, events in (("transition", transitions), ("dropout", list(dropouts))):
            if not events:
                continue
            rows = recovery(
                s.ts, s.err, events, config.recovery_threshold_m, config.transition_window_s
            )
            for row in rows:
                result.events.append(
                    dict(
                        estimator=name,
                        oracle=meta["oracle"],
                        event_kind=kind,
                        event=str(row["channel"]),
                        mode=str(row["mode"]),
                        onset_s=float(row["onset_s"]),
                        duration_s=float(row["duration_s"]),
                        peak_error_during_m=row["peak_error_during_m"],
                        recovery_time_s=row["recovery_time_s"],
                        pre_mean_error_m=row["pre_mean_error_m"],
                        post_mean_error_m=row["post_mean_error_m"],
                    )
                )
    det_index: dict[str, list[int]] = {}
    for k, name in enumerate(detectors.get("detector", [])):
        det_index.setdefault(name, []).append(k)
    for name in sorted(det_index):
        idx = det_index[name]
        times = np.asarray([detectors["time_s"][k] for k in idx], dtype=np.float64)
        inside = truth.inside(times)
        labels = [detectors["label"][k] for k, ok in zip(idx, inside, strict=True) if ok]
        metrics = detector_metrics(times[inside], labels, truth)
        metrics["kind"] = detectors["kind"][idx[0]]
        metrics["posterior_kind"] = detectors["posterior_kind"][idx[0]]
        metrics["outputs_outside_truth"] = int((~inside).sum())
        result.detectors[name] = metrics
    result.flags = dict(
        oracle=sorted({r["estimator"] for r in result.metrics if r["oracle"]}),
        dead_reckoning=sorted(
            {r["estimator"] for r in result.metrics if r["kind"] in DEAD_RECKONING}
        ),
        outside_truth=sorted(
            {
                r["estimator"]
                for r in result.metrics
                if r["scope_kind"] == "overall" and r["n_outside_truth"]
            }
        ),
    )
    return result
