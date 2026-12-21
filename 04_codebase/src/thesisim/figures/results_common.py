"""Shared readers and helpers of the result figures 1 and 3–7 (M11; S6 consumer; no Qt).

Everything here reads published, manifest-verified bundles through
:class:`~thesisim.figures.sources.FigureSources` and returns plain NumPy arrays plus the
:class:`~thesisim.figures.sources.SourceFile` records for the provenance sidecar. Truth is
read only by figures (S5/S6); nothing here feeds S4.

Readable default subset
-----------------------
The default roster has about 28 estimator layers; a line or map panel with all of them is
unreadable. When the user gave no ``--estimators`` filter and more than
:data:`MAX_LINE_SERIES` series are eligible, :func:`select_series` keeps **one estimator per
layer group** of REQ-GUI-026 (``thesisim.render.scene.categorize``: raw sensors, ML models,
dead reckoning, Kalman family, particle, federated & MFKF, factor graph, oracle), the first
by name in each group, after dropping representation-probe rows. The rule is a fixed,
ranking-free function of the names; the caption and the sidecar list every omitted series
and say how to choose others (``thesisim figures --estimators NAME,...``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from thesisim.core.errors import ConfigError
from thesisim.figures.registry import FigureContext
from thesisim.figures.sources import RunSource, SourceFile

FloatArray = NDArray[np.float64]
MAX_LINE_SERIES = 7
"""Largest number of series a line/map figure draws without an explicit estimator filter."""
ERROR_COLUMNS = ("estimator", "time_s", "error_m", "segment", "nees")
EVENTS_FILE = "transition_events.parquet"


# --------------------------------------------------------------------------- selection
@dataclass(frozen=True)
class Selection:
    """Series a figure draws and why.

    Attributes:
        drawn: Estimator names drawn, in canonical (sorted) order.
        omitted: Eligible names not drawn because of the readable default subset.
        default_subset: The one-per-layer-group rule was applied.
        user_filter: The user selected the estimators (``--estimators``).
    """

    drawn: tuple[str, ...]
    omitted: tuple[str, ...]
    default_subset: bool
    user_filter: bool

    def note(self) -> str | None:
        """Caption sentence describing the subset (``None`` when every series is drawn)."""
        if not self.default_subset:
            return None
        return (
            f"Readable default subset: {len(self.drawn)} of "
            f"{len(self.drawn) + len(self.omitted)} eligible series, one per layer group "
            "(first by name; probe rows dropped); not drawn: "
            + ", ".join(self.omitted)
            + "; choose others with --estimators"
        )

    def extra(self) -> dict[str, Any]:
        """Sidecar record of the selection."""
        return dict(
            series_rule=(
                "user --estimators filter"
                if self.user_filter
                else "one per REQ-GUI-026 layer group, first by name, probe rows dropped"
                if self.default_subset
                else "all eligible series"
            ),
            series_omitted=list(self.omitted),
        )


def select_series(
    ctx: FigureContext,
    eligible: Iterable[str],
    *,
    max_series: int = MAX_LINE_SERIES,
) -> Selection:
    """Choose the series of a line/map figure (see the module docstring).

    Args:
        ctx: Figure context (``ctx.estimators`` already applies oracle and name filters).
        eligible: Names that have data for the figure (any order).
        max_series: Largest number drawn without a user filter.
    """
    from thesisim.render.scene import categorize

    names = sorted(set(eligible))
    if ctx.options.estimators is not None or len(names) <= max_series:
        return Selection(tuple(names), (), False, ctx.options.estimators is not None)
    info = {e.name: e for e in ctx.sources.estimators}
    groups: dict[str, str] = {}
    for name in names:
        estimator = info.get(name)
        if estimator is not None and estimator.probe:
            continue
        group = categorize(name, bool(estimator.oracle) if estimator is not None else False)
        groups.setdefault(group, name)
    drawn = tuple(sorted(groups.values()))
    return Selection(drawn, tuple(n for n in names if n not in drawn), True, False)


def caption_flags(ctx: FigureContext, drawn: Sequence[str]) -> dict[str, bool]:
    """``oracle_shown``/``oracle_available``/``dummy_shown``/``probe_shown`` caption flags."""
    info = {e.name: e for e in ctx.sources.estimators}
    return dict(
        oracle_shown=any(n in info and info[n].oracle for n in drawn),
        oracle_available=ctx.oracle_available,
        dummy_shown=any(n in info and info[n].dummy for n in drawn),
        probe_shown=any(n in info and info[n].probe for n in drawn),
    )


def span_text(values: Sequence[int]) -> str:
    """``"3"`` or ``"2–5"`` for a list of counts."""
    if not values:
        return "0"
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}–{high}"


LABEL_WRAP = 34
"""Estimator labels on a category axis are wrapped at this many characters."""


def wrap_label(label: str, width: int = LABEL_WRAP) -> str:
    """Wrap a long estimator label at spaces (text kept, line breaks added; words unbroken)."""
    import textwrap

    return textwrap.fill(label, width, break_on_hyphens=False, break_long_words=False)


def ci_percent(level: float) -> str:
    """``0.95`` -> ``"95 %"``."""
    return f"{100 * level:g} %"


# --------------------------------------------------------------------------- reading
def has_artifact(run: RunSource, stage: str, name: str) -> bool:
    """Whether ``run``'s ``stage`` bundle lists ``name`` in its manifest and it is on disk."""
    bundle = run.bundles.get(stage)
    if bundle is None:
        return False
    try:
        manifest = json.loads((bundle / "run_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    hashes = manifest.get("artifact_hashes") if isinstance(manifest, dict) else None
    return isinstance(hashes, dict) and name in hashes and (bundle / name).is_file()


def read_table(
    ctx: FigureContext,
    run: RunSource,
    stage: str,
    name: str,
    columns: Sequence[str] | None = None,
) -> tuple[dict[str, list[Any]], SourceFile]:
    """A verified Parquet artifact as ``{column: values}``.

    Raises:
        ConfigError: missing, hash-mismatched or unreadable artifact (recorded as failed).
    """
    try:
        table, source = ctx.sources.read_parquet(run, stage, name, columns)
    except ConfigError:
        raise
    except Exception as exc:  # pyarrow raises its own exception types on corrupt files
        raise ConfigError(f"Run {run.run_id}: {stage}/{name} is unreadable ({exc})") from exc
    data: dict[str, list[Any]] = table.to_pydict()
    return data, source


@dataclass(frozen=True)
class ErrorSeries:
    """Scored horizontal errors of one estimator in one run (time-sorted).

    Attributes:
        time: Output times [s, elapsed].
        error: Horizontal position error [m].
        segment: Truth segment label per output.
        nees: Horizontal-position NEES (2 dof) per output, NaN where undefined.
    """

    time: FloatArray
    error: FloatArray
    segment: tuple[str, ...]
    nees: FloatArray


def read_errors(
    ctx: FigureContext, run: RunSource, names: Iterable[str] | None = None
) -> tuple[dict[str, ErrorSeries], SourceFile]:
    """``error_series.parquet`` of a run grouped per estimator (finite errors only)."""
    data, source = read_table(ctx, run, "evaluation", "error_series.parquet", ERROR_COLUMNS)
    wanted = set(names) if names is not None else None
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(data["estimator"]):
        if wanted is None or name in wanted:
            groups.setdefault(str(name), []).append(i)
    out: dict[str, ErrorSeries] = {}
    for name in sorted(groups):
        rows = [i for i in groups[name] if _finite(data["error_m"][i])]
        rows.sort(key=lambda i: (float(data["time_s"][i]), i))
        out[name] = ErrorSeries(
            time=np.asarray([data["time_s"][i] for i in rows], dtype=np.float64),
            error=np.asarray([data["error_m"][i] for i in rows], dtype=np.float64),
            segment=tuple(str(data["segment"][i]) for i in rows),
            nees=np.asarray(
                [data["nees"][i] if _finite(data["nees"][i]) else np.nan for i in rows],
                dtype=np.float64,
            ),
        )
    return out, source


def _finite(value: Any) -> bool:
    return value is not None and math.isfinite(float(value))


@dataclass(frozen=True)
class TruthData:
    """Ground-truth body track of one run (truth rate, time-sorted).

    Attributes:
        time: Truth times [s, elapsed].
        xy: Horizontal ENU body position [m], shape ``(n, 2)``.
        segment: Truth segment label per sample.
        building: Building id per sample (``None`` outdoors).
    """

    time: FloatArray
    xy: FloatArray
    segment: tuple[str, ...]
    building: tuple[str | None, ...]

    def position(self, t: FloatArray) -> FloatArray:
        """Linearly interpolated truth position at times ``t`` [s] -> ``(len(t), 2)`` m."""
        return np.column_stack(
            [np.interp(t, self.time, self.xy[:, 0]), np.interp(t, self.time, self.xy[:, 1])]
        )


def read_truth(ctx: FigureContext, run: RunSource) -> tuple[TruthData, SourceFile]:
    """The truth log of a run's sensor bundle.

    Raises:
        ConfigError: missing or unreadable truth log.
    """
    data, source = read_table(
        ctx,
        run,
        "sensors",
        "truth_log.parquet",
        ("time_s", "body_position_enu_m", "segment_label", "building_id"),
    )
    order = sorted(range(len(data["time_s"])), key=lambda i: float(data["time_s"][i]))
    xy = np.asarray(
        [
            (float(p[0]), float(p[1])) if p is not None and len(p) >= 2 else (np.nan, np.nan)
            for p in (data["body_position_enu_m"][i] for i in order)
        ],
        dtype=np.float64,
    ).reshape(-1, 2)
    if len(order) < 2:
        raise ConfigError(f"Run {run.run_id}: the truth log has fewer than two samples")
    return (
        TruthData(
            time=np.asarray([data["time_s"][i] for i in order], dtype=np.float64),
            xy=xy,
            segment=tuple(str(data["segment_label"][i]) for i in order),
            building=tuple(
                None if data["building_id"][i] is None else str(data["building_id"][i])
                for i in order
            ),
        ),
        source,
    )


@dataclass(frozen=True)
class RunEvent:
    """One marked event on a time axis.

    Attributes:
        kind: ``transition``, ``dropout``, ``door`` or ``gnss``.
        label: Short display text, e.g. ``"dropout ble"`` or ``"GNSS lock acquired"``.
        onset_s: Onset [s, elapsed].
        duration_s: Duration [s] (0 for instantaneous events).
    """

    kind: str
    label: str
    onset_s: float
    duration_s: float


def read_scored_events(
    ctx: FigureContext, run: RunSource
) -> tuple[list[RunEvent], SourceFile | None]:
    """Distinct true transitions and scripted dropouts of ``transition_events.parquet``.

    Returns ``([], None)`` when the evaluation bundle has no event table.
    """
    if not has_artifact(run, "evaluation", EVENTS_FILE):
        return [], None
    data, source = read_table(
        ctx, run, "evaluation", EVENTS_FILE, ("event_kind", "event", "onset_s", "duration_s")
    )
    seen = {
        (
            str(data["event_kind"][i]),
            str(data["event"][i]),
            float(data["onset_s"][i]),
            float(data["duration_s"][i] or 0.0),
        )
        for i in range(len(data["event_kind"]))
    }
    events = [
        RunEvent(kind, f"{kind} {event}" if kind == "dropout" else event, onset, duration)
        for kind, event, onset, duration in sorted(seen, key=lambda e: (e[2], e[0], e[1]))
    ]
    return events, source


def door_crossings(truth: TruthData) -> list[RunEvent]:
    """Times where the truth building id changes (door crossings between indoor and street)."""
    out: list[RunEvent] = []
    for k in range(1, len(truth.building)):
        before, after = truth.building[k - 1], truth.building[k]
        if before != after:
            text = (
                f"exit {before}"
                if after is None
                else f"enter {after}"
                if before is None
                else f"{before} -> {after}"
            )
            out.append(RunEvent("door", f"door: {text}", float(truth.time[k]), 0.0))
    return out


def gnss_lock_changes(
    ctx: FigureContext, run: RunSource
) -> tuple[list[RunEvent], SourceFile | None]:
    """GNSS lock acquisition/loss times from the sensor bundle's ``synthesis_audit.parquet``.

    The audit records, per GNSS acquisition, whether the synthetic receiver was locked
    (``gnss_locked``); each change of that flag is one event. Returns ``([], None)`` when
    the audit is absent (pruned or no GNSS sensor).
    """
    name = "synthesis_audit.parquet"
    if not has_artifact(run, "sensors", name):
        return [], None
    data, source = read_table(
        ctx, run, "sensors", name, ("sensor", "acquisition_time_s", "gnss_locked")
    )
    rows = sorted(
        (float(data["acquisition_time_s"][i]), bool(data["gnss_locked"][i]))
        for i in range(len(data["sensor"]))
        if data["gnss_locked"][i] is not None and str(data["sensor"][i]).startswith("gnss")
    )
    events: list[RunEvent] = []
    for (_, before), (t, after) in zip(rows, rows[1:], strict=False):
        if before != after:
            events.append(
                RunEvent("gnss", "GNSS lock acquired" if after else "GNSS lock lost", t, 0.0)
            )
    return events, source


# --------------------------------------------------------------------------- time grids
def nice_bin_width(span_s: float, target_bins: int) -> float:
    """Bin width [s] from {1, 2, 2.5, 5} x 10^k giving at most ``target_bins`` bins."""
    if not span_s > 0:
        return 1.0
    raw = span_s / max(target_bins, 1)
    exponent = math.floor(math.log10(raw))
    for mantissa in (1.0, 2.0, 2.5, 5.0, 10.0):
        width = mantissa * 10.0**exponent
        if width >= raw:
            return float(width)
    return float(10.0 ** (exponent + 1))


def bin_edges(t_min: float, t_max: float, width: float) -> FloatArray:
    """Edges ``t_min + k*width`` covering ``[t_min, t_max]`` (the last bin is closed)."""
    n = max(1, math.ceil((t_max - t_min) / width - 1e-9))
    return t_min + width * np.arange(n + 1, dtype=np.float64)


def bin_index(t: FloatArray, edges: FloatArray) -> NDArray[np.int64]:
    """Bin of every time (``[e_k, e_k+1)``; the last bin also holds its right edge)."""
    idx = np.searchsorted(edges, t, side="right") - 1
    return np.clip(idx, 0, edges.size - 2).astype(np.int64)


def binned_mean(t: FloatArray, values: FloatArray, edges: FloatArray) -> FloatArray:
    """Mean of the finite ``values`` in each bin; NaN for empty bins."""
    keep = np.isfinite(values)
    idx = bin_index(t[keep], edges)
    sums = np.bincount(idx, weights=values[keep], minlength=edges.size - 1)
    counts = np.bincount(idx, minlength=edges.size - 1)
    out = np.full(edges.size - 1, np.nan)
    np.divide(sums, counts, out=out, where=counts > 0)
    return out


def log_scale_needed(values: Iterable[FloatArray], span: float = 100.0) -> bool:
    """Whether positive values span more than ``span`` (max / 5th percentile)."""
    arrays = [np.asarray(v, dtype=np.float64).ravel() for v in values]
    pooled = np.concatenate(arrays) if arrays else np.zeros(0)
    positive = pooled[np.isfinite(pooled) & (pooled > 0)]
    if positive.size < 2:
        return False
    return float(np.max(positive)) / float(np.percentile(positive, 5)) > span


def segment_runs(times: FloatArray, labels: Sequence[str]) -> list[tuple[float, float, str]]:
    """Contiguous ``(start, end, label)`` runs of time-sorted labelled samples."""
    out: list[tuple[float, float, str]] = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            end = float(times[i]) if i < len(labels) else float(times[i - 1])
            out.append((float(times[start]), end, labels[start]))
            start = i
    return out


def pooled_segments(series: Mapping[str, ErrorSeries]) -> tuple[FloatArray, tuple[str, ...]]:
    """Time-sorted (time, segment) samples of every scored output (segment bands w/o truth)."""
    pairs = sorted(
        {(float(t), s) for e in series.values() for t, s in zip(e.time, e.segment, strict=True)}
    )
    return (
        np.asarray([p[0] for p in pairs], dtype=np.float64),
        tuple(p[1] for p in pairs),
    )
