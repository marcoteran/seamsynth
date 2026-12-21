"""Figures 3 and 6: horizontal error and filter consistency versus time (M11, §6.12).

Figure 3 — horizontal error versus time
    Input: ``error_series.parquet`` (kept by every batch ``log_level``). Small multiples,
    one panel per estimator, shared axes, truth-segment bands (from the scored outputs'
    segment labels) and event markers:

    - scripted dropouts: ``transition_events.parquet`` (``event_kind == "dropout"``),
      hatched spans; true transitions of the same table coincide with the transition bands
      and are not drawn twice;
    - door crossings: changes of the truth ``building_id`` (needs the truth log);
    - GNSS lock acquired / lost: changes of ``gnss_locked`` in the sensor bundle's
      ``synthesis_audit.parquet`` (needs the full logs).

    The caption lists which event sources were available. **Single run**: every scored
    output, with gaps (no line) where consecutive outputs are more than
    :data:`GAP_FACTOR` median output intervals apart. **Batch** (one figure per design
    point): the time axis is cut into bins of a "nice" width (1, 2, 2.5 or 5 x 10^k s) giving
    at most :data:`TARGET_BINS` bins over the union of the runs' output times, and never
    narrower than the slowest drawn series' median output interval; each run
    contributes the mean of its errors in a bin (binning, no interpolation); the line is the
    median over runs per bin and the band its percentile bootstrap CI
    (:func:`thesisim.evaluation.montecarlo.bootstrap_ci`, statistic ``median``, seeded
    stream per design point/estimator/bin); no band where fewer than 2 runs contribute.
    Segment bands and event markers of a batch are those of its first run (plan order).

Figure 6 — NEES/ANEES and NIS versus time, and a consistency summary
    Definitions are those of the M7 evaluation (``thesisim.evaluation.metrics``): the
    published position NEES has 2 degrees of freedom; a single NEES is tested against the
    two-sided chi-square(2) band at the evaluation ``confidence``; the mean of ``N`` NEES
    values (ANEES) against ``[chi2(a/2, 2N)/N, chi2(1-a/2, 2N)/N]`` (independence assumed,
    so optimistic for time-correlated errors). NIS is **not** published per update by the
    evaluation bundle (only the per-run ``nis_normalized_mean`` and ``nis_fraction_in_band``);
    the per-update values are read from the estimation bundle's ``estimator_outputs``
    ``nis`` cells exactly as the scorer parses them and shown as ``NIS_k / dof_k`` against
    the per-dof band ``[chi2(a/2, d)/d, chi2(1-a/2, d)/d]``. The NIS column is drawn only
    with the full logs (otherwise skipped with the reason in the caption).

    - ``fig06_consistency_time`` — single run: per-output NEES and per-update normalised
      NIS; batch: per bin, the pooled mean over runs and outputs (ANEES) against the N-step
      band of the pooled count, and the pooled mean normalised NIS against its band where
      all dof in the bin agree.
    - ``fig06_consistency_summary`` — per estimator, the overall-scope
      ``nees_fraction_in_band`` and ``nis_fraction_in_band`` (bars from 0, reference line at
      the confidence level) and the ANEES (log axis; single run: with its N-step band; batch:
      median over runs with a bootstrap CI). Every estimator with consistency data is
      drawn.

Time panels use the readable default subset of :mod:`thesisim.figures.results_common`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import chi2  # type: ignore[import-untyped]

from thesisim.core.errors import ConfigError
from thesisim.figures.captions import build_caption, n_statement
from thesisim.figures.registry import (
    FigureContext,
    FigureNotApplicable,
    FigureSpec,
    RenderedFigure,
    figure,
)
from thesisim.figures.results_common import (
    ErrorSeries,
    FloatArray,
    RunEvent,
    Selection,
    bin_edges,
    bin_index,
    binned_mean,
    caption_flags,
    ci_percent,
    door_crossings,
    gnss_lock_changes,
    has_artifact,
    log_scale_needed,
    nice_bin_width,
    pooled_segments,
    read_errors,
    read_scored_events,
    read_table,
    read_truth,
    segment_runs,
    select_series,
    span_text,
    wrap_label,
)
from thesisim.figures.sources import RunSource, SourceFile
from thesisim.figures.style import (
    SegmentInterval,
    add_segment_bands,
    figure_size,
    segment_label,
)

FIG3_ID = "fig03_error_time"
FIG3_TITLE = "Horizontal position error versus time with segment bands and event markers"
FIG6_ID = "fig06_consistency"
FIG6_TITLE = "Filter consistency: NEES/ANEES and normalised NIS versus time, and a summary"
TARGET_BINS = 120
"""Largest number of time bins of a batch time figure."""
GAP_FACTOR = 5.0
"""Single-run lines break where outputs are more than this many median intervals apart."""
NEES_DOF = 2
"""Degrees of freedom of the published horizontal-position NEES (M7)."""
PANEL_HEIGHT_IN = 0.82
EVENT_STYLES: Mapping[str, dict[str, Any]] = {
    "door": dict(color="#333333", linestyle="-", linewidth=0.7),
    "gnss_acquired": dict(color="#555555", linestyle="--", linewidth=0.7),
    "gnss_lost": dict(color="#555555", linestyle=":", linewidth=0.9),
}
DROPOUT_STYLE: Mapping[str, Any] = dict(
    facecolor="none", edgecolor="#777777", hatch="xx", linewidth=0.0
)
BAND_COLOR = "#BBBBBB"
ANEES_LIMITS = (1e-2, 1e4)
"""Drawn ANEES range of the summary chart; values outside are marked at the edge."""


# =========================================================================== shared
@dataclass
class _Events:
    """Event markers of one run, with what was available."""

    events: list[RunEvent] = field(default_factory=list)
    available: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    sources: list[SourceFile] = field(default_factory=list)


def _run_events(ctx: FigureContext, run: RunSource) -> _Events:
    out = _Events()
    scored, source = read_scored_events(ctx, run)
    if source is None:
        out.missing.append("transition_events.parquet (dropouts) absent")
    else:
        out.sources.append(source)
        out.events += [e for e in scored if e.kind == "dropout"]
        out.available.append(
            "scripted dropouts (transition_events.parquet; "
            f"{sum(1 for e in scored if e.kind == 'dropout')} in this run)"
        )
    if run.has_truth:
        try:
            truth, truth_source = read_truth(ctx, run)
        except ConfigError as exc:
            out.missing.append(f"door crossings (truth log unreadable: {exc})")
        else:
            out.sources.append(truth_source)
            doors = door_crossings(truth)
            out.events += doors
            out.available.append(f"door crossings (truth building id; {len(doors)})")
    else:
        out.missing.append("door crossings (needs the truth log; pruned)")
    if run.has_full_logs and has_artifact(run, "sensors", "synthesis_audit.parquet"):
        try:
            gnss, gnss_source = gnss_lock_changes(ctx, run)
        except ConfigError as exc:
            out.missing.append(f"GNSS lock changes (audit unreadable: {exc})")
        else:
            if gnss_source is not None:
                out.sources.append(gnss_source)
            out.events += gnss
            out.available.append(f"GNSS lock acquired/lost (synthesis audit; {len(gnss)})")
    else:
        out.missing.append("GNSS lock changes (needs log_level full)")
    out.events.sort(key=lambda e: (e.onset_s, e.kind, e.label))
    return out


def _draw_events(ax: Axes, events: Sequence[RunEvent]) -> None:
    for event in events:
        if event.kind == "dropout":
            ax.axvspan(
                event.onset_s,
                event.onset_s + max(event.duration_s, 0.0),
                zorder=0.5,
                **DROPOUT_STYLE,
            )
        elif event.kind == "door":
            ax.axvline(event.onset_s, zorder=1.5, **EVENT_STYLES["door"])
        elif event.kind == "gnss":
            key = "gnss_acquired" if "acquired" in event.label else "gnss_lost"
            ax.axvline(event.onset_s, zorder=1.5, **EVENT_STYLES[key])


def _event_handles(events: Sequence[RunEvent]) -> list[Any]:
    handles: list[Any] = []
    kinds = {e.kind for e in events}
    labels = {e.label for e in events}
    if "door" in kinds:
        handles.append(Line2D([], [], label="door crossing", **EVENT_STYLES["door"]))
    if any("acquired" in text for text in labels):
        handles.append(Line2D([], [], label="GNSS lock acquired", **EVENT_STYLES["gnss_acquired"]))
    if any("lost" in text for text in labels):
        handles.append(Line2D([], [], label="GNSS lock lost", **EVENT_STYLES["gnss_lost"]))
    if "dropout" in kinds:
        handles.append(Patch(label="scripted dropout", **DROPOUT_STYLE))
    return handles


def _bands(series: Mapping[str, ErrorSeries]) -> list[SegmentInterval]:
    times, labels = pooled_segments(series)
    if times.size == 0:
        return []
    return [SegmentInterval(a, b, s) for a, b, s in segment_runs(times, labels)]


LABEL_MIN_FRACTION = 0.07
"""Segment bands narrower than this fraction of the time span are not annotated."""


def draw_bands(
    ax: Axes, bands: Sequence[SegmentInterval], *, annotate: bool, alpha: float = 1.0
) -> None:
    """Segment bands; names only on bands wide enough to hold them (no overlapping text)."""
    add_segment_bands(ax, bands, annotate=False, alpha=alpha)
    if not annotate or not bands:
        return
    span = bands[-1].end_s - bands[0].start_s
    transform = ax.get_xaxis_transform()
    for band in bands:
        if span > 0 and (band.end_s - band.start_s) / span >= LABEL_MIN_FRACTION:
            ax.text(
                (band.start_s + band.end_s) / 2.0,
                0.99,
                segment_label(band.label),
                transform=transform,
                ha="center",
                va="top",
                fontsize="small",
                color="#444444",
                clip_on=True,
                zorder=1,
            )


def _with_gaps(t: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Insert NaN between outputs more than GAP_FACTOR median intervals apart."""
    if t.size < 3:
        return t, y
    dt = np.diff(t)
    positive = dt[dt > 0]
    if positive.size == 0:
        return t, y
    cut = np.flatnonzero(dt > GAP_FACTOR * float(np.median(positive)))
    if cut.size == 0:
        return t, y
    return (
        np.insert(t, cut + 1, np.nan),
        np.insert(y, cut + 1, np.nan),
    )


def _small_multiples(
    n: int, ncols: int = 1, *, extra_in: float = 0.55
) -> tuple[Figure, list[list[Axes]]]:
    height = PANEL_HEIGHT_IN * n + extra_in
    fig = Figure(figsize=figure_size("double", height_in=height))
    FigureCanvasAgg(fig)
    grid = fig.subplots(n, ncols, sharex=True, squeeze=False)
    return fig, [list(row) for row in grid]


def _panel_title(ax: Axes, text: str) -> None:
    ax.set_title(text, loc="left", fontsize="small", pad=2.0)


def _confidence(ctx: FigureContext, run: RunSource) -> tuple[float, str, SourceFile | None]:
    """Evaluation ``confidence`` of a run (fallback: the figure CI level, stated)."""
    name = "project.thesisim.yaml"
    if has_artifact(run, "evaluation", name):
        from thesisim.evaluation.runner import load_evaluation_project

        source = ctx.sources.verified(run, "evaluation", name)
        try:
            level = float(load_evaluation_project(source.path).evaluation.confidence)
        except ConfigError:
            pass
        else:
            return level, "evaluation confidence of the scored run", source
    return ctx.options.ci_level, "figure CI level (evaluation project not found)", None


# =========================================================================== figure 3
def _fig3_run(ctx: FigureContext, spec: FigureSpec) -> RenderedFigure:
    run = ctx.sources.runs[0]
    series, source = read_errors(ctx, run, [e.name for e in ctx.estimators])
    eligible = [n for n, s in series.items() if s.time.size]
    if not eligible:
        raise FigureNotApplicable("not applicable: no scored output of the selected estimators")
    sel = select_series(ctx, eligible)
    events = _run_events(ctx, run)
    bands = _bands(series)
    log = log_scale_needed([series[n].error for n in sel.drawn])
    fig, grid = _small_multiples(len(sel.drawn))
    for i, (row, name) in enumerate(zip(grid, sel.drawn, strict=True)):
        ax = row[0]
        draw_bands(ax, bands, annotate=i == 0)
        _draw_events(ax, events.events)
        style = ctx.styles[name]
        t, y = _with_gaps(series[name].time, series[name].error)
        kwargs = style.line_kwargs()
        kwargs["linewidth"] = 0.8
        ax.plot(t, y, markevery=max(1, t.size // 12), **kwargs)
        _panel_title(ax, style.label)
        _finish_error_axis(ax, log, last=i == len(sel.drawn) - 1)
    _time_legend(fig, events.events)
    n_samples = int(sum(series[n].time.size for n in sel.drawn))
    notes = _fig3_notes(sel, events, log, batch=False)
    caption = build_caption(
        label=f"Figure {spec.number}",
        title=FIG3_TITLE,
        content=(
            "Horizontal position error (m) of every scored output versus elapsed time (s) "
            "of one synthetic run, one panel per estimator (shared axes; colour, marker and "
            "line style identify the estimator); shaded bands are the truth segments "
            "(indoor A, transition, outdoor, transition, indoor B), vertical marks the "
            "available events"
        ),
        n=n_statement(1, n_samples=n_samples)
        + f" (per estimator {span_text([series[n].time.size for n in sel.drawn])})",
        ci_method=None,
        notes=notes,
        **caption_flags(ctx, sel.drawn),
    )
    meta = ctx.meta(
        spec,
        [run],
        estimators=sel.drawn,
        n_samples=n_samples,
        extra=dict(
            mode="single-run error series",
            y_scale="log" if log else "linear",
            gap_factor=GAP_FACTOR,
            events_available=events.available,
            events_missing=events.missing,
            events=[e.__dict__ for e in events.events],
            **sel.extra(),
        ),
    )
    return RenderedFigure(FIG3_ID, fig, [source, *events.sources], meta, caption)


def _finish_error_axis(ax: Axes, log: bool, *, last: bool) -> None:
    if log:
        _log_axis(ax)
    else:
        ax.set_ylim(bottom=0.0)
    ax.set_ylabel("Error (m)")
    if last:
        ax.set_xlabel("Elapsed time (s)")


def _time_legend(fig: Figure, events: Sequence[RunEvent], extra: Sequence[Any] = ()) -> None:
    handles = [*extra, *_event_handles(events)]
    if handles:
        fig.legend(handles=handles, loc="outside lower center", ncols=min(4, len(handles)))


def _fig3_notes(sel: Selection, events: _Events, log: bool, *, batch: bool) -> list[str]:
    notes: list[str] = []
    if sel.note():
        notes.append(str(sel.note()))
    notes.append(
        "Logarithmic error axis (the drawn errors span more than two decades)"
        if log
        else "Linear error axis from 0 m"
    )
    if not batch:
        notes.append(
            f"Lines break where consecutive outputs are more than {GAP_FACTOR:g} median "
            "output intervals apart (no output, not zero error)"
        )
    if events.available:
        notes.append("Events drawn: " + "; ".join(events.available))
    if events.missing:
        notes.append("Events not available: " + "; ".join(events.missing))
    notes.append("True transitions are the transition bands and are not marked again")
    return notes


@dataclass(frozen=True)
class BinnedRuns:
    """Per-run binned values of one estimator.

    Attributes:
        edges: Bin edges [s].
        values: ``(n_runs, n_bins)`` per-run bin means (NaN where a run has no output).
    """

    edges: FloatArray
    values: FloatArray

    @property
    def centers(self) -> FloatArray:
        """Bin centres [s]."""
        return 0.5 * (self.edges[:-1] + self.edges[1:])

    @property
    def runs_per_bin(self) -> np.ndarray[Any, np.dtype[np.int64]]:
        """Runs contributing to each bin."""
        return np.sum(np.isfinite(self.values), axis=0).astype(np.int64)


def binned_runs(
    times: Sequence[FloatArray], values: Sequence[FloatArray], edges: FloatArray
) -> BinnedRuns:
    """Stack the per-run bin means of several runs on common ``edges``."""
    rows = [binned_mean(t, v, edges) for t, v in zip(times, values, strict=True)]
    stacked = np.vstack(rows) if rows else np.zeros((0, edges.size - 1))
    return BinnedRuns(edges, stacked)


def median_band(
    ctx: FigureContext, binned: BinnedRuns, identity: Sequence[object]
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Median over runs per bin and its bootstrap CI (NaN band below 2 runs)."""
    from thesisim.evaluation.montecarlo import bootstrap_ci

    n_bins = binned.values.shape[1]
    median = np.full(n_bins, np.nan)
    low = np.full(n_bins, np.nan)
    high = np.full(n_bins, np.nan)
    for j in range(n_bins):
        column = binned.values[:, j]
        column = column[np.isfinite(column)]
        if column.size == 0:
            continue
        median[j] = float(np.median(column))
        if column.size < 2:
            continue
        if float(column.min()) == float(column.max()):
            low[j] = high[j] = float(column[0])
            continue
        ci = bootstrap_ci(
            column.tolist(),
            statistic="median",
            level=ctx.options.ci_level,
            n_resamples=ctx.options.n_resamples,
            seed=ctx.stream_seed(*identity, j),
        )
        low[j], high[j] = ci.lower, ci.upper
    return median, low, high


def _batch_edges(loaded: Sequence[Mapping[str, ErrorSeries]], names: Sequence[str]) -> FloatArray:
    """Common bins: at most TARGET_BINS, and never narrower than the slowest drawn series'
    median output interval (so a bin normally holds an output of every run)."""
    times = [s[n].time for s in loaded for n in names if n in s and s[n].time.size]
    t_min = min(float(t.min()) for t in times)
    t_max = max(float(t.max()) for t in times)
    intervals = [
        float(np.median(np.diff(t)[np.diff(t) > 0])) for t in times if (np.diff(t) > 0).any()
    ]
    width = max(
        nice_bin_width(t_max - t_min, TARGET_BINS),
        nice_bin_width(max(intervals), 1) if intervals else 0.0,
    )
    return bin_edges(math.floor(t_min / width) * width, t_max, width)


def _log_axis(ax: Axes) -> None:
    """Log y axis with decade labels only (no minor tick labels)."""
    from matplotlib.ticker import LogLocator, NullFormatter

    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _fig3_batch(ctx: FigureContext, spec: FigureSpec, dp: int) -> RenderedFigure | None:
    point = next(p for p in ctx.sources.design_points if p.index == dp)
    runs = ctx.sources.runs_of(dp)
    names = [e.name for e in ctx.estimators]
    loaded: list[dict[str, ErrorSeries]] = []
    sources: list[SourceFile] = []
    for run in runs:
        series, source = read_errors(ctx, run, names)
        loaded.append(series)
        sources.append(source)
    eligible = [n for n in names if any(n in s and s[n].time.size for s in loaded)]
    if not eligible:
        return None
    sel = select_series(ctx, eligible)
    edges = _batch_edges(loaded, sel.drawn)
    events = _run_events(ctx, runs[0])
    bands = _bands(loaded[0])
    fig, grid = _small_multiples(len(sel.drawn))
    drawn_values: list[FloatArray] = []
    runs_per_bin: list[int] = []
    curves: dict[str, BinnedRuns] = {}
    for name in sel.drawn:
        have = [s[name] for s in loaded if name in s and s[name].time.size]
        curves[name] = binned_runs([h.time for h in have], [h.error for h in have], edges)
        drawn_values.append(curves[name].values)
    log = log_scale_needed(drawn_values)
    for i, (row, name) in enumerate(zip(grid, sel.drawn, strict=True)):
        ax = row[0]
        draw_bands(ax, bands, annotate=i == 0)
        _draw_events(ax, events.events)
        style = ctx.styles[name]
        binned = curves[name]
        median, low, high = median_band(ctx, binned, (FIG3_ID, dp, name))
        ax.fill_between(binned.centers, low, high, **style.band_kwargs())
        kwargs = style.line_kwargs()
        kwargs["linewidth"] = 0.8
        ax.plot(binned.centers, median, markevery=max(1, median.size // 12), **kwargs)
        runs_per_bin += binned.runs_per_bin[binned.runs_per_bin > 0].tolist()
        _panel_title(ax, style.label)
        _finish_error_axis(ax, log, last=i == len(sel.drawn) - 1)
    _time_legend(fig, events.events)
    sources += events.sources
    sources.append(ctx.sources.batch_file("batch_index.json"))
    width = float(edges[1] - edges[0])
    level = ci_percent(ctx.options.ci_level)
    ci_method = (
        f"Shaded bands: {level} percentile bootstrap confidence intervals of the median over "
        "runs per time bin (thesisim.evaluation.montecarlo.bootstrap_ci, statistic median, "
        f"{ctx.options.n_resamples} resamples, seeded streams); pointwise, not simultaneous; "
        "absent where fewer than 2 runs contribute"
    )
    n_samples = int(sum(s[n].time.size for s in loaded for n in sel.drawn if n in s))
    notes = [
        f"Time bins of {width:g} s from {edges[0]:g} s (at most {TARGET_BINS} bins, never "
        "narrower than the slowest drawn series' median output interval); each run contributes the mean of its "
        "scored errors in a bin (binning, no interpolation); the line is the median over runs",
        "Segment bands and event markers are those of the first run of the design point "
        f"({runs[0].run_id})",
        *_fig3_notes(sel, events, log, batch=True),
    ]
    caption = build_caption(
        label=f"Figure {spec.number} ({point.label()})",
        title=FIG3_TITLE,
        content=(
            "Monte Carlo median of the horizontal position error (m) versus elapsed time "
            "(s) over the runs of one design point, one panel per estimator (shared axes; "
            "colour, marker and line style identify the estimator); shaded vertical bands "
            "are the truth segments, vertical marks the available events"
        ),
        n=n_statement(len(runs), n_samples=n_samples) + f"; runs per bin {span_text(runs_per_bin)}",
        ci_method=ci_method,
        notes=notes,
        **caption_flags(ctx, sel.drawn),
    )
    meta = ctx.meta(
        spec,
        runs,
        estimators=sel.drawn,
        n_samples=n_samples,
        ci_method=ci_method,
        extra=dict(
            mode="batch Monte Carlo median versus time",
            design_point=dp,
            levels=dict(point.levels),
            bin_width_s=width,
            n_bins=int(edges.size - 1),
            time_grid="fixed-width bins; per-run bin mean; median over runs",
            ci_level=ctx.options.ci_level,
            n_resamples=ctx.options.n_resamples,
            bootstrap_master_seed=ctx.master_seed,
            bootstrap_stream="RandomStreams(master).seed('figures/<sha256 of [figure, dp, "
            "estimator, bin]>')",
            y_scale="log" if log else "linear",
            representative_run=runs[0].run_id,
            events_available=events.available,
            events_missing=events.missing,
            **sel.extra(),
        ),
    )
    return RenderedFigure(f"{FIG3_ID}_dp{dp:03d}", fig, sources, meta, caption)


@figure(
    id=FIG3_ID,
    number=3,
    title=FIG3_TITLE,
    applies_to="both",
    description="Horizontal error vs time per estimator with segment bands and event markers; "
    "batch: Monte Carlo median + bootstrap CI per time bin, one figure per design point",
)
def build_error_time(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 3 (see module docstring)."""
    if not ctx.estimators:
        raise FigureNotApplicable("not applicable: no estimator selected")
    if not ctx.sources.is_batch:
        return [_fig3_run(ctx, spec)]
    out = [_fig3_batch(ctx, spec, p.index) for p in ctx.sources.design_points]
    return [f for f in out if f is not None]


# =========================================================================== figure 6
@dataclass(frozen=True)
class NisSeries:
    """Per-update NIS of one estimator in one run.

    Attributes:
        time: Update times [s].
        value: NIS per update (finite only).
        dof: Degrees of freedom per update.
    """

    time: FloatArray
    value: FloatArray
    dof: np.ndarray[Any, np.dtype[np.int64]]

    @property
    def normalized(self) -> FloatArray:
        """``NIS_k / dof_k``."""
        return self.value / self.dof


def read_nis(
    ctx: FigureContext, run: RunSource, names: Sequence[str]
) -> tuple[dict[str, NisSeries], SourceFile]:
    """Per-update NIS of ``estimator_outputs.parquet`` (``[channel, nis, dof]`` cells).

    Parsed like ``thesisim.evaluation.scorer._nis``: every attempted update with a finite
    NIS and ``dof > 0`` is kept (the scorer counts non-finite ones as invalid).
    """
    data, source = read_table(
        ctx, run, "estimation", "estimator_outputs.parquet", ("estimator", "time_s", "nis")
    )
    wanted = set(names)
    rows: dict[str, list[tuple[float, float, int]]] = {}
    for name, t, cell in zip(data["estimator"], data["time_s"], data["nis"], strict=True):
        if name not in wanted or not cell:
            continue
        for _channel, value, dof in json.loads(cell):
            if value is None or dof is None or int(dof) <= 0 or not math.isfinite(float(value)):
                continue
            rows.setdefault(str(name), []).append((float(t), float(value), int(dof)))
    out: dict[str, NisSeries] = {}
    for name in sorted(rows):
        items = sorted(rows[name])
        out[name] = NisSeries(
            time=np.asarray([r[0] for r in items], dtype=np.float64),
            value=np.asarray([r[1] for r in items], dtype=np.float64),
            dof=np.asarray([r[2] for r in items], dtype=np.int64),
        )
    return out, source


def nees_step_band(confidence: float, dof: int = NEES_DOF) -> tuple[float, float]:
    """Two-sided chi-square band of one NEES/NIS value with ``dof`` degrees of freedom."""
    alpha = 1.0 - confidence
    return float(chi2.ppf(alpha / 2.0, dof)), float(chi2.ppf(1.0 - alpha / 2.0, dof))


def anees_band(confidence: float, n: int, dof: int = NEES_DOF) -> tuple[float, float]:
    """M7 band of the mean of ``n`` NEES values: ``[chi2(a/2, d n)/n, chi2(1-a/2, d n)/n]``."""
    alpha = 1.0 - confidence
    return (
        float(chi2.ppf(alpha / 2.0, dof * n) / n),
        float(chi2.ppf(1.0 - alpha / 2.0, dof * n) / n),
    )


def _consistency_axis(ax: Axes, ylabel: str, last: bool) -> None:
    _log_axis(ax)
    ax.set_ylabel(ylabel)
    if last:
        ax.set_xlabel("Elapsed time (s)")


def _nis_run_panel(ax: Axes, nis: NisSeries | None, confidence: float, style: Any) -> list[int]:
    if nis is None or nis.time.size == 0:
        ax.text(0.5, 0.5, "no NIS published", transform=ax.transAxes, ha="center", va="center")
        ax.set_yticks([])
        return []
    dofs = sorted({int(d) for d in nis.dof})
    for k, dof in enumerate(dofs[:3]):
        low, high = nees_step_band(confidence, dof)
        for value in (low / dof, high / dof):
            ax.axhline(value, color="#777777", linestyle=(":", "--", "-.")[k], linewidth=0.6)
    kwargs = style.line_kwargs()
    kwargs.update(linestyle="none", markersize=1.6)
    ax.plot(nis.time, nis.normalized, **kwargs)
    return dofs


def _fig6_time_run(
    ctx: FigureContext,
    spec: FigureSpec,
    run: RunSource,
    series: Mapping[str, ErrorSeries],
    sources: list[SourceFile],
    confidence: float,
    confidence_note: str,
) -> RenderedFigure:
    eligible = [n for n, s in series.items() if np.isfinite(s.nees).any()]
    if not eligible:
        raise FigureNotApplicable("not applicable: no estimator publishes a position NEES")
    sel = select_series(ctx, eligible)
    nis_reason = None
    nis: dict[str, NisSeries] = {}
    if run.has_full_logs and has_artifact(run, "estimation", "estimator_outputs.parquet"):
        try:
            nis, nis_source = read_nis(ctx, run, sel.drawn)
        except ConfigError as exc:
            nis_reason = f"NIS column skipped: the estimation log is unreadable ({exc})"
        else:
            sources = [*sources, nis_source]
    else:
        nis_reason = (
            "NIS column skipped: per-update NIS is not published by the evaluation bundle and "
            "the estimation log is not available (needs log_level full)"
        )
    ncols = 1 if nis_reason else 2
    fig, grid = _small_multiples(len(sel.drawn), ncols)
    low, high = nees_step_band(confidence)
    bands = _bands(series)
    dof_seen: set[int] = set()
    for i, (row, name) in enumerate(zip(grid, sel.drawn, strict=True)):
        last = i == len(sel.drawn) - 1
        style = ctx.styles[name]
        ax = row[0]
        draw_bands(ax, bands, annotate=i == 0, alpha=0.6)
        ax.axhspan(low, high, color=BAND_COLOR, alpha=0.35, linewidth=0.0, zorder=0.6)
        ax.axhline(NEES_DOF, color="#555555", linewidth=0.5, zorder=0.7)
        s = series[name]
        finite = np.isfinite(s.nees) & (s.nees > 0)
        kwargs = style.line_kwargs()
        kwargs.update(linestyle="none", markersize=1.6)
        ax.plot(s.time[finite], s.nees[finite], **kwargs)
        _panel_title(ax, f"{style.label}: NEES")
        _consistency_axis(ax, "NEES (-)", last)
        if ncols == 2:
            ax2 = row[1]
            draw_bands(ax2, bands, annotate=i == 0, alpha=0.6)
            dof_seen |= set(_nis_run_panel(ax2, nis.get(name), confidence, style))
            _panel_title(ax2, f"{style.label}: NIS / dof")
            if nis.get(name) is not None:
                _consistency_axis(ax2, "NIS / dof (-)", last)
            elif last:
                ax2.set_xlabel("Elapsed time (s)")
    level = ci_percent(confidence)
    handles = [
        Patch(color=BAND_COLOR, alpha=0.35, label=f"{level} χ²(2) band of one NEES"),
        Line2D([], [], color="#555555", linewidth=0.5, label="E[NEES] = 2"),
    ]
    if ncols == 2:
        handles += [
            Line2D(
                [],
                [],
                color="#777777",
                linestyle=(":", "--", "-.")[k],
                linewidth=0.6,
                label=f"{level} band of NIS/dof, dof = {d}",
            )
            for k, d in enumerate(sorted(dof_seen)[:3])
        ]
    fig.legend(handles=handles, loc="outside lower center", ncols=min(3, len(handles)))
    notes = [
        f"Confidence {level} ({confidence_note}); log scale; NEES is the 2-dof "
        "horizontal-position NEES of error_series.parquet",
    ]
    if nis_reason:
        notes.append(nis_reason)
    else:
        notes.append(
            "NIS / dof per attempted update read from estimator_outputs.parquet (the "
            "evaluation bundle publishes NIS only as per-run summaries); horizontal lines "
            "are the per-dof band edges chi2(a/2, d)/d and chi2(1-a/2, d)/d"
        )
        if len(dof_seen) > 3:
            notes.append(f"Only the first three of {len(dof_seen)} dof bands are drawn")
    if sel.note():
        notes.append(str(sel.note()))
    n_samples = int(sum(np.isfinite(series[n].nees).sum() for n in sel.drawn))
    caption = build_caption(
        label=f"Figure {spec.number}",
        title="Filter consistency versus time: NEES and normalised NIS",
        content=(
            "Per-output horizontal-position NEES (left) and per-update NIS divided by its "
            "degrees of freedom (right) versus elapsed time (s) of one synthetic run, one row "
            "per estimator, with the chi-square acceptance bands; shaded vertical bands are "
            "the truth segments"
        ),
        n=n_statement(1, n_samples=n_samples, sample_unit="NEES values"),
        ci_method=None,
        notes=notes,
        **caption_flags(ctx, sel.drawn),
    )
    meta = ctx.meta(
        spec,
        [run],
        estimators=sel.drawn,
        n_samples=n_samples,
        extra=dict(
            mode="single-run NEES/NIS versus time",
            confidence=confidence,
            confidence_source=confidence_note,
            nees_dof=NEES_DOF,
            nees_step_band=[low, high],
            nis_panel=nis_reason is None,
            nis_skip_reason=nis_reason,
            nis_dofs=sorted(dof_seen),
            **sel.extra(),
        ),
    )
    return RenderedFigure(f"{FIG6_ID}_time", fig, sources, meta, caption)


def _pooled_bins(
    times: Sequence[FloatArray], values: Sequence[FloatArray], edges: FloatArray
) -> tuple[FloatArray, np.ndarray[Any, np.dtype[np.int64]]]:
    """Pooled mean and count of finite values per bin over several runs."""
    n_bins = edges.size - 1
    sums = np.zeros(n_bins)
    counts = np.zeros(n_bins, dtype=np.int64)
    for t, v in zip(times, values, strict=True):
        keep = np.isfinite(v)
        idx = bin_index(t[keep], edges)
        sums += np.bincount(idx, weights=v[keep], minlength=n_bins)
        counts += np.bincount(idx, minlength=n_bins)
    mean = np.full(n_bins, np.nan)
    np.divide(sums, counts, out=mean, where=counts > 0)
    return mean, counts


def _fig6_time_batch(
    ctx: FigureContext,
    spec: FigureSpec,
    dp: int,
    loaded: Sequence[Mapping[str, ErrorSeries]],
    sources: list[SourceFile],
    confidence: float,
    confidence_note: str,
) -> RenderedFigure | None:
    point = next(p for p in ctx.sources.design_points if p.index == dp)
    runs = ctx.sources.runs_of(dp)
    names = sorted({n for s in loaded for n, e in s.items() if np.isfinite(e.nees).any()})
    if not names:
        return None
    sel = select_series(ctx, names)
    edges = _batch_edges(loaded, sel.drawn)
    centers = 0.5 * (edges[:-1] + edges[1:])
    full = all(r.has_full_logs for r in runs)
    nis_runs: list[dict[str, NisSeries]] = []
    nis_reason = None
    if full:
        try:
            for run in runs:
                values, source = read_nis(ctx, run, sel.drawn)
                nis_runs.append(values)
                sources = [*sources, source]
        except ConfigError as exc:
            full, nis_runs = False, []
            nis_reason = f"NIS column skipped: an estimation log is unreadable ({exc})"
    else:
        nis_reason = (
            "NIS column skipped: per-update NIS is not published by the evaluation bundle and "
            "the estimation logs were pruned (needs log_level full)"
        )
    ncols = 2 if full else 1
    fig, grid = _small_multiples(len(sel.drawn), ncols)
    bands = _bands(loaded[0])
    pooled_counts: list[int] = []
    for i, (row, name) in enumerate(zip(grid, sel.drawn, strict=True)):
        last = i == len(sel.drawn) - 1
        style = ctx.styles[name]
        have = [s[name] for s in loaded if name in s]
        mean, counts = _pooled_bins([h.time for h in have], [h.nees for h in have], edges)
        ok = counts > 0
        pooled_counts += counts[ok].tolist()
        lows = np.full(mean.size, np.nan)
        highs = np.full(mean.size, np.nan)
        for j in np.flatnonzero(ok):
            lows[j], highs[j] = anees_band(confidence, int(counts[j]))
        ax = row[0]
        draw_bands(ax, bands, annotate=i == 0, alpha=0.6)
        ax.fill_between(
            centers,
            lows,
            highs,
            step="mid",
            color=BAND_COLOR,
            alpha=0.45,
            linewidth=0.0,
            zorder=0.6,
        )
        ax.axhline(NEES_DOF, color="#555555", linewidth=0.5, zorder=0.7)
        kwargs = style.line_kwargs()
        kwargs["linewidth"] = 0.8
        ax.plot(
            centers, np.where(mean > 0, mean, np.nan), markevery=max(1, mean.size // 12), **kwargs
        )
        _panel_title(ax, f"{style.label}: ANEES per bin")
        _consistency_axis(ax, "ANEES (-)", last)
        if ncols == 2:
            ax2 = row[1]
            draw_bands(ax2, bands, annotate=i == 0, alpha=0.6)
            parts = [r[name] for r in nis_runs if name in r]
            _panel_title(ax2, f"{style.label}: mean NIS / dof per bin")
            if not parts:
                ax2.text(
                    0.5, 0.5, "no NIS published", transform=ax2.transAxes, ha="center", va="center"
                )
                ax2.set_yticks([])
                if last:
                    ax2.set_xlabel("Elapsed time (s)")
                continue
            nmean, ncount = _pooled_bins(
                [p.time for p in parts], [p.normalized for p in parts], edges
            )
            nlow = np.full(nmean.size, np.nan)
            nhigh = np.full(nmean.size, np.nan)
            for j in np.flatnonzero(ncount > 0):
                dofs = {int(d) for p in parts for d in p.dof[bin_index(p.time, edges) == j]}
                if len(dofs) == 1:
                    d = dofs.pop()
                    k = int(ncount[j])
                    lo, hi = anees_band(confidence, k, d)
                    nlow[j], nhigh[j] = lo / d, hi / d
            ax2.fill_between(
                centers,
                nlow,
                nhigh,
                step="mid",
                color=BAND_COLOR,
                alpha=0.45,
                linewidth=0.0,
                zorder=0.6,
            )
            ax2.axhline(1.0, color="#555555", linewidth=0.5, zorder=0.7)
            ax2.plot(
                centers,
                np.where(nmean > 0, nmean, np.nan),
                markevery=max(1, nmean.size // 12),
                **kwargs,
            )
            _consistency_axis(ax2, "NIS / dof (-)", last)
    level = ci_percent(confidence)
    handles = [
        Patch(color=BAND_COLOR, alpha=0.45, label=f"{level} χ² band of the pooled mean"),
        Line2D([], [], color="#555555", linewidth=0.5, label="expected value (2; NIS/dof 1)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2)
    width = float(edges[1] - edges[0])
    notes = [
        f"Confidence {level} ({confidence_note}); log scale",
        f"Time bins of {width:g} s; ANEES per bin is the mean of the K NEES values of all runs "
        "in the bin, against the M7 band [chi2(a/2, 2K)/K, chi2(1-a/2, 2K)/K] (independence "
        "assumed, so optimistic)",
        "Segment bands are those of the first run of the design point",
    ]
    if nis_reason:
        notes.append(nis_reason)
    else:
        notes.append(
            "NIS / dof per bin is the mean of NIS_k/dof_k over all runs and updates in the bin "
            "(read from estimator_outputs.parquet); its band [chi2(a/2, dK)/(dK), "
            "chi2(1-a/2, dK)/(dK)] is drawn only where every update in the bin has the same "
            "dof d"
        )
    if sel.note():
        notes.append(str(sel.note()))
    caption = build_caption(
        label=f"Figure {spec.number} ({point.label()})",
        title="Filter consistency versus time over Monte Carlo runs: ANEES and normalised NIS",
        content=(
            "Per time bin, the average horizontal-position NEES over the runs of one design "
            "point (left) and the average normalised NIS (right) versus elapsed time (s), one "
            "row per estimator, with chi-square acceptance bands"
        ),
        n=n_statement(len(runs), n_samples=int(sum(pooled_counts)), sample_unit="NEES values")
        + f"; NEES values per bin {span_text(pooled_counts)}",
        ci_method=None,
        notes=notes,
        **caption_flags(ctx, sel.drawn),
    )
    meta = ctx.meta(
        spec,
        runs,
        estimators=sel.drawn,
        n_samples=int(sum(pooled_counts)),
        extra=dict(
            mode="batch ANEES/NIS versus time",
            design_point=dp,
            levels=dict(point.levels),
            bin_width_s=width,
            confidence=confidence,
            confidence_source=confidence_note,
            nis_panel=nis_reason is None,
            nis_skip_reason=nis_reason,
            **sel.extra(),
        ),
    )
    return RenderedFigure(f"{FIG6_ID}_time_dp{dp:03d}", fig, sources, meta, caption)


# --------------------------------------------------------------------------- summary chart
SUMMARY_COLUMNS = (
    "estimator",
    "scope_kind",
    "nees_steps",
    "anees",
    "anees_band_low",
    "anees_band_high",
    "nees_fraction_in_band",
    "nis_updates",
    "nis_fraction_in_band",
)


def _summary_rows(
    ctx: FigureContext, runs: Sequence[RunSource]
) -> tuple[dict[str, list[dict[str, Any]]], list[SourceFile]]:
    wanted = {e.name for e in ctx.estimators}
    per: dict[str, list[dict[str, Any]]] = {}
    sources: list[SourceFile] = []
    for run in runs:
        data, source = read_table(ctx, run, "evaluation", "run_metrics.parquet", SUMMARY_COLUMNS)
        sources.append(source)
        for i, name in enumerate(data["estimator"]):
            if data["scope_kind"][i] != "overall" or name not in wanted:
                continue
            per.setdefault(str(name), []).append({c: data[c][i] for c in SUMMARY_COLUMNS})
    return per, sources


def _finite_values(rows: Sequence[Mapping[str, Any]], column: str) -> list[float]:
    return [
        float(r[column]) for r in rows if r[column] is not None and math.isfinite(float(r[column]))
    ]


def _fig6_summary(
    ctx: FigureContext,
    spec: FigureSpec,
    runs: Sequence[RunSource],
    label: str,
    figure_id: str,
    confidence: float,
    confidence_note: str,
    extra_sources: Sequence[SourceFile],
) -> RenderedFigure | None:
    from thesisim.evaluation.montecarlo import bootstrap_ci

    per, sources = _summary_rows(ctx, runs)
    names = [
        n
        for n in sorted(per)
        if _finite_values(per[n], "nees_fraction_in_band")
        or _finite_values(per[n], "nis_fraction_in_band")
    ]
    if not names:
        return None
    multi = len(runs) >= 2
    rows_in = max(len(names), 3)
    fig = Figure(figsize=figure_size("double", height_in=0.2 * rows_in + 1.3))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3, sharey=True)
    y = np.arange(len(names))[::-1].astype(np.float64)
    columns = (
        ("nees_fraction_in_band", "NEES in band (fraction)"),
        ("nis_fraction_in_band", "NIS in band (fraction)"),
    )
    level = ci_percent(ctx.options.ci_level)
    for ax, (column, title) in zip(axes[:2], columns, strict=True):
        for yi, name in zip(y, names, strict=True):
            values = _finite_values(per[name], column)
            if not values:
                ax.text(0.01, yi, "n/a", va="center", fontsize="small", color="#777777")
                continue
            style = ctx.styles[name]
            mean = float(np.mean(values))
            patch = style.patch_kwargs()
            patch.pop("label", None)
            ax.barh(yi, mean, height=0.7, linewidth=0.5, **patch)
            if multi and len(values) >= 2 and min(values) != max(values):
                ci = bootstrap_ci(
                    values,
                    statistic="mean",
                    level=ctx.options.ci_level,
                    n_resamples=ctx.options.n_resamples,
                    seed=ctx.stream_seed(FIG6_ID, "summary", label, column, name),
                )
                ax.errorbar(
                    mean,
                    yi,
                    xerr=[[mean - ci.lower], [ci.upper - mean]],
                    fmt="none",
                    ecolor="#000000",
                    elinewidth=0.7,
                    capsize=1.5,
                )
        ax.axvline(confidence, color="#555555", linestyle="--", linewidth=0.7)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel(title)
    ax3 = axes[2]
    clipped: list[str] = []
    for yi, name in zip(y, names, strict=True):
        values = [v for v in _finite_values(per[name], "anees") if v > 0]
        if not values:
            ax3.text(
                0.02,
                yi,
                "n/a",
                va="center",
                fontsize="small",
                color="#777777",
                transform=ax3.get_yaxis_transform(),
            )
            continue
        style = ctx.styles[name]
        if multi:
            center = float(np.median(values))
            if len(values) >= 2 and min(values) != max(values):
                ci = bootstrap_ci(
                    values,
                    statistic="median",
                    level=ctx.options.ci_level,
                    n_resamples=ctx.options.n_resamples,
                    seed=ctx.stream_seed(FIG6_ID, "summary", label, "anees", name),
                )
                ax3.hlines(
                    yi,
                    *np.clip([ci.lower, ci.upper], *ANEES_LIMITS),
                    color="#000000",
                    linewidth=0.7,
                )
        else:
            row = per[name][0]
            center = values[0]
            if row["anees_band_low"] is not None and row["anees_band_high"] is not None:
                lo, hi = float(row["anees_band_low"]), float(row["anees_band_high"])
                ax3.hlines(
                    yi, *np.clip([lo, hi], *ANEES_LIMITS), color=BAND_COLOR, linewidth=3.5, zorder=1
                )
        shown = float(np.clip(center, *ANEES_LIMITS))
        if shown != center:
            clipped.append(f"{name} ({center:.3g})")
            ax3.annotate(
                f"{center:.2g}",
                (shown, yi),
                xytext=(-3, 3),
                textcoords="offset points",
                ha="right",
                fontsize=5.5,
                color="#333333",
            )
        ax3.plot(
            shown,
            yi,
            linestyle="none",
            marker=(">" if center > shown else "<") if shown != center else style.marker,
            color=style.color,
            markeredgecolor=style.edgecolor,
            zorder=3,
        )
    ax3.axvline(NEES_DOF, color="#555555", linestyle="--", linewidth=0.7)
    ax3.set_xscale("log")
    ax3.set_xlim(ANEES_LIMITS[0] / 1.5, ANEES_LIMITS[1] * 1.5)
    ax3.set_xlabel("ANEES (-)")
    axes[0].set_yticks(y, [wrap_label(ctx.styles[n].label) for n in names])
    axes[0].tick_params(axis="y", labelsize=6.5)
    for ax in axes:
        ax.grid(axis="y", visible=False)
    sources += list(extra_sources)
    if ctx.sources.is_batch:
        sources.append(ctx.sources.batch_file("batch_index.json"))
    if multi:
        ci_method = (
            f"Fraction bars: mean over runs with {level} percentile bootstrap CI "
            f"(statistic mean); ANEES: median over runs with {level} percentile bootstrap CI "
            f"(statistic median); thesisim.evaluation.montecarlo.bootstrap_ci, "
            f"{ctx.options.n_resamples} resamples, seeded streams; no interval when the runs "
            "agree or fewer than 2 have a value"
        )
    else:
        ci_method = None
    notes = [
        f"Dashed lines: the nominal fraction {confidence:g} ({confidence_note}) and the "
        "expected ANEES 2; overall scope of run_metrics.parquet (M7 definitions)",
        "Bars start at 0; 'n/a' where the estimator publishes no NEES or NIS",
    ]
    if clipped:
        notes.append(
            f"ANEES axis limited to {ANEES_LIMITS[0]:g}–{ANEES_LIMITS[1]:g}; values outside are "
            "drawn at the edge as arrows with their value: " + ", ".join(clipped)
        )
    if not multi:
        notes.append(
            "Grey bar behind each ANEES marker: its N-step chi-square acceptance band (not a "
            "confidence interval)"
        )
    caption = build_caption(
        label=label,
        title="Consistency summary per estimator",
        content=(
            "Fraction of NEES values inside the per-step chi-square(2) band, fraction of NIS "
            "values inside their per-update chi-square(dof) band, and the ANEES (log axis), "
            "one row per estimator with consistency data"
        ),
        n=n_statement(len(runs)) + f"; {len(names)} estimators",
        ci_method=ci_method,
        notes=notes,
        **caption_flags(ctx, names),
    )
    meta = ctx.meta(
        spec,
        runs,
        estimators=names,
        ci_method=ci_method,
        extra=dict(
            mode="consistency summary bar chart",
            confidence=confidence,
            confidence_source=confidence_note,
            columns=[c for c, _ in columns] + ["anees"],
        ),
    )
    return RenderedFigure(figure_id, fig, sources, meta, caption)


@figure(
    id=FIG6_ID,
    number=6,
    title=FIG6_TITLE,
    applies_to="both",
    description="NEES/ANEES and NIS/dof vs time with chi-square bands (NIS needs full logs) "
    "and a consistency summary bar chart",
)
def build_consistency(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 6 (see module docstring)."""
    if not ctx.estimators:
        raise FigureNotApplicable("not applicable: no estimator selected")
    names = [e.name for e in ctx.estimators]
    out: list[RenderedFigure] = []
    if not ctx.sources.is_batch:
        run = ctx.sources.runs[0]
        confidence, note, conf_source = _confidence(ctx, run)
        series, source = read_errors(ctx, run, names)
        extra = [conf_source] if conf_source is not None else []
        out.append(_fig6_time_run(ctx, spec, run, series, [source, *extra], confidence, note))
        summary = _fig6_summary(
            ctx,
            spec,
            [run],
            f"Figure {spec.number}",
            f"{FIG6_ID}_summary",
            confidence,
            note,
            extra,
        )
        if summary is not None:
            out.append(summary)
        return out
    for point in ctx.sources.design_points:
        runs = ctx.sources.runs_of(point.index)
        confidence, note, conf_source = _confidence(ctx, runs[0])
        extra = [conf_source] if conf_source is not None else []
        loaded: list[dict[str, ErrorSeries]] = []
        sources: list[SourceFile] = []
        for run in runs:
            series, source = read_errors(ctx, run, names)
            loaded.append(series)
            sources.append(source)
        sources.append(ctx.sources.batch_file("batch_index.json"))
        rendered = _fig6_time_batch(
            ctx, spec, point.index, loaded, [*sources, *extra], confidence, note
        )
        if rendered is not None:
            out.append(rendered)
        summary = _fig6_summary(
            ctx,
            spec,
            runs,
            f"Figure {spec.number} ({point.label()})",
            f"{FIG6_ID}_summary_dp{point.index:03d}",
            confidence,
            note,
            extra,
        )
        if summary is not None:
            out.append(summary)
    if not out:
        raise FigureNotApplicable("not applicable: no estimator publishes NEES or NIS")
    return out
