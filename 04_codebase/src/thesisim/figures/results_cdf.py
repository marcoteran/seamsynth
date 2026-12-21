"""Figure 2: empirical CDF of the horizontal error per estimator, overall and per segment.

Input: ``error_series.parquet`` of each run's evaluation bundle (the scored horizontal
error of every output, its truth segment), verified against the bundle manifest. It is
kept by every batch ``log_level``, so the figure applies to single runs and to batches.

- **Single run**: one ECDF per estimator, ``F(x) = #{e_i <= x} / n`` over the run's scored
  outputs; no interval (one run). Curves with more than :data:`MAX_STEP_POINTS` outputs are
  drawn through every k-th order statistic (vertical error <= 1/:data:`MAX_STEP_POINTS`),
  which the sidecar and caption state.
- **Batch** (one figure per design point): the *run-averaged ECDF*. Every run's ECDF is
  evaluated on a common :data:`GRID_POINTS`-point grid and averaged with equal weight per
  run (the run is the independent unit, so long runs do not dominate); the shaded band is
  the pointwise percentile bootstrap CI of that mean over runs, computed with
  :func:`thesisim.evaluation.montecarlo.bootstrap_ci` (statistic ``mean``) from a seeded
  stream per (design point, panel, estimator, grid point). Bands are pointwise, not
  simultaneous; no band is drawn below 2 runs.

Panels: ``overall`` then each truth segment in order of first appearance in time. One
x scale for all panels: logarithmic when the drawn errors span more than two decades
(max / 5th percentile > 100), else linear from 0 m. Dotted reference lines at F = 0.5,
0.75 (the P75 used by IPIN competitions) and 0.95. Oracle arms are drawn only if selected.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from thesisim.figures.captions import build_caption, n_statement
from thesisim.figures.registry import (
    FigureContext,
    FigureNotApplicable,
    FigureSpec,
    RenderedFigure,
    figure,
)
from thesisim.figures.sources import RunSource, SourceFile
from thesisim.figures.style import PRESETS, LegendShape, figure_size, legend_shape, segment_label

FIGURE_ID = "fig02_ecdf"
NUMBER = 2
TITLE = "Empirical CDF of the horizontal position error per estimator, overall and per segment"
OVERALL = "overall"
GRID_POINTS = 80
"""Grid size of the run-averaged batch ECDF."""
MAX_STEP_POINTS = 1_000
"""Largest number of order statistics drawn per single-run curve."""
LOG_SPAN = 100.0
"""Errors spanning more than this ratio (max / P5) get a logarithmic x axis."""
REFERENCE_LEVELS = (0.5, 0.75, 0.95)
ERROR_COLUMNS = ("estimator", "time_s", "error_m", "segment")


@dataclass(frozen=True)
class _RunErrors:
    """Finite errors of one run per (panel, estimator), plus bookkeeping."""

    by_panel: Mapping[str, Mapping[str, np.ndarray]]
    first_time: Mapping[str, float]
    n_outputs: int
    n_nonfinite: int
    source: SourceFile


def _load(ctx: FigureContext, run: RunSource, names: set[str]) -> _RunErrors:
    table, source = ctx.sources.read_parquet(
        run, "evaluation", "error_series.parquet", ERROR_COLUMNS
    )
    estimator = np.asarray(table.column("estimator").to_pylist(), dtype=object)
    segment = np.asarray(table.column("segment").to_pylist(), dtype=object)
    time_s = table.column("time_s").to_numpy(zero_copy_only=False).astype(np.float64)
    error = table.column("error_m").to_numpy(zero_copy_only=False).astype(np.float64)
    keep = np.isin(estimator, sorted(names))
    finite = np.isfinite(error)
    n_nonfinite = int(np.count_nonzero(keep & ~finite))
    keep &= finite
    by_panel: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    first: dict[str, float] = {}
    for name in sorted(set(estimator[keep].tolist())):
        rows = keep & (estimator == name)
        by_panel[OVERALL][name] = np.sort(error[rows])
        for seg in sorted(set(segment[rows].tolist()) - {None}):
            sel = rows & (segment == seg)
            by_panel[str(seg)][name] = np.sort(error[sel])
            t0 = float(np.min(time_s[sel]))
            first[str(seg)] = min(first.get(str(seg), t0), t0)
    return _RunErrors(by_panel, first, int(np.count_nonzero(keep)), n_nonfinite, source)


def _panels(runs: Sequence[_RunErrors]) -> list[str]:
    first: dict[str, float] = {}
    for r in runs:
        for seg, t0 in r.first_time.items():
            first[seg] = min(first.get(seg, t0), t0)
    return [OVERALL, *sorted(first, key=lambda s: (first[s], s))]


def _log_scale(values: np.ndarray) -> bool:
    positive = values[values > 0]
    if positive.size < 2:
        return False
    return float(np.max(positive)) / float(np.percentile(positive, 5)) > LOG_SPAN


def _ecdf_steps(sorted_errors: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Step vertices of an ECDF, decimated to at most MAX_STEP_POINTS order statistics."""
    n = sorted_errors.size
    y = np.arange(1, n + 1, dtype=np.float64) / n
    decimated = n > MAX_STEP_POINTS
    if decimated:
        idx = np.unique(np.linspace(0, n - 1, MAX_STEP_POINTS).round().astype(np.int64))
        x, y = sorted_errors[idx], y[idx]
    else:
        x = sorted_errors
    return np.concatenate(([x[0]], x)), np.concatenate(([0.0], y)), decimated


def _layout(
    ctx: FigureContext, n_panels: int, labels: Sequence[str]
) -> tuple[Figure, list[Axes], LegendShape]:
    ncols = 1 if n_panels == 1 else min(3, n_panels)
    nrows = math.ceil(n_panels / ncols)
    width: Literal["single", "double"] = "single" if ncols == 1 else "double"
    w, _ = figure_size(width)
    shape = legend_shape(labels, w, font_pt=float(PRESETS[ctx.preset]["legend.fontsize"]))
    height = 1.75 * nrows + shape.height_in + 0.25
    fig = Figure(figsize=figure_size(width, height_in=height))
    FigureCanvasAgg(fig)
    axes = fig.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False).ravel().tolist()
    for extra in axes[n_panels:]:
        extra.set_visible(False)
    return fig, axes[:n_panels], shape


def _decorate(ax: Axes, title: str, log: bool, xmax: float, xmin: float) -> None:
    for level in REFERENCE_LEVELS:
        ax.axhline(level, color="#777777", linestyle=":", linewidth=0.6, zorder=1)
    ax.set_title(title)
    ax.set_ylim(0.0, 1.0)
    if log:
        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
    else:
        ax.set_xlim(0.0, xmax * 1.02 if xmax > 0 else 1.0)


def _panel_title(panel: str) -> str:
    return "Overall" if panel == OVERALL else f"Segment: {segment_label(panel)}"


def _finish(
    fig: Figure,
    axes: Sequence[Axes],
    legend_labels: Sequence[str],
    legend: LegendShape,
    handles: Mapping[str, Line2D],
) -> None:
    ncols = 1 if len(axes) == 1 else min(3, len(axes))
    for i, ax in enumerate(axes):
        if i % ncols == 0:
            ax.set_ylabel("Empirical CDF (fraction)")
        else:
            ax.tick_params(labelleft=False)
        if i + ncols >= len(axes):  # lowest visible panel of its column
            ax.set_xlabel("Horizontal error (m)")
            ax.tick_params(labelbottom=True)
        else:
            ax.tick_params(labelbottom=False)
    wrapped = dict(zip(legend_labels, legend.labels, strict=True))
    fig.legend(
        list(handles.values()),
        [wrapped[str(h.get_label())] for h in handles.values()],
        loc="outside lower center",
        ncols=legend.ncols,
        handlelength=2.6,
        columnspacing=1.2,
    )


def _scale(values: list[np.ndarray]) -> tuple[bool, float, float]:
    pooled = np.concatenate(values) if values else np.zeros(1)
    log = _log_scale(pooled)
    positive = pooled[pooled > 0]
    xmin = float(np.min(positive)) if positive.size else 1e-3
    return log, float(np.max(pooled)), xmin


def _common_notes(
    ctx: FigureContext, drawn: Sequence[str], missing: Sequence[str], nonfinite: int, log: bool
) -> list[str]:
    notes = [
        "Panel 'Overall' uses every scored output; each other panel restricts to one truth "
        "segment, in order of first appearance",
        "Dotted reference lines at F = 0.5, 0.75 (P75) and 0.95",
        "Logarithmic error axis (the drawn errors span more than two decades)"
        if log
        else "Linear error axis from 0 m",
    ]
    if missing:
        notes.append("No scored output, so no curve: " + ", ".join(missing))
    if nonfinite:
        notes.append(f"{nonfinite} non-finite error value(s) excluded")
    return notes


def _run_figure(ctx: FigureContext, spec: FigureSpec) -> RenderedFigure:
    run = ctx.sources.runs[0]
    chosen = [e.name for e in ctx.estimators]
    data = _load(ctx, run, set(chosen))
    panels = _panels([data])
    drawn = [n for n in chosen if n in data.by_panel.get(OVERALL, {})]
    if not drawn:
        raise FigureNotApplicable("not applicable: no scored output of the selected estimators")
    log, xmax, xmin = _scale([data.by_panel[OVERALL][n] for n in drawn])
    labels = [ctx.styles[n].label for n in drawn]
    fig, axes, legend = _layout(ctx, len(panels), labels)
    handles: dict[str, Line2D] = {}
    decimated = False
    for ax, panel in zip(axes, panels, strict=True):
        for i, name in enumerate(drawn):
            values = data.by_panel.get(panel, {}).get(name)
            if values is None or values.size == 0:
                continue
            x, y, cut = _ecdf_steps(values)
            decimated |= cut
            style = ctx.styles[name]
            (line,) = ax.plot(
                x,
                y,
                drawstyle="steps-post",
                markevery=(0.03 + 0.12 * (i % 7) / 7, 0.12),
                **style.line_kwargs(),
            )
            handles.setdefault(name, line)
        _decorate(ax, _panel_title(panel), log, xmax, xmin)
    _finish(fig, axes, labels, legend, handles)
    counts = [data.by_panel[OVERALL][n].size for n in drawn]
    notes = _common_notes(ctx, drawn, [n for n in chosen if n not in drawn], data.n_nonfinite, log)
    if decimated:
        notes.append(
            f"Curves with more than {MAX_STEP_POINTS} outputs are drawn through "
            f"{MAX_STEP_POINTS} evenly spaced order statistics (vertical resolution "
            f"{1 / MAX_STEP_POINTS:g})"
        )
    info = {e.name: e for e in ctx.sources.estimators}
    caption = build_caption(
        label=f"Figure {NUMBER}",
        title=TITLE,
        content=(
            "Empirical cumulative distribution function F(x) of the horizontal position "
            "error x (m) of every scored output of one synthetic run, one step curve per "
            "estimator (colour, marker and line style identify the estimator)"
        ),
        n=n_statement(1, n_samples=int(sum(counts))) + f" (per estimator {_span(counts)})",
        ci_method=None,
        oracle_shown=any(info[n].oracle for n in drawn),
        oracle_available=ctx.oracle_available,
        dummy_shown=any(info[n].dummy for n in drawn),
        probe_shown=any(info[n].probe for n in drawn),
        notes=notes,
    )
    meta = ctx.meta(
        spec,
        [run],
        estimators=drawn,
        n_samples=int(sum(counts)),
        extra=dict(
            mode="single-run ECDF",
            panels=panels,
            x_scale="log" if log else "linear",
            max_step_points=MAX_STEP_POINTS,
            decimated=decimated,
            reference_levels=list(REFERENCE_LEVELS),
            nonfinite_excluded=data.n_nonfinite,
        ),
    )
    return RenderedFigure(FIGURE_ID, fig, [data.source], meta, caption)


def _span(values: Sequence[int]) -> str:
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}–{high}"


def _grid(log: bool, xmin: float, xmax: float) -> np.ndarray:
    if log:
        return np.geomspace(xmin, xmax, GRID_POINTS)
    return np.linspace(0.0, xmax if xmax > 0 else 1.0, GRID_POINTS)


def _batch_figure(ctx: FigureContext, spec: FigureSpec, dp_index: int) -> RenderedFigure | None:
    from thesisim.evaluation.montecarlo import bootstrap_ci

    point = next(p for p in ctx.sources.design_points if p.index == dp_index)
    runs = ctx.sources.runs_of(dp_index)
    chosen = [e.name for e in ctx.estimators]
    loaded = [_load(ctx, run, set(chosen)) for run in runs]
    panels = _panels(loaded)
    drawn = [n for n in chosen if any(n in r.by_panel.get(OVERALL, {}) for r in loaded)]
    if not drawn:
        return None
    log, xmax, xmin = _scale(
        [r.by_panel[OVERALL][n] for r in loaded for n in drawn if n in r.by_panel[OVERALL]]
    )
    grid = _grid(log, xmin, xmax)
    labels = [ctx.styles[n].label for n in drawn]
    fig, axes, legend = _layout(ctx, len(panels), labels)
    handles: dict[str, Line2D] = {}
    runs_per_curve: list[int] = []
    for ax, panel in zip(axes, panels, strict=True):
        for i, name in enumerate(drawn):
            per_run = [
                r.by_panel[panel][name]
                for r in loaded
                if name in r.by_panel.get(panel, {}) and r.by_panel[panel][name].size
            ]
            if not per_run:
                continue
            curves = np.vstack([np.searchsorted(v, grid, side="right") / v.size for v in per_run])
            mean = curves.mean(axis=0)
            runs_per_curve.append(len(per_run))
            style = ctx.styles[name]
            if len(per_run) >= 2:
                low, high = np.empty_like(mean), np.empty_like(mean)
                for j in range(grid.size):
                    column = curves[:, j]
                    if float(column.min()) == float(column.max()):
                        low[j] = high[j] = float(column[0])  # bootstrap of a constant
                        continue
                    ci = bootstrap_ci(
                        column.tolist(),
                        statistic="mean",
                        level=ctx.options.ci_level,
                        n_resamples=ctx.options.n_resamples,
                        seed=ctx.stream_seed(FIGURE_ID, dp_index, panel, name, j),
                    )
                    low[j], high[j] = ci.lower, ci.upper
                ax.fill_between(grid, low, high, **style.band_kwargs())
            (line,) = ax.plot(
                grid, mean, markevery=(0.03 + 0.12 * (i % 7) / 7, 0.12), **style.line_kwargs()
            )
            handles.setdefault(name, line)
        _decorate(ax, _panel_title(panel), log, xmax, xmin)
    _finish(fig, axes, labels, legend, handles)
    n_samples = sum(r.n_outputs for r in loaded)
    nonfinite = sum(r.n_nonfinite for r in loaded)
    level = f"{100 * ctx.options.ci_level:g} %"
    ci_method = (
        f"Shaded bands: pointwise {level} percentile bootstrap confidence intervals of the "
        "run-averaged ECDF over runs (thesisim.evaluation.montecarlo.bootstrap_ci, "
        f"statistic mean, {ctx.options.n_resamples} resamples, seeded streams); bands are "
        "pointwise, not simultaneous, and absent where fewer than 2 runs contribute"
    )
    info = {e.name: e for e in ctx.sources.estimators}
    notes = _common_notes(ctx, drawn, [n for n in chosen if n not in drawn], nonfinite, log)
    caption = build_caption(
        label=f"Figure {NUMBER} ({point.label()})",
        title=TITLE,
        content=(
            "Run-averaged empirical CDF of the horizontal position error x (m): each run's "
            "ECDF over its scored outputs, averaged over the runs of one design point with "
            f"equal weight per run, on a grid of {GRID_POINTS} error values; one curve per "
            "estimator (colour, marker and line style identify the estimator)"
        ),
        n=n_statement(len(runs), n_samples=n_samples) + f"; runs per curve {_span(runs_per_curve)}",
        ci_method=ci_method,
        oracle_shown=any(info[n].oracle for n in drawn),
        oracle_available=ctx.oracle_available,
        dummy_shown=any(info[n].dummy for n in drawn),
        probe_shown=any(info[n].probe for n in drawn),
        notes=notes,
    )
    sources: list[SourceFile] = [r.source for r in loaded]
    sources.append(ctx.sources.batch_file("batch_index.json"))
    meta = ctx.meta(
        spec,
        runs,
        estimators=drawn,
        n_samples=n_samples,
        ci_method=ci_method,
        extra=dict(
            mode="batch run-averaged ECDF",
            design_point=dp_index,
            levels=dict(point.levels),
            panels=panels,
            x_scale="log" if log else "linear",
            grid_points=GRID_POINTS,
            ci_level=ctx.options.ci_level,
            n_resamples=ctx.options.n_resamples,
            bootstrap_master_seed=ctx.master_seed,
            bootstrap_stream="RandomStreams(master).seed('figures/<sha256 of [figure, dp, "
            "panel, estimator, grid index]>')",
            reference_levels=list(REFERENCE_LEVELS),
            nonfinite_excluded=nonfinite,
        ),
    )
    return RenderedFigure(f"{FIGURE_ID}_dp{dp_index:03d}", fig, sources, meta, caption)


@figure(
    id=FIGURE_ID,
    number=NUMBER,
    title=TITLE,
    applies_to="both",
    description="ECDF of horizontal error per estimator (overall + per segment); batch: "
    "run-averaged ECDF with pointwise bootstrap CI bands, one figure per design point",
)
def build_ecdf(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 2 (see module docstring)."""
    if not ctx.estimators:
        raise FigureNotApplicable("not applicable: no estimator selected")
    if not ctx.sources.is_batch:
        return [_run_figure(ctx, spec)]
    out = [_batch_figure(ctx, spec, p.index) for p in ctx.sources.design_points]
    return [f for f in out if f is not None]
