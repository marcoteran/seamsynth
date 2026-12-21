"""Figures 8 and 20: sensitivity of a batch metric to its swept factors (M11, REQ-FIG-018).

Both figures read the batch's M10 aggregate ``aggregate/summary_ci.csv`` (the overall-scope
rows of :func:`thesisim.evaluation.montecarlo.aggregate_runs`: mean over runs and the
percentile bootstrap CI of that mean) and the factor/design-point table of
``batch_index.json``. No interval is recomputed here: every plotted mean and bound is the
aggregate's number, copied from the CSV.

- **Figure 8, sensitivity curves** (``fig08_sensitivity_<factor>_<metric>``): for each
  swept factor, the metric versus the factor's levels on its **baseline slice**: the design
  points where every *other* factor is at its baseline level (``baseline`` of the sweep
  factor, or its first level). In a one-at-a-time design that is the baseline point plus
  the points that vary only this factor; in a full factorial it is the one-dimensional
  slice through the other factors' baselines (no averaging over the other factors, so no
  new statistic is formed). A factor whose slice has fewer than two levels with completed
  runs is skipped and named in the caption of the others (or the figure skip reason).
  Numeric levels are drawn on a numeric axis with shaded CI bands (logarithmic when all
  levels are positive and span more than :data:`LOG_LEVEL_SPAN`); boolean/text levels are
  categories with CI error bars.
- **Figure 20, two-factor sensitivity heatmap** (literature-check adoption, error over two
  swept parameters; ``fig20_heatmap_<metric>``): only for a **full-factorial** batch with
  exactly two factors of two or more levels; one panel per estimator, cells = mean over
  runs of the metric at each level combination, one shared sequential colour scale
  (viridis) per figure, empty cells (no completed run) in grey. Otherwise skipped with a
  reason.

Metrics: :data:`SENSITIVITY_METRICS` (RMSE and P75 of the horizontal error, overall scope).
Series: the readable default subset of
:func:`thesisim.figures.results_common.select_series` (one estimator per layer group when
more than seven are eligible and no ``--estimators`` filter is given); the caption and
sidecar list every omitted series. Oracle arms are drawn only if selected (REQ-EST-056).

The shared batch readers (:func:`read_summary`, :func:`batch_factors`,
:func:`factor_slice`) are also used by figures 16 and 19.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from thesisim.figures.captions import build_caption, n_statement
from thesisim.figures.registry import (
    FigureContext,
    FigureNotApplicable,
    FigureSpec,
    RenderedFigure,
    figure,
)
from thesisim.figures.results_common import caption_flags, select_series, span_text
from thesisim.figures.sources import FigureSources, RunSource, SourceFile
from thesisim.figures.style import IEEE_DOUBLE_IN, TOL_BAD, figure_size

SUMMARY_FILE = "summary_ci.csv"
OVERALL = "overall"
SENSITIVITY_METRICS: tuple[str, ...] = ("rmse_m", "p75_m")
"""Metrics of figures 8 and 20 (overall scope of ``summary_ci.csv``)."""
METRIC_SHORT: Mapping[str, str] = {"rmse_m": "rmse", "p75_m": "p75"}
METRIC_AXIS: Mapping[str, str] = {
    "rmse_m": "RMSE of horizontal error (m)",
    "p75_m": "P75 of horizontal error (m)",
}
LOG_LEVEL_SPAN = 20.0
"""Positive numeric levels spanning more than this ratio get a logarithmic factor axis."""
ANNOTATE_MAX_LEVELS = 6
"""Heatmap cells are annotated with their value when both factors have at most this many."""
ALIAS_UNITS: Mapping[str, str] = {
    "ble_beacons": "BLE beacons per building",
    "wifi_access_points": "Wi-Fi APs per building",
    "placement_strategy": "placement strategy",
    "canyon_sigma_scale": "dimensionless",
    "canyon_length_m": "m",
    "rain": "on/off",
    "walking_speed_mps": "m/s",
    "carrying_mode": "initial carrying mode",
    "dummy_error_scale": "error multiplier, dimensionless",
    "particle_count": "particles per filter",
    "policy_detector": "context detector",
    "dropout_duration_s": "s",
}
"""Axis unit of each sweep alias, from the alias descriptions of ``thesisim.batch.sweep``."""

SummaryKey = tuple[int, str, str]
"""``(design_point, estimator, metric)`` of an overall-scope ``summary_ci.csv`` row."""


# --------------------------------------------------------------------------- readers
def to_float(text: str | None) -> float | None:
    """A CSV cell as a finite float (``""``, ``None``, NaN and inf give ``None``)."""
    if text is None or text == "":
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def read_summary(
    sources: FigureSources, scope_kind: str = OVERALL
) -> tuple[dict[SummaryKey, dict[str, str]], SourceFile]:
    """Rows of the aggregate's ``summary_ci.csv`` for one scope kind, keyed by
    ``(design_point, estimator, metric)``; values stay the CSV's strings.

    Raises:
        ConfigError: no aggregate, or the file fails its manifest check.
    """
    source = sources.aggregate_file(SUMMARY_FILE)
    with source.path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    table: dict[SummaryKey, dict[str, str]] = {}
    for row in rows:
        if row["scope_kind"] != scope_kind:
            continue
        table[(int(row["design_point"]), row["estimator"], row["metric"])] = row
    return table, source


@dataclass(frozen=True)
class FactorInfo:
    """One swept factor of a batch (from ``batch_index.json``).

    Attributes:
        name: Factor name.
        levels: Levels in sweep order.
        baseline: One-at-a-time baseline level (declared, else the first level).
        alias: Sweep alias name, if the factor uses one.
        address: ``target:path`` of a path factor, else ``None``.
    """

    name: str
    levels: tuple[Any, ...]
    baseline: Any
    alias: str | None = None
    address: str | None = None

    @property
    def numeric(self) -> bool:
        """Every level is an int or float (booleans are categories)."""
        return all(isinstance(v, int | float) and not isinstance(v, bool) for v in self.levels)

    @property
    def unit(self) -> str:
        """Unit text of the factor axis."""
        if self.alias is not None and self.alias in ALIAS_UNITS:
            return ALIAS_UNITS[self.alias]
        if self.address is not None:
            return f"level of {self.address}"
        return "level"

    def axis_label(self) -> str:
        """``"walking_speed_mps (m/s)"`` style axis label."""
        return f"{self.name} ({self.unit})"


def level_text(level: Any) -> str:
    """Display text of a level (``true``/``false`` for booleans)."""
    if isinstance(level, bool):
        return "true" if level else "false"
    return str(level)


def _same(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b


def batch_factors(sources: FigureSources) -> list[FactorInfo]:
    """The swept factors of a batch, in sweep order (empty for a single run)."""
    index = sources.batch_index or {}
    out: list[FactorInfo] = []
    for factor in index.get("factors", []):
        levels = tuple(factor["levels"])
        baseline = factor.get("baseline")
        address = f"{factor.get('target')}:{factor.get('path')}" if factor.get("path") else None
        out.append(
            FactorInfo(
                name=str(factor["name"]),
                levels=levels,
                baseline=levels[0] if baseline is None else baseline,
                alias=factor.get("alias"),
                address=address,
            )
        )
    return out


def design_kind(sources: FigureSources) -> str:
    """Design kind of a batch (``full_factorial``, ``one_at_a_time``, ``latin_hypercube``)."""
    design = (sources.batch_index or {}).get("design") or {}
    return str(design.get("kind", "unknown"))


def factor_slice(
    sources: FigureSources, factor: FactorInfo, factors: Sequence[FactorInfo]
) -> list[tuple[Any, int]]:
    """``(level, design point)`` of ``factor``'s baseline slice, in level order.

    The slice holds the completed design points whose other factors are all at their
    baseline levels; when several points share a level (a repeated Latin-hypercube point)
    the first is used.
    """
    others = [f for f in factors if f.name != factor.name]
    found: dict[int, int] = {}
    for point in sources.design_points:
        levels = point.levels
        if factor.name not in levels:
            continue
        if not all(o.name in levels and _same(levels[o.name], o.baseline) for o in others):
            continue
        for i, level in enumerate(factor.levels):
            if _same(levels[factor.name], level):
                found.setdefault(i, point.index)
    return [(factor.levels[i], found[i]) for i in sorted(found)]


# --------------------------------------------------------------------------- curves
@dataclass(frozen=True)
class CurvePoint:
    """One plotted point of a factor curve.

    Attributes:
        level: Factor level.
        design_point: Design point the value comes from.
        mean: Mean over runs (``None``: no value).
        low: Lower CI bound (``None``: no interval, e.g. fewer than 2 runs).
        high: Upper CI bound.
        n_runs: Runs with a value.
    """

    level: Any
    design_point: int
    mean: float | None
    low: float | None
    high: float | None
    n_runs: int


@dataclass
class PanelLayout:
    """Facts of a drawn factor-curve figure for the caption and sidecar."""

    x_scale: str
    y_scale: str
    missing_ci: list[str] = field(default_factory=list)


def _x_positions(factor: FactorInfo, levels: Sequence[Any]) -> tuple[list[float], str]:
    if factor.numeric:
        values = [float(v) for v in levels]
        positive = all(v > 0 for v in values)
        log = positive and len(values) >= 2 and max(values) / min(values) > LOG_LEVEL_SPAN
        return values, "log" if log else "linear"
    order = {level_text(v): i for i, v in enumerate(factor.levels)}
    return [float(order[level_text(v)]) for v in levels], "categorical"


def draw_factor_curves(
    ctx: FigureContext,
    factor: FactorInfo,
    series: Mapping[str, Sequence[CurvePoint]],
    *,
    ylabel: str,
    width: Literal["single", "double"] = "single",
) -> tuple[Figure, PanelLayout]:
    """One panel: a line per estimator of ``series`` versus ``factor``'s levels, CI shaded.

    ``series`` maps estimator names (drawn in the given order) to their points in level
    order. Numeric factors get shaded bands between the CI bounds (where defined);
    categorical factors get error bars with a small horizontal offset per series.
    """
    from thesisim.figures.style import PRESETS, legend_shape

    names = list(series)
    labels = [ctx.styles[n].label for n in names]
    w = IEEE_DOUBLE_IN if width == "double" else figure_size("single")[0]
    shape = legend_shape(labels, w, font_pt=float(PRESETS[ctx.preset]["legend.fontsize"]))
    fig = Figure(figsize=(w, 2.3 + shape.height_in))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    every_level = [p.level for pts in series.values() for p in pts]
    all_levels = [v for v in factor.levels if any(_same(v, u) for u in every_level)]
    _, x_scale = _x_positions(factor, all_levels)
    layout = PanelLayout(x_scale=x_scale, y_scale="linear")
    values: list[float] = []
    handles = []
    for j, name in enumerate(names):
        points = [p for p in series[name] if p.mean is not None]
        if not points:
            continue
        x, _ = _x_positions(factor, [p.level for p in points])
        if x_scale == "categorical" and len(names) > 1:
            offset = 0.5 * (j / (len(names) - 1) - 0.5)
            x = [v + offset for v in x]
        mean = [float(p.mean) for p in points if p.mean is not None]
        values += mean
        style = ctx.styles[name]
        low = [p.low if p.low is not None else np.nan for p in points]
        high = [p.high if p.high is not None else np.nan for p in points]
        if any(p.low is None for p in points):
            layout.missing_ci.append(name)
        if x_scale == "categorical":
            err = np.array(
                [
                    [m - lo if math.isfinite(lo) else 0.0 for m, lo in zip(mean, low, strict=True)],
                    [
                        hi - m if math.isfinite(hi) else 0.0
                        for m, hi in zip(mean, high, strict=True)
                    ],
                ]
            )
            container = ax.errorbar(
                x, mean, yerr=err, capsize=2.0, elinewidth=0.8, **style.line_kwargs()
            )
            handles.append(container.lines[0])
        else:
            ax.fill_between(x, low, high, **style.band_kwargs())
            (line,) = ax.plot(x, mean, **style.line_kwargs())
            handles.append(line)
        values += [v for v in low + high if math.isfinite(v)]
    positive = [v for v in values if v > 0]
    if len(positive) == len(values) and len(positive) >= 2 and max(positive) / min(positive) > 100:
        ax.set_yscale("log")
        layout.y_scale = "log"
    if x_scale == "log":
        ax.set_xscale("log")
    if x_scale == "categorical":
        ax.set_xticks(range(len(factor.levels)), [level_text(v) for v in factor.levels])
        ax.set_xlim(-0.5, len(factor.levels) - 0.5)
    elif len(all_levels) <= 10:
        ax.set_xticks([float(v) for v in all_levels], [level_text(v) for v in all_levels])
        ax.minorticks_off()
    ax.set_xlabel(factor.axis_label())
    ax.set_ylabel(ylabel)
    wrapped = dict(zip(labels, shape.labels, strict=True))
    fig.legend(
        handles,
        [wrapped[str(h.get_label())] for h in handles],
        loc="outside lower center",
        ncols=shape.ncols,
        handlelength=2.6,
        columnspacing=1.2,
    )
    return fig, layout


def _summary_points(
    table: Mapping[SummaryKey, Mapping[str, str]],
    name: str,
    metric: str,
    slice_: Sequence[tuple[Any, int]],
) -> list[CurvePoint]:
    out: list[CurvePoint] = []
    for level, dp in slice_:
        row = table.get((dp, name, metric))
        if row is None:
            continue
        out.append(
            CurvePoint(
                level=level,
                design_point=dp,
                mean=to_float(row["mean"]),
                low=to_float(row["ci_low"]),
                high=to_float(row["ci_high"]),
                n_runs=int(row["n_runs"] or 0),
            )
        )
    return out


def summary_ci_method(rows: Sequence[Mapping[str, str]]) -> str:
    """Caption sentence naming the aggregate's interval (level and resamples from the rows)."""
    levels = sorted({float(r["ci_level"]) for r in rows if r.get("ci_level")})
    resamples = sorted({int(r["n_resamples"]) for r in rows if r.get("n_resamples")})
    level = "/".join(f"{100 * v:g} %" for v in levels) or "?"
    count = "/".join(str(v) for v in resamples) or "?"
    return (
        f"Intervals: the batch aggregate's {level} percentile bootstrap confidence interval of "
        "the mean over runs (aggregate/summary_ci.csv from "
        f"thesisim.evaluation.montecarlo.aggregate_runs, {count} resamples, seeded streams), "
        "copied unchanged; no interval where fewer than 2 runs have a value"
    )


def _slice_text(kind: str, factor: FactorInfo, others: Sequence[FactorInfo]) -> str:
    if not others:
        return f"every level of {factor.name}"
    base = ", ".join(f"{o.name}={level_text(o.baseline)}" for o in others)
    if kind == "one_at_a_time":
        return (
            f"the one-at-a-time baseline point and the points that vary only {factor.name} "
            f"(other factors at their baselines: {base})"
        )
    return (
        f"the slice of the {kind.replace('_', ' ')} design through the other factors' "
        f"baseline levels ({base}); no averaging over the other factors"
    )


def _runs(sources: FigureSources, points: Sequence[int]) -> list[RunSource]:
    wanted = set(points)
    return [r for r in sources.runs if r.design_point in wanted]


FIG08_ID = "fig08_sensitivity"
FIG08_TITLE = "Sensitivity of the horizontal error to each swept factor, with confidence intervals"


@figure(
    id=FIG08_ID,
    number=8,
    title=FIG08_TITLE,
    applies_to="batch",
    requires=("batch", "aggregate"),
    description="RMSE and P75 (mean over runs, aggregate bootstrap CI) versus each swept "
    "factor on its baseline slice; one figure per factor and metric",
)
def build_sensitivity(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 8 (see module docstring)."""
    factors = batch_factors(ctx.sources)
    if not factors:
        raise FigureNotApplicable("not applicable: the batch sweeps no factor")
    if not ctx.estimators:
        raise FigureNotApplicable("not applicable: no estimator selected")
    table, summary_source = read_summary(ctx.sources)
    kind = design_kind(ctx.sources)
    out: list[RenderedFigure] = []
    skipped: list[str] = []
    slices = {f.name: factor_slice(ctx.sources, f, factors) for f in factors}
    for factor in factors:
        if len(slices[factor.name]) < 2:
            skipped.append(
                f"{factor.name} (baseline slice has {len(slices[factor.name])} level(s) "
                "with completed runs)"
            )
    for factor in factors:
        slice_ = slices[factor.name]
        if len(slice_) < 2:
            continue
        others = [f for f in factors if f.name != factor.name]
        for metric in SENSITIVITY_METRICS:
            eligible = [
                e.name
                for e in ctx.estimators
                if any(p.mean is not None for p in _summary_points(table, e.name, metric, slice_))
            ]
            if not eligible:
                skipped.append(f"{factor.name}/{metric} (no aggregate value)")
                continue
            selection = select_series(ctx, eligible)
            series = {n: _summary_points(table, n, metric, slice_) for n in selection.drawn}
            fig, layout = draw_factor_curves(
                ctx, factor, series, ylabel=f"{METRIC_AXIS[metric]}\nmean over runs"
            )
            used = [
                table[(dp, n, metric)]
                for n in selection.drawn
                for _, dp in slice_
                if (dp, n, metric) in table
            ]
            points = [dp for _, dp in slice_]
            runs = _runs(ctx.sources, points)
            per_point = [len(ctx.sources.runs_of(dp)) for dp in points]
            ci_method = summary_ci_method(used)
            notes = [
                f"Design points: {_slice_text(kind, factor, others)}; levels "
                + ", ".join(f"{level_text(v)} (dp{dp:03d})" for v, dp in slice_),
                {
                    "log": "Logarithmic factor axis (positive levels spanning more than "
                    f"{LOG_LEVEL_SPAN:g}x)",
                    "linear": "Linear factor axis",
                    "categorical": "Categorical factor axis; series are offset horizontally "
                    "so their error bars do not overlap",
                }[layout.x_scale],
            ]
            if layout.missing_ci:
                notes.append(
                    "Points without an interval (fewer than 2 runs): "
                    + ", ".join(layout.missing_ci)
                )
            if selection.note():
                notes.append(str(selection.note()))
            if skipped:
                notes.append("Factors not drawn: " + "; ".join(skipped))
            caption = build_caption(
                label=f"Figure 8 ({factor.name}, {METRIC_SHORT[metric].upper()})",
                title=FIG08_TITLE,
                content=(
                    f"Mean over runs of the per-run {METRIC_AXIS[metric]} versus the swept "
                    f"factor {factor.axis_label()}, one line per estimator (colour, marker "
                    "and line style identify the estimator), overall scope"
                ),
                n=n_statement(len(runs), n_design_points=len(points))
                + f"; runs per design point {span_text(per_point)}",
                ci_method=ci_method,
                notes=notes,
                **caption_flags(ctx, selection.drawn),
            )
            meta = ctx.meta(
                spec,
                runs,
                estimators=selection.drawn,
                ci_method=ci_method,
                extra=dict(
                    mode="batch sensitivity curve (aggregate summary_ci)",
                    factor=factor.name,
                    factor_alias=factor.alias,
                    factor_address=factor.address,
                    metric=metric,
                    scope_kind=OVERALL,
                    design_kind=kind,
                    slice=[dict(level=v, design_point=dp) for v, dp in slice_],
                    x_scale=layout.x_scale,
                    y_scale=layout.y_scale,
                    factors_not_drawn=skipped,
                    **selection.extra(),
                ),
            )
            out.append(
                RenderedFigure(
                    f"{FIG08_ID}_{factor.name}_{METRIC_SHORT[metric]}",
                    fig,
                    [summary_source, ctx.sources.batch_file("batch_index.json")],
                    meta,
                    caption,
                )
            )
    if not out:
        raise FigureNotApplicable(
            "not applicable: no factor has two or more levels with completed runs on its "
            f"baseline slice (design {kind}): " + "; ".join(skipped)
        )
    return out


# --------------------------------------------------------------------------- figure 20
FIG20_ID = "fig20_heatmap"
FIG20_TITLE = "Two-factor sensitivity heatmap of the horizontal error"


def two_factor_reason(sources: FigureSources) -> str | None:
    """Why figure 20 does not apply (``None`` if the batch is a two-factor full factorial)."""
    kind = design_kind(sources)
    varying = [f for f in batch_factors(sources) if len(f.levels) >= 2]
    if kind != "full_factorial":
        return f"not applicable: needs a full-factorial design (this batch: {kind})"
    if len(varying) != 2:
        return (
            "not applicable: needs exactly two swept factors with two or more levels "
            f"(found {len(varying)}: {', '.join(f.name for f in varying) or 'none'})"
        )
    return None


def _cell_grid(
    table: Mapping[SummaryKey, Mapping[str, str]],
    sources: FigureSources,
    rows: FactorInfo,
    cols: FactorInfo,
    name: str,
    metric: str,
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], list[dict[str, Any]]]:
    grid = np.full((len(rows.levels), len(cols.levels)), np.nan)
    cells: list[dict[str, Any]] = []
    for point in sources.design_points:
        i = next(
            (k for k, v in enumerate(rows.levels) if _same(point.levels.get(rows.name), v)), None
        )
        j = next(
            (k for k, v in enumerate(cols.levels) if _same(point.levels.get(cols.name), v)), None
        )
        row = table.get((point.index, name, metric))
        if i is None or j is None or row is None:
            continue
        mean = to_float(row["mean"])
        if mean is None:
            continue
        grid[i, j] = mean
        cells.append(
            dict(
                design_point=point.index,
                row_level=rows.levels[i],
                column_level=cols.levels[j],
                mean=row["mean"],
                ci_low=row["ci_low"],
                ci_high=row["ci_high"],
                n_runs=row["n_runs"],
            )
        )
    return grid, cells


def _text_color(rgba: tuple[float, float, float, float]) -> str:
    r, g, b = rgba[:3]
    return "black" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.45 else "white"


@figure(
    id=FIG20_ID,
    number=20,
    title=FIG20_TITLE,
    applies_to="batch",
    requires=("batch", "aggregate"),
    description="Mean over runs of RMSE and P75 over the level grid of a two-factor "
    "full-factorial batch, one panel per estimator",
)
def build_heatmap(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 20 (see module docstring)."""
    reason = two_factor_reason(ctx.sources)
    if reason is not None:
        raise FigureNotApplicable(reason)
    if not ctx.estimators:
        raise FigureNotApplicable("not applicable: no estimator selected")
    rows_f, cols_f = [f for f in batch_factors(ctx.sources) if len(f.levels) >= 2]
    table, summary_source = read_summary(ctx.sources)
    import matplotlib as mpl

    cmap = mpl.colormaps["viridis"].with_extremes(bad=TOL_BAD)
    out: list[RenderedFigure] = []
    for metric in SENSITIVITY_METRICS:
        grids: dict[str, np.ndarray[Any, np.dtype[np.float64]]] = {}
        cells: dict[str, list[dict[str, Any]]] = {}
        for e in ctx.estimators:
            grid, rec = _cell_grid(table, ctx.sources, rows_f, cols_f, e.name, metric)
            if np.isfinite(grid).any():
                grids[e.name], cells[e.name] = grid, rec
        if not grids:
            continue
        selection = select_series(ctx, grids)
        drawn = list(selection.drawn)
        stacked = np.stack([grids[n] for n in drawn])
        finite = stacked[np.isfinite(stacked)]
        norm = Normalize(vmin=float(finite.min()), vmax=float(finite.max()))
        if norm.vmin == norm.vmax:
            norm = Normalize(vmin=float(finite.min()) - 0.5, vmax=float(finite.max()) + 0.5)
        ncols = min(3, len(drawn))
        nrows = math.ceil(len(drawn) / ncols)
        width: Literal["single", "double"] = "single" if ncols == 1 else "double"
        w = figure_size(width)[0]
        panel = (w - 0.9) / ncols
        fig = Figure(figsize=(w, nrows * (panel * 0.85 + 0.45) + 0.3))
        FigureCanvasAgg(fig)
        axes = fig.subplots(nrows, ncols, squeeze=False).ravel().tolist()
        for extra in axes[len(drawn) :]:
            extra.set_visible(False)
        annotate = max(len(rows_f.levels), len(cols_f.levels)) <= ANNOTATE_MAX_LEVELS
        image = None
        for k, (ax, name) in enumerate(zip(axes, drawn, strict=False)):
            grid = grids[name]
            image = ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto", origin="lower")
            _heat_axes(ax, rows_f, cols_f, k, ncols, len(drawn))
            ax.set_title(ctx.styles[name].label, fontsize="medium")
            ax.grid(False)
            if annotate:
                for i in range(grid.shape[0]):
                    for j in range(grid.shape[1]):
                        value = grid[i, j]
                        text = "no runs" if not math.isfinite(value) else f"{value:.2f}"
                        color = (
                            "black" if not math.isfinite(value) else _text_color(cmap(norm(value)))
                        )
                        ax.text(j, i, text, ha="center", va="center", fontsize=6.5, color=color)
        assert image is not None
        bar = fig.colorbar(image, ax=axes[: len(drawn)], shrink=0.9)
        bar.set_label(f"{METRIC_SHORT[metric].upper()} (m), mean over runs")
        used_rows = [table[(c["design_point"], n, metric)] for n in drawn for c in cells[n]]
        runs = list(ctx.sources.runs)
        ci_method = summary_ci_method(used_rows) + (
            "; the heatmap shows the means only, every interval is in the sidecar (cells) and "
            "in aggregate/summary_ci.csv"
        )
        notes = [
            f"Rows: {rows_f.axis_label()}; columns: {cols_f.axis_label()}; one shared colour "
            "scale (viridis, linear) for every panel; grey cells have no completed run"
            + ("; cell text is the mean over runs" if annotate else ""),
        ]
        if selection.note():
            notes.append(str(selection.note()))
        caption = build_caption(
            label=f"Figure 20 ({METRIC_SHORT[metric].upper()})",
            title=FIG20_TITLE,
            content=(
                f"Mean over runs of the per-run {METRIC_AXIS[metric]} at every level "
                f"combination of the full-factorial factors {rows_f.name} and {cols_f.name}, "
                "one panel per estimator, overall scope"
            ),
            n=n_statement(len(runs), n_design_points=len(ctx.sources.design_points))
            + "; runs per design point "
            + span_text([len(p.run_ids) for p in ctx.sources.design_points]),
            ci_method=ci_method,
            notes=notes,
            **caption_flags(ctx, drawn),
        )
        meta = ctx.meta(
            spec,
            runs,
            estimators=drawn,
            ci_method=ci_method,
            extra=dict(
                mode="batch two-factor heatmap (aggregate summary_ci)",
                metric=metric,
                scope_kind=OVERALL,
                rows_factor=rows_f.name,
                rows_levels=list(rows_f.levels),
                columns_factor=cols_f.name,
                columns_levels=list(cols_f.levels),
                color_scale=dict(cmap="viridis", vmin=norm.vmin, vmax=norm.vmax),
                cells={n: cells[n] for n in drawn},
                **selection.extra(),
            ),
        )
        out.append(
            RenderedFigure(
                f"{FIG20_ID}_{METRIC_SHORT[metric]}",
                fig,
                [summary_source, ctx.sources.batch_file("batch_index.json")],
                meta,
                caption,
            )
        )
    if not out:
        raise FigureNotApplicable("not applicable: no aggregate value of the selected estimators")
    return out


def _heat_axes(
    ax: Axes, rows_f: FactorInfo, cols_f: FactorInfo, k: int, ncols: int, n: int
) -> None:
    ax.set_xticks(range(len(cols_f.levels)), [level_text(v) for v in cols_f.levels])
    ax.set_yticks(range(len(rows_f.levels)), [level_text(v) for v in rows_f.levels])
    if k % ncols == 0:
        ax.set_ylabel(rows_f.axis_label())
    else:
        ax.tick_params(labelleft=False)
    if k + ncols >= n:
        ax.set_xlabel(cols_f.axis_label())
