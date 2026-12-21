"""Figures 4 and 7: error distributions per segment and RMSE convergence over runs (M11).

Figure 4 — box plots of the horizontal error per estimator and truth segment
    One panel per truth segment (order of first appearance in time), one horizontal box per
    estimator (every selected estimator with data is drawn; boxes stay legible in rows).
    Boxes: quartiles, median (black line), whiskers to the most extreme value within 1.5
    IQR of the box (matplotlib/Tukey default), points beyond them as small fliers.

    - **Single run**: the distribution of the scored horizontal errors of every output in
      the segment (``error_series.parquet``).
    - **Batch** (one figure per design point): the run is the independent unit, so each box
      is the distribution over runs of the per-run segment RMSE (``run_metrics.parquet``,
      ``scope_kind == "segment"``), with every run drawn as a point on top (deterministic
      vertical offsets). Both inputs survive ``log_level: summary``.

    Violins are not drawn: with a few runs per design point a kernel density estimate would
    show the bandwidth rather than the data (this choice is stated in the caption).

Figure 7 — RMSE convergence versus the number of Monte Carlo runs (batch only)
    Per design point and estimator, the per-run overall RMSE (``run_metrics.parquet``) is
    taken in one seeded random run order (``numpy.random.default_rng(ctx.stream_seed(
    figure, dp, "order"))`` permutation of the runs sorted by id; the same order for every
    estimator). The running mean over the first N runs is drawn for N = 1..M with a shaded
    percentile bootstrap CI of that mean
    (:func:`thesisim.evaluation.montecarlo.bootstrap_ci`, statistic ``mean``) evaluated at
    up to :data:`MAX_CHECKPOINTS` values of N (all N when M is small, else a geometric
    grid that always includes M). The second panel shows the CI half-width relative to the
    running mean (%), which documents how the interval shrinks with N; no threshold is
    imposed. The final running mean equals the mean of the per-run RMSE.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from thesisim.figures.captions import build_caption, n_statement
from thesisim.figures.registry import (
    FigureContext,
    FigureNotApplicable,
    FigureSpec,
    RenderedFigure,
    figure,
)
from thesisim.figures.results_common import (
    FloatArray,
    caption_flags,
    ci_percent,
    log_scale_needed,
    read_errors,
    read_table,
    select_series,
    span_text,
    wrap_label,
)
from thesisim.figures.sources import RunSource, SourceFile
from thesisim.figures.style import figure_size, segment_label

FIG4_ID = "fig04_error_boxes"
FIG4_TITLE = "Box plots of the horizontal position error per estimator and truth segment"
FIG7_ID = "fig07_rmse_convergence"
FIG7_TITLE = "Running mean of the per-run RMSE versus the number of Monte Carlo runs"
MAX_CHECKPOINTS = 60
"""Largest number of N values at which the figure-7 bootstrap CI is evaluated."""
ROW_IN = 0.2


# =========================================================================== figure 4
def _segment_order(first: Mapping[str, float]) -> list[str]:
    return sorted(first, key=lambda s: (first[s], s))


def _box_figure(
    ctx: FigureContext,
    names: Sequence[str],
    panels: Sequence[str],
    data: Mapping[str, Mapping[str, FloatArray]],
    *,
    show_points: bool,
    xlabel: str,
) -> tuple[Figure, bool]:
    """Draw one horizontal box per estimator in each segment panel; return (figure, log)."""
    log = log_scale_needed([v for p in data.values() for v in p.values()])
    rows = max(len(names), 3)
    fig = Figure(figsize=figure_size("double", height_in=ROW_IN * rows + 1.0))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(panels), sharey=True, sharex=True, squeeze=False)[0]
    y = np.arange(len(names))[::-1].astype(np.float64)
    for ax, panel in zip(axes, panels, strict=True):
        for yi, name in zip(y, names, strict=True):
            values = data.get(panel, {}).get(name)
            if values is None or values.size == 0:
                continue
            style = ctx.styles[name]
            patch = style.patch_kwargs()
            patch.pop("label", None)
            if style.oracle:
                patch["linestyle"] = "--"
            ax.bxp(
                [_box_stats(values)],
                positions=[yi],
                widths=0.62,
                orientation="horizontal",
                patch_artist=True,
                showfliers=not show_points,
                boxprops=dict(linewidth=0.6, **patch),
                medianprops=dict(color="#000000", linewidth=0.9),
                whiskerprops=dict(linewidth=0.6, color="#333333"),
                capprops=dict(linewidth=0.6, color="#333333"),
                flierprops=dict(marker=".", markersize=1.5, markeredgecolor="#555555"),
            )
            if show_points:
                offsets = (np.arange(values.size) % 5 - 2) * 0.07
                ax.plot(
                    values,
                    yi + offsets,
                    linestyle="none",
                    marker=style.marker,
                    markersize=2.0,
                    markerfacecolor="white",
                    markeredgecolor="#000000",
                    markeredgewidth=0.4,
                    zorder=3,
                )
        ax.set_title(segment_label(panel), fontsize="small")
        ax.grid(axis="y", visible=False)
    pooled = np.concatenate([v for p in data.values() for v in p.values() if v.size])
    for ax in axes:
        if log:
            ax.set_xscale("log")
            positive = pooled[pooled > 0]
            ax.set_xlim(float(positive.min()) / 1.3, float(positive.max()) * 1.3)
        else:
            ax.set_xlim(0.0, float(pooled.max()) * 1.04 if pooled.max() > 0 else 1.0)
    fig.supxlabel(xlabel, fontsize="medium")
    axes[0].set_yticks(y, [wrap_label(ctx.styles[n].label) for n in names])
    axes[0].tick_params(axis="y", labelsize=6.5)
    axes[0].set_ylim(-0.7, len(names) - 0.3)
    return fig, log


def _box_stats(values: FloatArray) -> dict[str, Any]:
    """Tukey box statistics (whiskers at the extreme data within 1.5 IQR)."""
    q1, med, q3 = (float(v) for v in np.percentile(values, [25, 50, 75]))
    iqr = q3 - q1
    inside = values[(values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)]
    low = float(inside.min()) if inside.size else q1
    high = float(inside.max()) if inside.size else q3
    fliers = values[(values < low) | (values > high)]
    return dict(med=med, q1=q1, q3=q3, whislo=low, whishi=high, fliers=fliers.tolist())


def _fig4_run(ctx: FigureContext, spec: FigureSpec) -> RenderedFigure:
    run = ctx.sources.runs[0]
    series, source = read_errors(ctx, run, [e.name for e in ctx.estimators])
    names = [n for n, s in series.items() if s.time.size]
    if not names:
        raise FigureNotApplicable("not applicable: no scored output of the selected estimators")
    data: dict[str, dict[str, FloatArray]] = {}
    first: dict[str, float] = {}
    counts: list[int] = []
    for name in names:
        s = series[name]
        labels = np.asarray(s.segment, dtype=object)
        for seg in sorted(set(s.segment)):
            sel = labels == seg
            data.setdefault(seg, {})[name] = s.error[sel]
            counts.append(int(sel.sum()))
            first[seg] = min(first.get(seg, math.inf), float(s.time[sel].min()))
    panels = _segment_order(first)
    fig, log = _box_figure(
        ctx, names, panels, data, show_points=False, xlabel="Horizontal error (m)"
    )
    n_samples = int(sum(series[n].time.size for n in names))
    notes = _box_notes(log, batch=False)
    caption = build_caption(
        label=f"Figure {spec.number}",
        title=FIG4_TITLE,
        content=(
            "Distribution of the horizontal position error (m) of every scored output of one "
            "synthetic run, one panel per truth segment and one box per estimator (median "
            "line, quartile box, whiskers at 1.5 IQR, small points beyond)"
        ),
        n=n_statement(1, n_samples=n_samples) + f"; outputs per box {span_text(counts)}",
        ci_method=None,
        notes=notes,
        **caption_flags(ctx, names),
    )
    meta = ctx.meta(
        spec,
        [run],
        estimators=names,
        n_samples=n_samples,
        extra=dict(
            mode="single-run per-output error boxes",
            panels=panels,
            x_scale="log" if log else "linear",
            whiskers="1.5 IQR (Tukey)",
            outputs_per_box={p: {n: int(v.size) for n, v in d.items()} for p, d in data.items()},
        ),
    )
    return RenderedFigure(FIG4_ID, fig, [source], meta, caption)


def _box_notes(log: bool, *, batch: bool) -> list[str]:
    notes = [
        "Logarithmic error axis (the drawn values span more than two decades)"
        if log
        else "Linear error axis from 0 m",
        "Violins are not drawn: a kernel density of few values shows the bandwidth, not the data",
        "Dashed box outline: [ORACLE] series; hatched box: [DUMMY] series",
    ]
    if batch:
        notes.append(
            "Each white point is one run (vertical offsets only separate overlapping points)"
        )
    return notes


METRIC_COLUMNS = ("estimator", "scope_kind", "scope", "rmse_m")


def _run_metrics(
    ctx: FigureContext, runs: Sequence[RunSource], scope_kind: str
) -> tuple[list[dict[str, dict[str, float]]], list[SourceFile], dict[str, float]]:
    """Per run: ``{scope: {estimator: rmse_m}}`` for one scope kind (finite values only)."""
    wanted = {e.name for e in ctx.estimators}
    per_run: list[dict[str, dict[str, float]]] = []
    sources: list[SourceFile] = []
    order: dict[str, float] = {}
    for run in runs:
        data, source = read_table(ctx, run, "evaluation", "run_metrics.parquet", METRIC_COLUMNS)
        sources.append(source)
        values: dict[str, dict[str, float]] = {}
        for i, name in enumerate(data["estimator"]):
            value = data["rmse_m"][i]
            if (
                data["scope_kind"][i] != scope_kind
                or name not in wanted
                or value is None
                or not math.isfinite(float(value))
            ):
                continue
            scope = str(data["scope"][i])
            values.setdefault(scope, {})[str(name)] = float(value)
            order.setdefault(scope, float(len(order)))
        per_run.append(values)
    return per_run, sources, order


def _segment_first_times(ctx: FigureContext, run: RunSource) -> dict[str, float]:
    series, _ = read_errors(ctx, run)
    first: dict[str, float] = {}
    for s in series.values():
        for t, seg in zip(s.time, s.segment, strict=True):
            first[seg] = min(first.get(seg, math.inf), float(t))
    return first


def _fig4_batch(ctx: FigureContext, spec: FigureSpec, dp: int) -> RenderedFigure | None:
    point = next(p for p in ctx.sources.design_points if p.index == dp)
    runs = ctx.sources.runs_of(dp)
    per_run, sources, _ = _run_metrics(ctx, runs, "segment")
    first = _segment_first_times(ctx, runs[0])
    scopes = {s for r in per_run for s in r}
    panels = sorted(scopes, key=lambda s: (first.get(s, math.inf), s))
    names = sorted({n for r in per_run for d in r.values() for n in d})
    if not names or not panels:
        return None
    data: dict[str, dict[str, FloatArray]] = {
        p: {
            n: np.asarray([r[p][n] for r in per_run if p in r and n in r[p]], dtype=np.float64)
            for n in names
        }
        for p in panels
    }
    counts = [int(v.size) for d in data.values() for v in d.values() if v.size]
    fig, log = _box_figure(
        ctx, names, panels, data, show_points=True, xlabel="Per-run segment RMSE (m)"
    )
    sources.append(ctx.sources.batch_file("batch_index.json"))
    notes = _box_notes(log, batch=True)
    notes.append(
        f"Panels in order of first appearance in run {runs[0].run_id}; RMSE from "
        "run_metrics.parquet (scope_kind segment)"
    )
    caption = build_caption(
        label=f"Figure {spec.number} ({point.label()})",
        title="Box plots of the per-run segment RMSE per estimator and truth segment",
        content=(
            "Distribution over the runs of one design point of the per-run horizontal RMSE "
            "(m) in each truth segment, one panel per segment and one box per estimator "
            "(median line, quartile box, whiskers at 1.5 IQR), every run drawn as a point"
        ),
        n=n_statement(len(runs)) + f"; runs per box {span_text(counts)}",
        ci_method="No confidence interval is shown; the boxes show the spread of the "
        "per-run values over runs",
        notes=notes,
        **caption_flags(ctx, names),
    )
    meta = ctx.meta(
        spec,
        runs,
        estimators=names,
        n_samples=int(sum(counts)),
        extra=dict(
            mode="batch per-run segment RMSE boxes",
            design_point=dp,
            levels=dict(point.levels),
            panels=panels,
            x_scale="log" if log else "linear",
            whiskers="1.5 IQR (Tukey)",
            unit="run",
        ),
    )
    return RenderedFigure(f"{FIG4_ID}_dp{dp:03d}", fig, sources, meta, caption)


@figure(
    id=FIG4_ID,
    number=4,
    title=FIG4_TITLE,
    applies_to="both",
    description="Box plots per estimator and segment: run = per-output errors; batch = "
    "per-run segment RMSE with run points, one figure per design point",
)
def build_error_boxes(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 4 (see module docstring)."""
    if not ctx.estimators:
        raise FigureNotApplicable("not applicable: no estimator selected")
    if not ctx.sources.is_batch:
        return [_fig4_run(ctx, spec)]
    out = [_fig4_batch(ctx, spec, p.index) for p in ctx.sources.design_points]
    rendered = [f for f in out if f is not None]
    if not rendered:
        raise FigureNotApplicable(
            "not applicable: run_metrics.parquet has no per-segment RMSE of the selected estimators"
        )
    return rendered


# =========================================================================== figure 7
def running_mean(values: Sequence[float]) -> FloatArray:
    """Running mean ``m_N = (1/N) sum_{i<=N} x_i`` for N = 1..len(values)."""
    array = np.asarray(values, dtype=np.float64)
    return np.cumsum(array) / np.arange(1, array.size + 1, dtype=np.float64)


def checkpoints(m: int, limit: int = MAX_CHECKPOINTS) -> list[int]:
    """Values of N (2..m) at which the CI is evaluated: all, or a geometric grid with m."""
    if m < 2:
        return []
    if m - 1 <= limit:
        return list(range(2, m + 1))
    grid = np.unique(np.round(np.geomspace(2, m, limit)).astype(np.int64))
    return sorted({int(v) for v in grid} | {m})


def run_order(ctx: FigureContext, runs: Sequence[RunSource], dp: int) -> list[int]:
    """Seeded random permutation of ``runs`` (indices into the id-sorted run list)."""
    seed = ctx.stream_seed(FIG7_ID, dp, "order")
    return [int(i) for i in np.random.default_rng(seed).permutation(len(runs))]


def _fig7_point(ctx: FigureContext, spec: FigureSpec, dp: int) -> RenderedFigure | None:
    from thesisim.evaluation.montecarlo import bootstrap_ci

    point = next(p for p in ctx.sources.design_points if p.index == dp)
    runs = sorted(ctx.sources.runs_of(dp), key=lambda r: r.run_id)
    if len(runs) < 2:
        return None
    per_run, sources, _ = _run_metrics(ctx, runs, "overall")
    order = run_order(ctx, runs, dp)
    ordered = [per_run[i].get("all", {}) for i in order]
    eligible = [
        n for n in sorted({n for r in ordered for n in r}) if sum(n in r for r in ordered) >= 2
    ]
    if not eligible:
        return None
    sel = select_series(ctx, eligible)
    fig = Figure(figsize=figure_size("double", height_in=2.6))
    FigureCanvasAgg(fig)
    ax_mean, ax_rel = fig.subplots(1, 2)
    finals: dict[str, float] = {}
    missing: dict[str, int] = {}
    curves: list[FloatArray] = []
    for name in sel.drawn:
        values = [r[name] for r in ordered if name in r]
        missing[name] = len(ordered) - len(values)
        mean = running_mean(values)
        finals[name] = float(mean[-1])
        curves.append(mean)
        style = ctx.styles[name]
        n_axis = np.arange(1, mean.size + 1)
        marks = checkpoints(mean.size)
        lows, highs, rel = [], [], []
        for n in marks:
            sample = values[:n]
            if min(sample) == max(sample):
                lows.append(sample[0])
                highs.append(sample[0])
            else:
                ci = bootstrap_ci(
                    sample,
                    statistic="mean",
                    level=ctx.options.ci_level,
                    n_resamples=ctx.options.n_resamples,
                    seed=ctx.stream_seed(FIG7_ID, dp, name, n),
                )
                lows.append(ci.lower)
                highs.append(ci.upper)
            m = float(mean[n - 1])
            rel.append(100.0 * (highs[-1] - lows[-1]) / 2.0 / m if m > 0 else np.nan)
        if marks:
            ax_mean.fill_between(marks, lows, highs, **style.band_kwargs())
            curves += [np.asarray(lows), np.asarray(highs)]
        kwargs = style.line_kwargs()
        ax_mean.plot(n_axis, mean, markevery=max(1, mean.size // 8), **kwargs)
        if marks:
            ax_rel.plot(marks, rel, markevery=max(1, len(marks) // 8), **kwargs)
    log = log_scale_needed(curves)
    if log:
        ax_mean.set_yscale("log")
    else:
        ax_mean.set_ylim(bottom=0.0)
    ax_mean.set_xlabel("Number of runs N (-)")
    ax_mean.set_ylabel("Running mean RMSE (m)")
    ax_rel.set_xlabel("Number of runs N (-)")
    ax_rel.set_ylabel("CI half-width / running mean (%)")
    ax_rel.set_ylim(bottom=0.0)
    for ax in (ax_mean, ax_rel):
        ax.set_xlim(1, len(ordered))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.legend(
        handles=ax_mean.get_lines(),
        labels=[wrap_label(ctx.styles[n].label) for n in sel.drawn],
        loc="outside lower center",
        ncols=min(4, len(sel.drawn)),
    )
    sources.append(ctx.sources.batch_file("batch_index.json"))
    level = ci_percent(ctx.options.ci_level)
    ci_method = (
        f"Shaded bands: {level} percentile bootstrap confidence intervals of the mean of the "
        "first N per-run RMSE values (thesisim.evaluation.montecarlo.bootstrap_ci, statistic "
        f"mean, {ctx.options.n_resamples} resamples, seeded streams), evaluated at "
        f"{len(checkpoints(len(ordered)))} values of N; pointwise in N"
    )
    notes = [
        "Runs enter in one seeded random order (the same for every estimator); the final "
        "running mean equals the mean of the per-run RMSE",
        "Right panel: CI half-width relative to the running mean; no sufficiency threshold "
        "is imposed",
        "Logarithmic RMSE axis" if log else "Linear RMSE axis from 0 m",
    ]
    absent = {n: k for n, k in missing.items() if k}
    if absent:
        notes.append(
            "Runs without an RMSE skipped: " + ", ".join(f"{n} ({k})" for n, k in absent.items())
        )
    if sel.note():
        notes.append(str(sel.note()))
    caption = build_caption(
        label=f"Figure {spec.number} ({point.label()})",
        title=FIG7_TITLE,
        content=(
            "Left: running mean of the per-run overall horizontal RMSE (m) versus the number "
            "of Monte Carlo runs N of one design point; right: relative CI half-width (%); one "
            "line per estimator (colour, marker and line style identify the estimator)"
        ),
        n=n_statement(len(runs)),
        ci_method=ci_method,
        notes=notes,
        **caption_flags(ctx, sel.drawn),
    )
    meta = ctx.meta(
        spec,
        runs,
        estimators=sel.drawn,
        n_samples=len(runs),
        ci_method=ci_method,
        extra=dict(
            mode="batch RMSE convergence",
            design_point=dp,
            levels=dict(point.levels),
            run_order=[runs[i].run_id for i in order],
            run_order_seed=ctx.stream_seed(FIG7_ID, dp, "order"),
            checkpoints=checkpoints(len(ordered)),
            final_running_mean_m=finals,
            runs_without_rmse=absent,
            ci_level=ctx.options.ci_level,
            n_resamples=ctx.options.n_resamples,
            bootstrap_master_seed=ctx.master_seed,
            y_scale="log" if log else "linear",
            **sel.extra(),
        ),
    )
    return RenderedFigure(f"{FIG7_ID}_dp{dp:03d}", fig, sources, meta, caption)


@figure(
    id=FIG7_ID,
    number=7,
    title=FIG7_TITLE,
    applies_to="batch",
    requires=("multi_run",),
    description="Running mean of per-run RMSE vs number of runs with bootstrap CI (seeded run "
    "order) and relative CI half-width, one figure per design point",
)
def build_rmse_convergence(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 7 (see module docstring)."""
    if not ctx.estimators:
        raise FigureNotApplicable("not applicable: no estimator selected")
    out = [_fig7_point(ctx, spec, p.index) for p in ctx.sources.design_points]
    rendered = [f for f in out if f is not None]
    if not rendered:
        raise FigureNotApplicable(
            "not applicable: no design point has at least 2 runs with a per-run RMSE"
        )
    return rendered
