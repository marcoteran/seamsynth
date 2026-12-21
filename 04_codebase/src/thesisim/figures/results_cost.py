"""Figures 16 and 17: computational cost and recovery after transitions (M11, REQ-FIG-026/027).

**Figure 16, computational cost** (``fig16_cost`` for a run, ``fig16_cost_dpNNN`` per design
point of a batch): horizontal bars of the wall-clock ``consume()`` time per input event of
each estimator, from the estimation bundle's ``estimator_timing.json`` (``mean_ms`` per
estimator). That file is **machine-dependent wall-clock time and is not deterministic**: two
executions of the same run give different numbers, and it is excluded from every replay or
byte-determinism comparison of the runs. The *figure* is deterministic **given the same
timing files** (their SHA-256 are in the sidecar): same files -> same bytes. Batch bars are
the mean over the runs of the design point of each run's ``mean_ms``, with a percentile
bootstrap CI from :func:`thesisim.evaluation.montecarlo.bootstrap_ci` (statistic mean,
seeded figure streams); a single run has no interval. When a batch sweeps a cost-scaling
factor (alias ``particle_count``, or a path factor whose path names ``particles`` or a
``window``), ``fig16_cost_scaling_<factor>`` draws the same mean and CI versus the factor's
levels on its baseline slice (see :mod:`thesisim.figures.results_sensitivity`). Series
without a record in the timing file are not drawn (named in the caption). The timing JSON is
kept by every batch ``log_level`` (only Parquet logs are pruned).

**Figure 17, recovery after transitions and dropouts** (``fig17_recovery`` /
``fig17_recovery_dpNNN``): box plots per estimator of ``recovery_time_s`` from the
evaluation bundle's ``transition_events.parquet`` (M7/M9 scorer: time from the end of a
true transition or scripted dropout window to the first output at or below the evaluation
``recovery_threshold_m``), one panel per event kind, events pooled over the runs of a design
point (a descriptive distribution, not a test); events never recovered within the run are
counted, not plotted. A last panel shows the per-run ``transition_spike_ratio`` (overall
scope of ``run_metrics.parquet``; thesisloc TGT-003, transition P95 over steady P50) as
points, plus, for a batch with an aggregate, the aggregate's mean and bootstrap CI from
``summary_ci.csv`` (unchanged). Boxes: quartiles and median; whiskers at 1.5 IQR (Tukey);
points beyond the whiskers are single events.

Both figures draw every selected estimator, one row each, in alphabetical order (no ranking).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from thesisim.figures.captions import build_caption, n_statement
from thesisim.figures.registry import (
    FigureContext,
    FigureNotApplicable,
    FigureSpec,
    RenderedFigure,
    figure,
)
from thesisim.figures.results_common import (
    EVENTS_FILE,
    caption_flags,
    ci_percent,
    has_artifact,
    read_table,
    select_series,
    span_text,
)
from thesisim.figures.results_sensitivity import (
    CurvePoint,
    FactorInfo,
    batch_factors,
    design_kind,
    draw_factor_curves,
    factor_slice,
    level_text,
    read_summary,
    summary_ci_method,
    to_float,
)
from thesisim.figures.sources import RunSource, SourceFile
from thesisim.figures.style import figure_size

TIMING_FILE = "estimator_timing.json"
TIMING_NOTE = (
    "Compute time is wall-clock consume() time per input event measured on the machine that "
    "ran the batch; it is machine-dependent and not deterministic (re-running gives other "
    "values) and is excluded from replay comparison; this figure is deterministic only "
    "given the same estimator_timing.json files, whose SHA-256 are in the sidecar"
)
LOG_SPAN = 100.0
ROW_IN = 0.15
"""Height per estimator row [in] of the bar and box figures."""
LABEL_CHARS = 30
"""Estimator tick labels are wrapped at this many characters (no word is split)."""
CHAR_IN = 0.6 * 8.0 / 72.0
"""Approximate width of one 8 pt DejaVu Sans character [in]."""


# --------------------------------------------------------------------------- figure 16
@dataclass(frozen=True)
class RunTiming:
    """Mean wall-clock time per event of every estimator of one run.

    Attributes:
        run: The run.
        mean_ms: ``mean_ms`` per estimator name (ms per consume() call).
        calls: ``calls`` per estimator name.
        source: The verified timing file.
    """

    run: RunSource
    mean_ms: Mapping[str, float]
    calls: Mapping[str, int]
    source: SourceFile


def read_timing(ctx: FigureContext, run: RunSource) -> RunTiming | None:
    """``estimator_timing.json`` of a run's estimation bundle (``None`` when absent)."""
    if not has_artifact(run, "estimation", TIMING_FILE):
        return None
    source = ctx.sources.verified(run, "estimation", TIMING_FILE)
    data = json.loads(source.path.read_text(encoding="utf-8"))
    mean: dict[str, float] = {}
    calls: dict[str, int] = {}
    for name, record in (data.get("estimators") or {}).items():
        value = record.get("mean_ms") if isinstance(record, dict) else None
        if value is not None and math.isfinite(float(value)):
            mean[str(name)] = float(value)
            calls[str(name)] = int(record.get("calls", 0))
    return RunTiming(run, mean, calls, source)


def _timings(ctx: FigureContext, runs: Sequence[RunSource]) -> list[RunTiming]:
    found = [read_timing(ctx, r) for r in runs]
    return [t for t in found if t is not None]


def _mean_ci(
    ctx: FigureContext, values: Sequence[float], *identity: object
) -> tuple[float, float | None, float | None]:
    from thesisim.evaluation.montecarlo import bootstrap_ci

    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, None, None
    if min(values) == max(values):
        return mean, mean, mean
    ci = bootstrap_ci(
        list(values),
        statistic="mean",
        level=ctx.options.ci_level,
        n_resamples=ctx.options.n_resamples,
        seed=ctx.stream_seed(*identity),
    )
    return mean, ci.lower, ci.upper


def _ci_text(ctx: FigureContext) -> str:
    return (
        f"Error bars: {ci_percent(ctx.options.ci_level)} percentile bootstrap confidence "
        "intervals of the mean over runs (thesisim.evaluation.montecarlo.bootstrap_ci, "
        f"statistic mean, {ctx.options.n_resamples} resamples, seeded figure streams); none "
        "below 2 runs"
    )


def wrap_labels(labels: Sequence[str]) -> list[str]:
    """Estimator labels wrapped at :data:`LABEL_CHARS` characters (no word is split)."""
    import textwrap

    return [
        textwrap.fill(t, LABEL_CHARS, break_on_hyphens=False, break_long_words=False)
        for t in labels
    ]


def _row_figure(labels: Sequence[str], n_panels: int) -> tuple[Figure, list[Axes]]:
    lines = max((t.count("\n") + 1 for t in labels), default=1)
    longest = max((len(x) for t in labels for x in t.split("\n")), default=1)
    wide = n_panels > 1 or CHAR_IN * longest > 1.6
    width: Literal["single", "double"] = "double" if wide else "single"
    w = figure_size(width)[0]
    row = ROW_IN + 0.11 * (lines - 1)
    fig = Figure(figsize=(w, 1.0 + row * len(labels)))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, n_panels, sharey=True, squeeze=False).ravel().tolist()
    return fig, axes


def _estimator_axis(ax: Axes, labels: Sequence[str]) -> None:
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)  # first name at the top
    ax.grid(axis="y", visible=False)


def _cost_bars(
    ctx: FigureContext,
    spec: FigureSpec,
    runs: Sequence[RunSource],
    timings: Sequence[RunTiming],
    figure_id: str,
    label: str,
    extra: Mapping[str, Any],
) -> RenderedFigure | None:
    names = [e.name for e in ctx.estimators if any(e.name in t.mean_ms for t in timings)]
    if not names:
        return None
    batch = ctx.sources.is_batch
    stats: dict[str, tuple[float, float | None, float | None, int]] = {}
    for name in names:
        values = [t.mean_ms[name] for t in timings if name in t.mean_ms]
        mean, low, high = (
            _mean_ci(ctx, values, figure_id, name) if batch else (values[0], None, None)
        )
        stats[name] = (mean, low, high, len(values))
    tick_labels = wrap_labels([ctx.styles[n].label for n in names])
    fig, (ax,) = _row_figure(tick_labels, 1)
    positions = range(len(names))
    for y, name in zip(positions, names, strict=True):
        style = ctx.styles[name]
        mean, low, high, _ = stats[name]
        ax.barh(y, mean, height=0.7, linewidth=0.6, **style.patch_kwargs())
        if low is not None and high is not None:
            ax.errorbar(
                [mean],
                [y],
                xerr=[[mean - low], [high - mean]],
                color="black",
                capsize=1.8,
                elinewidth=0.7,
                linestyle="none",
            )
    _estimator_axis(ax, tick_labels)
    means = [s[0] for s in stats.values()]
    positive = [m for m in means if m > 0]
    log = len(positive) >= 2 and max(positive) / min(positive) > LOG_SPAN
    if log:
        ax.set_xscale("log")
    ax.set_xlabel("Wall-clock time per input event (ms)\nmachine-dependent")
    missing = [e.name for e in ctx.estimators if e.name not in names]
    notes = [
        TIMING_NOTE,
        "Logarithmic time axis (means span more than two decades)" if log else "Linear axis",
    ]
    if missing:
        notes.append("No timing record in estimator_timing.json, not drawn: " + ", ".join(missing))
    ci_method = _ci_text(ctx) if batch else None
    n_counts = [s[3] for s in stats.values()]
    caption = build_caption(
        label=label,
        title=COST_TITLE,
        content=(
            "Mean wall-clock consume() time per input event of each estimator (one bar per "
            "estimator, alphabetical; colour and hatch identify the estimator)"
            + (", mean over the runs of the design point" if batch else ", one run")
        ),
        n=n_statement(len(runs)) + (f"; runs per bar {span_text(n_counts)}" if batch else ""),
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
            mode="compute time per event",
            machine_dependent=True,
            deterministic_given_inputs=True,
            values={
                n: dict(mean_ms=s[0], ci_low=s[1], ci_high=s[2], n_runs=s[3])
                for n, s in stats.items()
            },
            x_scale="log" if log else "linear",
            ci_level=ctx.options.ci_level if batch else None,
            n_resamples=ctx.options.n_resamples if batch else None,
            bootstrap_master_seed=ctx.master_seed if batch else None,
            **extra,
        ),
    )
    sources: list[SourceFile] = [t.source for t in timings]
    if batch:
        sources.append(ctx.sources.batch_file("batch_index.json"))
    return RenderedFigure(figure_id, fig, sources, meta, caption)


def is_cost_factor(factor: FactorInfo) -> bool:
    """Whether a factor sets a cost-scaling parameter (particle count or window length)."""
    if factor.alias == "particle_count":
        return True
    if factor.address is None:
        return False
    path = factor.address.split(":", 1)[-1].lower()
    last = path.split(".")[-1]
    return "particle" in path or "window" in last


def _cost_scaling(
    ctx: FigureContext,
    spec: FigureSpec,
    factor: FactorInfo,
    factors: Sequence[FactorInfo],
) -> RenderedFigure | None:
    slice_ = factor_slice(ctx.sources, factor, factors)
    if len(slice_) < 2:
        return None
    by_point = {dp: _timings(ctx, ctx.sources.runs_of(dp)) for _, dp in slice_}
    eligible = [
        e.name
        for e in ctx.estimators
        if any(e.name in t.mean_ms for ts in by_point.values() for t in ts)
    ]
    if not eligible:
        return None
    selection = select_series(ctx, eligible)
    figure_id = f"{COST_ID}_scaling_{factor.name}"
    series: dict[str, list[CurvePoint]] = {}
    for name in selection.drawn:
        points: list[CurvePoint] = []
        for level, dp in slice_:
            values = [t.mean_ms[name] for t in by_point[dp] if name in t.mean_ms]
            if not values:
                continue
            mean, low, high = _mean_ci(ctx, values, figure_id, dp, name)
            points.append(CurvePoint(level, dp, mean, low, high, len(values)))
        series[name] = points
    fig, layout = draw_factor_curves(
        ctx, factor, series, ylabel="Time per input event (ms)\nmachine-dependent"
    )
    runs = [r for _, dp in slice_ for r in ctx.sources.runs_of(dp)]
    notes = [
        TIMING_NOTE,
        "Design points: the baseline slice of "
        f"{factor.name} (every other factor at its baseline level, design "
        f"{design_kind(ctx.sources)}): "
        + ", ".join(f"{level_text(v)} (dp{dp:03d})" for v, dp in slice_),
    ]
    if selection.note():
        notes.append(str(selection.note()))
    ci_method = _ci_text(ctx).replace("Error bars", "Shaded bands / error bars")
    caption = build_caption(
        label=f"Figure 16 (scaling with {factor.name})",
        title=COST_TITLE,
        content=(
            "Mean over runs of each run's mean wall-clock consume() time per input event "
            f"versus the swept factor {factor.axis_label()}, one line per estimator"
        ),
        n=n_statement(len(runs), n_design_points=len(slice_)),
        ci_method=ci_method,
        notes=notes,
        **caption_flags(ctx, selection.drawn),
    )
    sources: list[SourceFile] = [t.source for ts in by_point.values() for t in ts]
    sources.append(ctx.sources.batch_file("batch_index.json"))
    meta = ctx.meta(
        spec,
        runs,
        estimators=selection.drawn,
        ci_method=ci_method,
        extra=dict(
            mode="compute-time scaling",
            machine_dependent=True,
            deterministic_given_inputs=True,
            factor=factor.name,
            slice=[dict(level=v, design_point=dp) for v, dp in slice_],
            x_scale=layout.x_scale,
            ci_level=ctx.options.ci_level,
            n_resamples=ctx.options.n_resamples,
            bootstrap_master_seed=ctx.master_seed,
            **selection.extra(),
        ),
    )
    return RenderedFigure(figure_id, fig, sources, meta, caption)


COST_ID = "fig16_cost"
COST_TITLE = "Computational cost: wall-clock time per input event per estimator"


@figure(
    id=COST_ID,
    number=16,
    title=COST_TITLE,
    applies_to="both",
    description="Time per input event per estimator (bars; batch: bootstrap CI over runs) "
    "and scaling with a swept particle count / window length",
)
def build_cost(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 16 (see module docstring)."""
    if not ctx.estimators:
        raise FigureNotApplicable("not applicable: no estimator selected")
    sources = ctx.sources
    with_timing = sum(1 for r in sources.runs if has_artifact(r, "estimation", TIMING_FILE))
    if not with_timing:
        raise FigureNotApplicable(
            f"not applicable: no {TIMING_FILE} in the estimation bundles (0 of "
            f"{sources.n_runs} run(s))"
        )
    out: list[RenderedFigure] = []
    if not sources.is_batch:
        timings = _timings(ctx, sources.runs)
        item = _cost_bars(ctx, spec, sources.runs, timings, COST_ID, "Figure 16", {})
        if item is not None:
            out.append(item)
    else:
        for point in sources.design_points:
            runs = sources.runs_of(point.index)
            timings = _timings(ctx, runs)
            if not timings:
                continue
            item = _cost_bars(
                ctx,
                spec,
                runs,
                timings,
                f"{COST_ID}_dp{point.index:03d}",
                f"Figure 16 ({point.label()})",
                dict(design_point=point.index, levels=dict(point.levels)),
            )
            if item is not None:
                out.append(item)
        factors = batch_factors(sources)
        for factor in factors:
            if is_cost_factor(factor):
                item = _cost_scaling(ctx, spec, factor, factors)
                if item is not None:
                    out.append(item)
    if not out:
        raise FigureNotApplicable("not applicable: no timing of the selected estimators")
    return out


# --------------------------------------------------------------------------- figure 17
RECOVERY_ID = "fig17_recovery"
RECOVERY_TITLE = "Recovery time after transitions and dropouts, and transition spike ratio"
EVENT_KINDS = ("transition", "dropout")
SPIKE = "transition_spike_ratio"


@dataclass
class _Recovery:
    values: dict[str, dict[str, list[float]]]
    never: dict[str, dict[str, int]]
    spikes: dict[str, list[float]]
    sources: list[SourceFile]
    n_events: dict[str, int]


def _load_recovery(ctx: FigureContext, runs: Sequence[RunSource], names: set[str]) -> _Recovery:
    data = _Recovery(
        values={k: {} for k in EVENT_KINDS},
        never={k: {} for k in EVENT_KINDS},
        spikes={},
        sources=[],
        n_events={k: 0 for k in EVENT_KINDS},
    )
    for run in runs:
        if has_artifact(run, "evaluation", EVENTS_FILE):
            table, source = read_table(
                ctx,
                run,
                "evaluation",
                EVENTS_FILE,
                ("estimator", "event_kind", "event", "onset_s", "recovery_time_s"),
            )
            data.sources.append(source)
            events: set[tuple[str, str, float]] = set()
            for i, name in enumerate(table["estimator"]):
                kind = str(table["event_kind"][i])
                if name not in names or kind not in EVENT_KINDS:
                    continue
                events.add((kind, str(table["event"][i]), float(table["onset_s"][i])))
                value = table["recovery_time_s"][i]
                if value is None or not math.isfinite(float(value)):
                    data.never[kind][name] = data.never[kind].get(name, 0) + 1
                else:
                    data.values[kind].setdefault(name, []).append(float(value))
            for kind, _, _ in events:
                data.n_events[kind] += 1
        metrics, source = read_table(
            ctx, run, "evaluation", "run_metrics.parquet", ("estimator", "scope_kind", SPIKE)
        )
        data.sources.append(source)
        for i, name in enumerate(metrics["estimator"]):
            value = metrics[SPIKE][i]
            if (
                name in names
                and metrics["scope_kind"][i] == "overall"
                and value is not None
                and math.isfinite(float(value))
            ):
                data.spikes.setdefault(str(name), []).append(float(value))
    return data


def _recovery_figure(
    ctx: FigureContext,
    spec: FigureSpec,
    runs: Sequence[RunSource],
    figure_id: str,
    label: str,
    design_point: int | None,
) -> RenderedFigure | None:
    names = [e.name for e in ctx.estimators]
    data = _load_recovery(ctx, runs, set(names))
    kinds = [k for k in EVENT_KINDS if data.values[k] or data.never[k]]
    summary: dict[str, Mapping[str, str]] = {}
    summary_source: SourceFile | None = None
    if ctx.sources.is_batch and ctx.sources.has_aggregate and design_point is not None:
        table, summary_source = read_summary(ctx.sources)
        summary = {
            n: table[(design_point, n, SPIKE)] for n in names if (design_point, n, SPIKE) in table
        }
    has_spike = bool(data.spikes)
    if not kinds and not has_spike:
        return None
    drawn = [
        n
        for n in names
        if any(n in data.values[k] or n in data.never[k] for k in kinds) or n in data.spikes
    ]
    n_panels = len(kinds) + int(has_spike)
    labels = wrap_labels([ctx.styles[n].label for n in drawn])
    fig, axes = _row_figure(labels, n_panels)
    notes: list[str] = []
    for ax, kind in zip(axes, kinds, strict=False):
        present = [(y, n) for y, n in enumerate(drawn) if data.values[kind].get(n)]
        if present:
            boxes = ax.boxplot(
                [data.values[kind][n] for _, n in present],
                positions=[y for y, _ in present],
                orientation="horizontal",
                widths=0.6,
                whis=1.5,
                patch_artist=True,
                manage_ticks=False,
                medianprops=dict(color="black", linewidth=1.0),
                flierprops=dict(marker="o", markersize=2.0, markeredgewidth=0.5),
                whiskerprops=dict(linewidth=0.6),
                capprops=dict(linewidth=0.6),
            )
            for patch, (_, name) in zip(boxes["boxes"], present, strict=True):
                kw = ctx.styles[name].patch_kwargs()
                patch.set_facecolor(kw["facecolor"])
                patch.set_edgecolor(kw["edgecolor"])
                patch.set_linewidth(0.6)
                if kw.get("hatch"):
                    patch.set_hatch(kw["hatch"])
        transform = ax.get_yaxis_transform()
        for y, name in enumerate(drawn):
            k = data.never[kind].get(name, 0)
            if k:
                total = k + len(data.values[kind].get(name, []))
                ax.text(
                    1.0,
                    y,
                    f"{k}/{total} n.r.",
                    transform=transform,
                    ha="right",
                    va="center",
                    fontsize=6.5,
                    color="#444444",
                )
        ax.set_xlabel("Recovery time (s)")
        ax.set_title(f"{kind.capitalize()}s ({data.n_events[kind]} event(s))", fontsize="medium")
        never = sum(data.never[kind].values())
        notes.append(
            f"{kind.capitalize()} panel: {data.n_events[kind]} distinct event(s) pooled over "
            f"the runs; {never} estimator-event(s) never recovered within the run, marked "
            "'k/n n.r.' and not plotted"
        )
    if has_spike:
        ax = axes[-1]
        for y, name in enumerate(drawn):
            values = data.spikes.get(name, [])
            if not values:
                continue
            style = ctx.styles[name]
            offsets = np.linspace(-0.2, 0.2, len(values)) if len(values) > 1 else np.zeros(1)
            ax.plot(
                values,
                y + offsets,
                marker=style.marker,
                linestyle="none",
                color=style.color,
                markeredgecolor=style.edgecolor,
                markersize=2.5,
                alpha=0.8,
            )
            row = summary.get(name)
            if row is not None:
                mean, low, high = (to_float(row[c]) for c in ("mean", "ci_low", "ci_high"))
                if mean is not None:
                    err = (
                        [[mean - low], [high - mean]]
                        if low is not None and high is not None
                        else None
                    )
                    ax.errorbar(
                        [mean],
                        [y],
                        xerr=err,
                        marker="D",
                        markersize=3.0,
                        color="black",
                        capsize=1.8,
                        elinewidth=0.7,
                        linestyle="none",
                    )
        ax.axvline(1.0, color="#777777", linestyle=":", linewidth=0.6)
        spikes = [v for vs in data.spikes.values() for v in vs]
        positive = [v for v in spikes if v > 0]
        if (
            len(positive) == len(spikes)
            and len(positive) >= 2
            and max(positive) / min(positive) > LOG_SPAN
        ):
            ax.set_xscale("log")
        ax.set_xlabel("Spike ratio (dimensionless)")
        ax.set_title("Spike ratio per run", fontsize="medium")
        notes.append(
            "Spike-ratio panel: one point per run (thesisloc TGT-003 transition_spike_ratio "
            "of run_metrics.parquet, overall scope; dotted line at 1)"
            + (
                "; black diamonds: the aggregate's mean over runs with its interval"
                if summary
                else ""
            )
        )
    _estimator_axis(axes[0], labels)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    missing = [n for n in names if n not in drawn]
    if missing:
        notes.append("No event or spike ratio, not drawn: " + ", ".join(missing))
    notes.append(
        "Boxes: quartiles and median; whiskers 1.5 IQR (Tukey); points beyond: single events"
    )
    ci_method = (
        summary_ci_method(list(summary.values())) + " (spike-ratio panel only); box plots "
        "show distributions, not intervals"
        if summary
        else None
    )
    caption = build_caption(
        label=label,
        title=RECOVERY_TITLE,
        content=(
            "Recovery time (s) after true transitions and scripted dropouts per estimator "
            "(from the end of the event window to the first output at or below the "
            "evaluation recovery threshold), one row per estimator in alphabetical order, "
            "and the per-run transition spike ratio"
        ),
        n=n_statement(len(runs)),
        ci_method=ci_method,
        notes=notes,
        **caption_flags(ctx, drawn),
    )
    sources = list(data.sources)
    if summary_source is not None and summary:
        sources.append(summary_source)
    meta = ctx.meta(
        spec,
        runs,
        estimators=drawn,
        ci_method=ci_method,
        extra=dict(
            mode="recovery box plots and spike ratio",
            design_point=design_point,
            panels=[*kinds, *(["spike_ratio"] if has_spike else [])],
            n_events=dict(data.n_events),
            never_recovered={k: dict(sorted(v.items())) for k, v in data.never.items()},
            recovery_counts={
                k: {n: len(v) for n, v in sorted(vals.items())} for k, vals in data.values.items()
            },
        ),
    )
    return RenderedFigure(figure_id, fig, sources, meta, caption)


@figure(
    id=RECOVERY_ID,
    number=17,
    title=RECOVERY_TITLE,
    applies_to="both",
    description="Box plots of recovery time after transitions / dropouts per estimator and "
    "the per-run transition spike ratio",
)
def build_recovery(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 17 (see module docstring)."""
    if not ctx.estimators:
        raise FigureNotApplicable("not applicable: no estimator selected")
    out: list[RenderedFigure] = []
    if not ctx.sources.is_batch:
        item = _recovery_figure(ctx, spec, ctx.sources.runs, RECOVERY_ID, "Figure 17", None)
        if item is not None:
            out.append(item)
    else:
        for point in ctx.sources.design_points:
            item = _recovery_figure(
                ctx,
                spec,
                ctx.sources.runs_of(point.index),
                f"{RECOVERY_ID}_dp{point.index:03d}",
                f"Figure 17 ({point.label()})",
                point.index,
            )
            if item is not None:
                out.append(item)
    if not out:
        raise FigureNotApplicable(
            "not applicable: no transition or dropout event and no transition spike ratio "
            "in the run(s) (the route never crosses a transition segment and no dropout is "
            "scripted)"
        )
    return out
