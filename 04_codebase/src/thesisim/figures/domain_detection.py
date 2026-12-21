"""Figures 11 and 15: transition detection, sensor availability and GNSS calibration.

Also the shared helpers of the per-run domain-diagnostic figures 9–15
(:func:`representative_run`, :func:`run_signals`, :func:`truth_bands`), imported by
``domain_filters`` and ``domain_radio``.

Inputs (one run; every artifact checked against its bundle manifest):

- **Figure 11** (``fig11_detection``): detector posteriors and decisions of
  ``detector_outputs.parquet`` (read through ``thesisim.render.signals.RunSignals``) and
  the M7 scores of ``detector_metrics.json`` (``thesisim.evaluation.metrics.
  detector_metrics``: confusion rows = true context, columns = decided context; a switch is
  false when its new label differs from the true context at the switch time; latency is
  the first output after a true change whose label is the new context, before the next
  change). Nothing is re-scored here: the drawn counts are the JSON values.
- **Figure 15a** (``fig15_availability``): the b_k availability mask, one row per sensor
  channel of the truth-free ``sensor_log.parquet`` (a report in the bin), GNSS split into
  reports and valid fixes, plus one row per S4 model (a valid output in the bin, from
  ``model_outputs.parquet``), on 0.5 s bins (the GUI availability-raster bin).
- **Figure 15b** (``fig15_gnss_calibration``): reported GNSS horizontal 1σ (per-axis RMS
  ``sqrt((P_xx + P_yy) / 2)`` of the ``source:gnss`` output covariance, the convention of
  the GUI panels) against the scored true horizontal error of the same output
  (``error_series.parquet``). Reference lines are the Rayleigh median and 95 % quantile
  ``r = σ sqrt(-2 ln(1 - q))``, i.e. what an isotropic Gaussian with that per-axis σ would
  give; they are references, not a test.

Batches: these figures need per-run heavy logs, so they apply to single runs and to
``log_level: full`` batches, where they draw one **representative run** (the first
completed run in plan order: lowest design point, first replicate; stated in caption and
sidecar). Summary batches are skipped with "needs log_level full". Synthetic E0 only.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from thesisim.core.errors import ConfigError
from thesisim.figures.captions import build_caption, n_statement
from thesisim.figures.registry import (
    FigureContext,
    FigureNotApplicable,
    FigureSpec,
    RenderedFigure,
    figure,
)
from thesisim.figures.sources import RunSource, SourceFile
from thesisim.figures.style import (
    OKABE_ITO_ORDER,
    SegmentInterval,
    add_segment_bands,
    figure_size,
    segment_intervals,
)
from thesisim.render.scene import FloatArray

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from thesisim.render.signals import RunSignals

CONTEXTS = ("indoor", "transition", "outdoor")
"""Context classes of the detectors and the M7 scorer (same order as ``STATES``)."""
CONTEXT_COLORS: Mapping[str, str] = {
    "indoor": OKABE_ITO_ORDER[0],
    "transition": OKABE_ITO_ORDER[3],
    "outdoor": OKABE_ITO_ORDER[5],
}
"""Line colours of the context probabilities (Okabe–Ito blue, reddish purple, orange)."""
CONTEXT_LINESTYLES: Mapping[str, Any] = {"indoor": "-", "transition": "-.", "outdoor": ":"}
CONTEXT_HATCHES: Mapping[str, str] = {"indoor": "", "transition": "///", "outdoor": "..."}
SHORT_CONTEXT: Mapping[str, str] = {
    "indoor": "indoor",
    "transition": "trans.",
    "outdoor": "outdoor",
}
"""Tick text of the confusion-matrix classes."""
SERIES_HATCHES = ("", "///", "...", "xxx", "\\\\\\", "ooo")
"""Redundant patch encoding of categorical series that have no estimator style."""
AVAILABILITY_BIN_S = 0.5
"""Availability-raster bin [s] (equal to the GUI ``AvailabilityPanel`` bin)."""
RAYLEIGH_QUANTILES = (0.5, 0.95)
"""Reference quantiles of the calibration plot."""
GNSS_SOURCE = "source:gnss"
DEGENERATE = "degenerate_vote"
FULL_LOGS = ("full_logs",)


# ============================================================================ shared helpers
def representative_run(ctx: FigureContext) -> RunSource:
    """The run a per-run figure draws: the only run, or the first in plan order of a batch.

    Plan order is (design point, replicate, run id), so the choice never depends on run
    outcomes or completion order.
    """
    return min(ctx.sources.runs, key=lambda r: (r.design_point, r.replicate, r.run_id))


def scope_note(ctx: FigureContext, run: RunSource) -> list[str]:
    """Caption note naming the representative run of a batch (empty for a single run)."""
    if not ctx.sources.is_batch:
        return []
    return [
        f"Per-run diagnostic of one representative run, {run.run_id} (design point "
        f"dp{run.design_point:03d}, replicate {run.replicate}: the first completed run in "
        f"plan order) of a batch of {ctx.sources.n_runs} runs; nothing is aggregated over runs"
    ]


def scope_extra(ctx: FigureContext, run: RunSource) -> dict[str, Any]:
    """Sidecar facts of the drawn run."""
    return dict(
        representative_run=run.run_id,
        representative_rule="first completed run in plan order (design point, replicate, id)"
        if ctx.sources.is_batch
        else "single run",
        design_point=run.design_point,
        replicate=run.replicate,
        levels=dict(run.levels),
    )


@contextlib.contextmanager
def readable(what: str) -> Iterator[None]:
    """Turn I/O and Arrow decoding errors of ``what`` into a recorded :class:`ConfigError`."""
    import pyarrow as pa  # type: ignore[import-untyped]

    try:
        yield
    except (OSError, pa.ArrowException, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"{what}: unreadable input ({exc})") from exc


_SIGNALS: dict[tuple[str, ...], RunSignals] = {}
_SIGNALS_MAX = 4


def run_signals(ctx: FigureContext, run: RunSource) -> RunSignals:
    """``thesisim.render.signals.load_signals`` of one run (hash-verified; cached).

    The cache key holds the bundle paths and the manifest-verified hashes of the sensor
    log and estimator outputs, so a changed bundle is never served from the cache.

    Raises:
        ConfigError: a bundle or artifact is missing, unreadable or fails verification.
    """
    from thesisim.render.signals import load_signals

    for stage in ("sensors", "estimation"):
        if stage not in run.bundles:
            raise ConfigError(f"Run {run.run_id}: no {stage} bundle")
    key = (
        str(run.bundles["sensors"]),
        str(run.bundles["estimation"]),
        str(run.bundles.get("models", "")),
        ctx.sources.verified(run, "sensors", "sensor_log.parquet").sha256,
        ctx.sources.verified(run, "estimation", "estimator_outputs.parquet").sha256,
    )
    cached = _SIGNALS.get(key)
    if cached is not None:
        return cached
    with readable(f"per-run logs of run {run.run_id}"):
        signals = load_signals(
            run.bundles["sensors"], run.bundles["estimation"], run.bundles.get("models")
        )
    while len(_SIGNALS) >= _SIGNALS_MAX:
        _SIGNALS.pop(next(iter(_SIGNALS)))
    _SIGNALS[key] = signals
    return signals


def truth_bands(
    ctx: FigureContext, run: RunSource
) -> tuple[list[SegmentInterval], SourceFile | None, float]:
    """Truth segment bands of a run, the truth-log source and the last truth time [s].

    Returns no bands (and ``None``) when the run has no truth log.
    """
    if not run.has_truth:
        return [], None, math.nan
    with readable(f"truth log of run {run.run_id}"):
        table, source = ctx.sources.read_parquet(
            run, "sensors", "truth_log.parquet", ["time_s", "segment_label"]
        )
        times = table.column("time_s").to_numpy(zero_copy_only=False).astype(np.float64)
        labels = [str(s) for s in table.column("segment_label").to_pylist()]
    if not times.size:
        return [], source, math.nan
    return segment_intervals(times.tolist(), labels), source, float(times[-1])


def bands_note(bands: Sequence[SegmentInterval]) -> str:
    """Caption sentence describing the segment bands."""
    if not bands:
        return "No truth log, so no segment bands"
    names = ", ".join(dict.fromkeys(b.label.replace("_", " ") for b in bands))
    return f"Shaded bands mark the truth segments ({names})"


def time_edges(times: FloatArray) -> FloatArray:
    """Causal cell edges [s]: epoch ``t_k`` covers ``[t_k, t_{k+1})`` (as a steps-post line);
    the last cell lasts the median epoch spacing (1 s for a single epoch)."""
    t = np.asarray(times, dtype=np.float64)
    if t.size == 0:
        return np.zeros(1)
    step = float(np.median(np.diff(t))) if t.size > 1 else 1.0
    return np.append(t, t[-1] + (step if step > 0 else 1.0))


def new_figure(width: str, height_in: float) -> Figure:
    """A constrained-layout ``Figure`` with an Agg canvas (no pyplot)."""
    w, h = figure_size("double" if width == "double" else "single", height_in=height_in)
    fig = Figure(figsize=(w, h))
    FigureCanvasAgg(fig)
    return fig


# ============================================================================ figure 11
@dataclass(frozen=True)
class DetectorTrace:
    """One detector's posterior timeline (``DetectorSeries`` content)."""

    name: str
    posterior_kind: str
    time: FloatArray
    posterior: FloatArray
    label: tuple[str, ...]


def detector_traces(signals: RunSignals, names: Sequence[str] | None = None) -> list[DetectorTrace]:
    """Detector timelines of ``signals`` in name order (``names``: subset)."""
    out = []
    for name in sorted(signals.detectors):
        if names is not None and name not in names:
            continue
        series = signals.detectors[name]
        out.append(
            DetectorTrace(name, series.posterior_kind, series.time, series.posterior, series.label)
        )
    return out


def decision_runs(time: FloatArray, labels: Sequence[str]) -> list[tuple[float, float, str]]:
    """Constant-decision intervals ``(start, end, label)`` [s]; a decision holds from its own
    epoch to the next one (causal), the last for the median epoch spacing (1 s if single)."""
    t = np.asarray(time, dtype=np.float64)
    if not t.size:
        return []
    step = float(np.median(np.diff(t))) if t.size > 1 else 1.0
    ends = np.append(t[1:], t[-1] + step)
    out: list[tuple[float, float, str]] = []
    for start, end, label in zip(t, ends, labels, strict=True):
        if out and out[-1][2] == label:
            out[-1] = (out[-1][0], float(end), label)
        else:
            out.append((float(start), float(end), label))
    return out


def draw_posteriors(
    fig: Figure, traces: Sequence[DetectorTrace], bands: Sequence[SegmentInterval], t_end: float
) -> list[Axes]:
    """Posterior timeline panels (one per detector) with a decision strip; returns axes."""
    axes = fig.subplots(len(traces), 1, sharex=True, squeeze=False).ravel().tolist()
    for i, (ax, trace) in enumerate(zip(axes, traces, strict=True)):
        add_segment_bands(ax, bands, annotate=i == 0)
        for j, context in enumerate(CONTEXTS):
            ax.plot(
                trace.time,
                trace.posterior[:, j],
                color=CONTEXT_COLORS[context],
                linestyle=CONTEXT_LINESTYLES[context],
                linewidth=1.0,
                drawstyle="steps-post" if trace.posterior_kind == DEGENERATE else "default",
                label=f"P({context})",
                zorder=3,
            )
        for start, end, label in decision_runs(trace.time, trace.label):
            ax.broken_barh(
                [(start, end - start)],
                (-0.24, 0.14),
                facecolors=CONTEXT_COLORS.get(label, "#999999"),
                edgecolor="white",
                linewidth=0.3,
                hatch=CONTEXT_HATCHES.get(label, "") or None,
                zorder=3,
            )
        kind = (
            "degenerate one-hot vote, not a probability"
            if trace.posterior_kind == DEGENERATE
            else "posterior"
        )
        ax.set_title(f"{trace.name} ({kind})", loc="left")
        ax.set_ylim(-0.28, 1.12 if i == 0 and bands else 1.04)
        ax.set_yticks([-0.17, 0.0, 0.5, 1.0], ["decision", "0", "0.5", "1"])
        ax.set_ylabel("P(context)")
        if i < len(axes) - 1:
            ax.tick_params(labelbottom=False)
    starts = [float(t.time[0]) for t in traces if t.time.size]
    ends = [float(t.time[-1]) for t in traces if t.time.size]
    t0 = min([0.0, *starts])
    t1 = max([*ends, t_end if math.isfinite(t_end) else 0.0, t0 + 1.0])
    axes[-1].set_xlim(t0, t1)
    axes[-1].set_xlabel("Time (s)")
    handles: list[Line2D | Patch] = [
        Line2D([], [], color=CONTEXT_COLORS[c], linestyle=CONTEXT_LINESTYLES[c], label=f"P({c})")
        for c in CONTEXTS
    ]
    handles += [
        Patch(
            facecolor=CONTEXT_COLORS[c],
            hatch=CONTEXT_HATCHES[c] or None,
            edgecolor="white",
            label=f"decided {c}",
        )
        for c in CONTEXTS
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, handlelength=2.2)
    return axes


@dataclass(frozen=True)
class DetectorScores:
    """The M7 scores of one detector (``detector_metrics.json`` entry)."""

    name: str
    posterior_kind: str
    classes: tuple[str, ...]
    confusion: tuple[tuple[int, ...], ...]
    switches: int
    false_switches: int
    true_changes: int
    missed_changes: int
    latencies_s: tuple[float, ...]


def detector_scores(
    document: Mapping[str, Any], names: Sequence[str] | None = None
) -> list[DetectorScores]:
    """Parse ``detector_metrics.json`` (name order; ``names``: subset).

    Raises:
        ConfigError: an entry lacks the M7 fields.
    """
    out = []
    for name in sorted(document):
        if names is not None and name not in names:
            continue
        entry = document[name]
        try:
            confusion = entry["confusion"]
            out.append(
                DetectorScores(
                    name=str(name),
                    posterior_kind=str(entry.get("posterior_kind", "")),
                    classes=tuple(str(c) for c in confusion["classes"]),
                    confusion=tuple(
                        tuple(int(v) for v in row) for row in confusion["rows_true_columns_decided"]
                    ),
                    switches=int(entry["switches"]),
                    false_switches=int(entry["false_switches"]),
                    true_changes=int(entry["true_changes"]),
                    missed_changes=int(entry["missed_changes"]),
                    latencies_s=tuple(
                        float(x["latency_s"])
                        for x in entry.get("latencies", [])
                        if x.get("latency_s") is not None
                    ),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(
                f"detector_metrics.json: entry {name!r} is malformed ({exc})"
            ) from exc
    return out


def draw_scores(fig: Figure, scores: Sequence[DetectorScores]) -> dict[str, Any]:
    """Confusion matrices, latency histogram and switch counts; returns drawn values."""
    top, bottom = cast("Any", fig.subfigures(2, 1, height_ratios=[1.15, 1.0]))
    confusion_axes = top.subplots(1, len(scores), squeeze=False).ravel().tolist()
    matrix_cmap = ListedColormap(["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"])
    drawn: dict[str, Any] = {}
    image = None
    for ax, score in zip(confusion_axes, scores, strict=True):
        counts = np.asarray(score.confusion, dtype=np.float64)
        totals = counts.sum(axis=1, keepdims=True)
        fraction = np.divide(counts, totals, out=np.full_like(counts, np.nan), where=totals > 0)
        image = ax.imshow(
            np.ma.masked_invalid(fraction),
            cmap=matrix_cmap,
            vmin=0.0,
            vmax=1.0,
            aspect="equal",
        )
        for r in range(counts.shape[0]):
            for c in range(counts.shape[1]):
                value = int(counts[r, c])
                dark = math.isfinite(fraction[r, c]) and fraction[r, c] > 0.55
                ax.text(
                    c,
                    r,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize="small",
                    color="white" if dark else "black",
                )
        short = [SHORT_CONTEXT.get(c, c) for c in score.classes]
        ax.set_xticks(range(len(score.classes)), short)
        ax.set_yticks(range(len(score.classes)), short)
        ax.set_xlabel("Decided context")
        ax.set_title(score.name, loc="center")
        ax.grid(False)
        drawn[score.name] = dict(confusion=[list(row) for row in score.confusion])
    confusion_axes[0].set_ylabel("True context")
    if image is not None:
        top.colorbar(
            image, ax=confusion_axes, label="Row fraction (count shown)", shrink=0.85, pad=0.02
        )
    latency_ax, switch_ax = bottom.subplots(1, 2)
    values = [np.asarray(s.latencies_s, dtype=np.float64) for s in scores]
    colors = [OKABE_ITO_ORDER[i % len(OKABE_ITO_ORDER)] for i in range(len(scores))]
    found = [v for v in values if v.size]
    if found:
        pooled = np.concatenate(found)
        high = float(pooled.max()) if pooled.size else 1.0
        bins = np.linspace(0.0, max(high, 1.0) * 1.05, 11)
        present = [i for i, v in enumerate(values) if v.size]
        _, _, patches = latency_ax.hist(
            [values[i] for i in present],
            bins=bins,
            color=[colors[i] for i in present],
            label=[scores[i].name for i in present],
            edgecolor="black",
            linewidth=0.4,
        )
        containers = patches if len(present) > 1 else [patches]
        for k, group in enumerate(containers):
            for patch in group:
                patch.set_hatch(SERIES_HATCHES[present[k] % len(SERIES_HATCHES)] or None)
        latency_ax.legend(fontsize="small")
        latency_ax.set_ylabel("Context changes (count)")
    else:
        changes = max((s.true_changes for s in scores), default=0)
        latency_ax.text(
            0.5,
            0.5,
            f"No detected context change\n(true changes in the scored horizon: {changes})",
            transform=latency_ax.transAxes,
            ha="center",
            va="center",
            fontsize="small",
        )
        latency_ax.set_yticks([])
        latency_ax.grid(False)
    latency_ax.set_xlabel("Detection latency (s)")
    latency_ax.set_title("Detection latency", loc="center")
    kinds = ("switches", "false switches", "missed changes")
    width = 0.8 / max(len(kinds), 1)
    x = np.arange(len(scores), dtype=np.float64)
    for k, kind in enumerate(kinds):
        heights = [
            float(s.switches if k == 0 else s.false_switches if k == 1 else s.missed_changes)
            for s in scores
        ]
        bars = switch_ax.bar(
            x + (k - (len(kinds) - 1) / 2) * width,
            heights,
            width=width,
            color=OKABE_ITO_ORDER[(k + 4) % len(OKABE_ITO_ORDER)],
            edgecolor="black",
            linewidth=0.4,
            hatch=SERIES_HATCHES[k] or None,
            label=kind,
        )
        switch_ax.bar_label(bars, fmt="%d", fontsize="x-small", padding=1)
    switch_ax.set_xticks(x, [s.name for s in scores])
    switch_ax.set_ylabel("Count (decisions)")
    switch_ax.set_title("Decision switches", loc="center")
    switch_ax.legend(fontsize="small")
    top_y = max(
        [1.0] + [float(max(s.switches, s.false_switches, s.missed_changes)) for s in scores]
    )
    switch_ax.set_ylim(0.0, top_y * 1.25)
    for score in scores:
        drawn[score.name].update(
            switches=score.switches,
            false_switches=score.false_switches,
            missed_changes=score.missed_changes,
            true_changes=score.true_changes,
            latencies_s=list(score.latencies_s),
        )
    return drawn


@figure(
    id="fig11_detection",
    number=11,
    title="Transition detection: detector posteriors, latency, confusion and switch counts",
    applies_to="both",
    requires=FULL_LOGS,
    description="Detector posterior timeline with decisions over truth segment bands; "
    "M7 confusion matrices, detection-latency histogram and switch / false-switch counts "
    "(one representative run of a full batch)",
)
def build_detection(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 11 (two figures: posterior timeline, M7 scores)."""
    run = representative_run(ctx)
    signals = run_signals(ctx, run)
    traces = detector_traces(signals)
    if not traces:
        raise FigureNotApplicable("not applicable: no context detector output in this run")
    detectors_src = ctx.sources.verified(run, "estimation", "detector_outputs.parquet")
    metrics_src = ctx.sources.verified(run, "evaluation", "detector_metrics.json")
    with readable("detector_metrics.json"):
        document = json.loads(metrics_src.path.read_text(encoding="utf-8"))
    scores = detector_scores(document, [t.name for t in traces])
    bands, truth_src, t_end = truth_bands(ctx, run)
    truth = [truth_src] if truth_src is not None else []
    names = [t.name for t in traces]
    n_epochs = int(sum(t.time.size for t in traces))
    common = scope_note(ctx, run)
    degenerate = [t.name for t in traces if t.posterior_kind == DEGENERATE]

    timeline = new_figure("double", 0.95 * len(traces) + 0.75)
    draw_posteriors(timeline, traces, bands, t_end)
    notes = [bands_note(bands), *common]
    if degenerate:
        notes.append(
            "Rows of " + ", ".join(degenerate) + " carry a degenerate one-hot vote "
            "(posterior_kind degenerate_vote), not a calibrated probability"
        )
    caption_a = build_caption(
        label=f"Figure {spec.number}a",
        title="Context-detector posterior timeline",
        content=(
            "Posterior probability of the indoor, transition and outdoor contexts (lines; "
            "colour and line style identify the context) of each context detector versus "
            "time (s), with the detector decision as a strip below each panel (colour and "
            "hatch identify the decided context)"
        ),
        n=n_statement(1, n_samples=n_epochs, sample_unit="detector epochs"),
        ci_method=None,
        oracle_shown=False,
        oracle_available=ctx.oracle_available,
        dummy_shown=False,
        notes=notes,
    )
    meta_a = ctx.meta(
        spec,
        [run],
        estimators=(),
        n_samples=n_epochs,
        extra=dict(
            panel="posterior timeline",
            detectors=names,
            contexts=list(CONTEXTS),
            degenerate_vote=degenerate,
            segments=[b.label for b in bands],
            **scope_extra(ctx, run),
        ),
    )
    first = RenderedFigure(
        "fig11_detection_posterior", timeline, [detectors_src, *truth], meta_a, caption_a
    )

    if not scores:
        return [first]
    metrics_fig = new_figure("double", 3.6)
    drawn = draw_scores(metrics_fig, scores)
    changes = max(s.true_changes for s in scores)
    caption_b = build_caption(
        label=f"Figure {spec.number}b",
        title="Context-detector scores",
        content=(
            "Top: confusion matrix of each detector (rows true context, columns decided "
            "context; cell text is the count of scored epochs, shading the row fraction). "
            "Bottom left: histogram of detection latency (s) over true context changes. "
            "Bottom right: decision switches, false switches (new decision differs from the "
            "true context) and missed true changes per detector"
        ),
        n=n_statement(
            1,
            n_samples=int(sum(sum(sum(r) for r in s.confusion) for s in scores)),
            sample_unit="scored detector epochs",
        )
        + f"; {changes} true context change(s)",
        ci_method=None,
        oracle_shown=False,
        oracle_available=ctx.oracle_available,
        dummy_shown=False,
        notes=[
            "Values are the M7 scores of detector_metrics.json "
            "(thesisim.evaluation.metrics.detector_metrics), not recomputed",
            *common,
        ],
    )
    meta_b = ctx.meta(
        spec,
        [run],
        estimators=(),
        n_samples=int(sum(sum(sum(r) for r in s.confusion) for s in scores)),
        extra=dict(panel="M7 scores", scores=drawn, **scope_extra(ctx, run)),
    )
    second = RenderedFigure(
        "fig11_detection_metrics", metrics_fig, [metrics_src], meta_b, caption_b
    )
    return [first, second]


# ============================================================================ figure 15a
@dataclass(frozen=True)
class AvailabilityRow:
    """Report times of one channel (``label``) of the b_k mask."""

    label: str
    times: FloatArray


def availability_matrix(
    rows: Sequence[AvailabilityRow], t_end: float, bin_s: float = AVAILABILITY_BIN_S
) -> tuple[FloatArray, FloatArray]:
    """``(edges, mask)``: bins ``[k b, (k + 1) b)`` from 0 s and 1 where a report falls.

    Args:
        rows: Channels with their report times [s].
        t_end: Last time to cover [s].
        bin_s: Bin width [s].

    Returns:
        Bin edges (``n_bins + 1``) and a ``(len(rows), n_bins)`` 0/1 matrix.
    """
    n_bins = max(1, math.ceil(max(t_end, bin_s) / bin_s - 1e-9))
    edges = np.arange(n_bins + 1, dtype=np.float64) * bin_s
    mask = np.zeros((len(rows), n_bins))
    for i, row in enumerate(rows):
        t = np.asarray(row.times, dtype=np.float64)
        t = t[np.isfinite(t) & (t >= 0.0)]
        index = np.minimum((t // bin_s).astype(np.int64), n_bins - 1)
        mask[i, np.unique(index)] = 1.0
    return edges, mask


def _sensor_rows(ctx: FigureContext, run: RunSource) -> tuple[list[AvailabilityRow], SourceFile]:
    with readable(f"sensor log of run {run.run_id}"):
        table, source = ctx.sources.read_parquet(
            run, "sensors", "sensor_log.parquet", ["sensor", "report_time_s", "gnss"]
        )
        sensor = np.asarray(table.column("sensor").to_pylist(), dtype=object)
        times = table.column("report_time_s").to_numpy(zero_copy_only=False).astype(np.float64)
        gnss = table.column("gnss").to_pylist()
    rows = []
    order = (
        "accelerometer",
        "gyroscope",
        "magnetometer",
        "step_detector",
        "pdr",
        "ble",
        "wifi",
        "gnss",
    )
    present = [s for s in order if s in set(sensor.tolist())]
    present += sorted(set(sensor.tolist()) - set(order))
    for name in present:
        sel = sensor == name
        rows.append(AvailabilityRow(f"{name} report", times[sel]))
        if name == "gnss":
            valid = np.asarray(
                [bool(g and g.get("valid")) for g, s in zip(gnss, sensor, strict=True) if s == name]
            )
            rows.append(AvailabilityRow("gnss valid fix", times[sel][valid]))
    return rows, source


def draw_availability(
    fig: Figure,
    rows: Sequence[AvailabilityRow],
    bands: Sequence[SegmentInterval],
    t_end: float,
) -> tuple[FloatArray, FloatArray]:
    """Segment strip above a 0/1 raster (rows = channels); returns ``(edges, mask)``."""
    edges, mask = availability_matrix(rows, t_end)
    strip, ax = fig.subplots(
        2, 1, sharex=True, gridspec_kw=dict(height_ratios=[0.22, max(1.0, 0.16 * len(rows))])
    )
    add_segment_bands(strip, bands, annotate=True)
    strip.set_yticks([])
    strip.grid(False)
    strip.set_ylim(0.0, 1.0)
    strip.tick_params(labelbottom=False, bottom=False)
    strip.spines["left"].set_visible(False)
    strip.spines["bottom"].set_visible(False)
    cmap = ListedColormap(["#ffffff", "#08306b"])
    ax.pcolormesh(
        edges,
        np.arange(len(rows) + 1, dtype=np.float64),
        mask,
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        shading="flat",
        rasterized=mask.size > 20_000,
    )
    ax.set_yticks(np.arange(len(rows)) + 0.5, [r.label for r in rows])
    ax.set_ylim(len(rows), 0)
    ax.set_xlim(float(edges[0]), float(edges[-1]))
    ax.set_xlabel("Time (s)")
    ax.grid(False)
    for i in range(1, len(rows)):
        ax.axhline(i, color="#bbbbbb", linewidth=0.3)
    fractions = mask.mean(axis=1) if mask.shape[1] else np.zeros(len(rows))
    secondary = ax.secondary_yaxis("right")
    secondary.set_yticks(np.arange(len(rows)) + 0.5, [f"{100 * f:.0f} %" for f in fractions])
    secondary.set_ylabel("Bins with a report")
    fig.legend(
        handles=[
            Patch(facecolor="#08306b", label="b_k = 1 (report or valid output in the bin)"),
            Patch(facecolor="#ffffff", edgecolor="#777777", label="b_k = 0"),
        ],
        loc="outside lower center",
        ncols=2,
    )
    return edges, mask


@figure(
    id="fig15_availability",
    number=15,
    title="Sensor availability raster (b_k mask)",
    applies_to="both",
    requires=FULL_LOGS,
    description="b_k availability mask per sensor channel and S4 model on 0.5 s bins over "
    "truth segment bands (one representative run of a full batch)",
)
def build_availability(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 15a (see module docstring)."""
    run = representative_run(ctx)
    rows, sensor_src = _sensor_rows(ctx, run)
    sources = [sensor_src]
    if "models" in run.bundles:
        signals = run_signals(ctx, run)
        dummies = set(run.dummy_models)
        for name, series in sorted(signals.models.items()):
            tag = " [DUMMY]" if name in dummies else ""
            rows.append(AvailabilityRow(f"model {name}{tag} valid", series.time[series.valid]))
        if signals.models:
            sources.append(ctx.sources.verified(run, "models", "model_outputs.parquet"))
    if not rows:
        raise FigureNotApplicable("not applicable: the sensor log of this run has no report")
    bands, truth_src, t_last = truth_bands(ctx, run)
    if truth_src is not None:
        sources.append(truth_src)
    reported = [float(np.max(r.times)) for r in rows if r.times.size]
    t_end = max([t_last if math.isfinite(t_last) else 0.0, *reported, AVAILABILITY_BIN_S])
    fig = new_figure("double", 0.17 * len(rows) + 1.25)
    edges, mask = draw_availability(fig, rows, bands, t_end)
    fractions = {r.label: float(f) for r, f in zip(rows, mask.mean(axis=1), strict=True)}
    caption = build_caption(
        label=f"Figure {spec.number}a",
        title=spec.title,
        content=(
            f"Availability mask b_k per channel on {AVAILABILITY_BIN_S:g} s bins versus time "
            "(s): a filled cell means at least one report of that sensor channel in the "
            "truth-free sensor log (GNSS also split into reports and valid fixes), or at least "
            "one valid output of that S4 model, in the bin; the right axis gives the fraction "
            "of bins with a report"
        ),
        n=n_statement(1, n_samples=len(rows), sample_unit="channels") + f" on {mask.shape[1]} bins",
        ci_method=None,
        oracle_shown=False,
        oracle_available=ctx.oracle_available,
        dummy_shown=any("[DUMMY]" in r.label for r in rows),
        notes=[bands_note(bands), *scope_note(ctx, run)],
    )
    meta = ctx.meta(
        spec,
        [run],
        estimators=(),
        n_samples=len(rows),
        extra=dict(
            bin_s=AVAILABILITY_BIN_S,
            n_bins=int(mask.shape[1]),
            t_end_s=float(edges[-1]),
            rows=[r.label for r in rows],
            fraction_of_bins=fractions,
            segments=[b.label for b in bands],
            **scope_extra(ctx, run),
        ),
    )
    return [RenderedFigure("fig15_availability", fig, sources, meta, caption)]


# ============================================================================ figure 15b
def _sigma(covariance: Any) -> float:
    """Per-axis RMS horizontal 1σ ``sqrt((P_xx + P_yy) / 2)`` [m] of a flat covariance."""
    if covariance is None or len(covariance) < 4:
        return math.nan
    side = int(round(len(covariance) ** 0.5))
    if side * side != len(covariance):
        return math.nan
    cov = np.asarray(covariance, dtype=np.float64).reshape(side, side)
    return float(np.sqrt(max(cov[0, 0] + cov[1, 1], 0.0) / 2.0))


def rayleigh_factor(quantile: float) -> float:
    """``sqrt(-2 ln(1 - q))``: quantile of the error radius per unit per-axis σ."""
    return math.sqrt(-2.0 * math.log(1.0 - quantile))


def gnss_pairs(
    outputs: Mapping[str, Sequence[Any]], errors: Mapping[str, Sequence[Any]]
) -> tuple[FloatArray, FloatArray, FloatArray, int]:
    """Match valid ``source:gnss`` outputs to their scored errors by output time.

    Args:
        outputs: Columns ``estimator``, ``time_s``, ``valid``, ``covariance_m2`` of
            ``estimator_outputs.parquet``.
        errors: Columns ``estimator``, ``time_s``, ``error_m`` of ``error_series.parquet``.

    Returns:
        ``(time_s, sigma_m, error_m, unscored)``: matched fixes and the number of valid fixes
        without a finite score (outside the truth horizon or without a covariance).
    """
    scored = {
        float(t): float(e)
        for n, t, e in zip(errors["estimator"], errors["time_s"], errors["error_m"], strict=True)
        if n == GNSS_SOURCE and e is not None and math.isfinite(float(e))
    }
    times, sigmas, errs = [], [], []
    unscored = 0
    for name, t, valid, cov in zip(
        outputs["estimator"],
        outputs["time_s"],
        outputs["valid"],
        outputs["covariance_m2"],
        strict=True,
    ):
        if name != GNSS_SOURCE or not valid:
            continue
        sigma = _sigma(cov)
        if float(t) not in scored or not math.isfinite(sigma):
            unscored += 1
            continue
        times.append(float(t))
        sigmas.append(sigma)
        errs.append(scored[float(t)])
    order = np.argsort(np.asarray(times), kind="stable")
    return (
        np.asarray(times, dtype=np.float64)[order],
        np.asarray(sigmas, dtype=np.float64)[order],
        np.asarray(errs, dtype=np.float64)[order],
        unscored,
    )


@figure(
    id="fig15_gnss_calibration",
    number=15,
    title="GNSS reported horizontal accuracy versus true horizontal error",
    applies_to="both",
    requires=FULL_LOGS,
    description="Reported GNSS 1-sigma versus scored true error per valid fix with Rayleigh "
    "median / 95 % reference lines (one representative run of a full batch)",
)
def build_gnss_calibration(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 15b (see module docstring)."""
    run = representative_run(ctx)
    with readable(f"GNSS outputs of run {run.run_id}"):
        table, out_src = ctx.sources.read_parquet(
            run,
            "estimation",
            "estimator_outputs.parquet",
            ["estimator", "time_s", "valid", "covariance_m2"],
        )
        err_table, err_src = ctx.sources.read_parquet(
            run, "evaluation", "error_series.parquet", ["estimator", "time_s", "error_m"]
        )
    times, sigma, error, unscored = gnss_pairs(table.to_pydict(), err_table.to_pydict())
    if not times.size:
        raise FigureNotApplicable(
            "not applicable: no valid GNSS fix was scored in this run (the GNSS source has no "
            "valid output inside the truth horizon)"
        )
    fig = new_figure("single", 2.9)
    ax = fig.add_subplot()
    style = ctx.styles.styles.get(GNSS_SOURCE)
    color = style.color if style is not None else OKABE_ITO_ORDER[0]
    marker = style.marker if style is not None else "o"
    ax.scatter(
        sigma,
        error,
        s=9,
        color=color,
        marker=marker,
        edgecolors="black",
        linewidths=0.3,
        alpha=0.75,
        label=f"valid fixes (n = {times.size})",
        zorder=3,
        rasterized=times.size > 5_000,
    )
    span = np.array([0.0, float(sigma.max()) * 1.08 if sigma.max() > 0 else 1.0])
    within: dict[str, float] = {}
    for q, ls in zip(RAYLEIGH_QUANTILES, (":", "-."), strict=True):
        factor = rayleigh_factor(q)
        ax.plot(
            span,
            factor * span,
            color="#444444",
            linestyle=ls,
            linewidth=0.9,
            label=f"Rayleigh {100 * q:g} % quantile ({factor:.3f} σ)",
            zorder=2,
        )
        within[f"{q:g}"] = float(np.mean(error <= factor * sigma))
    ax.set_xlim(0.0, float(span[1]))
    ax.set_ylim(0.0, max(float(error.max()), float(rayleigh_factor(0.95) * span[1])) * 1.05)
    ax.set_xlabel("Reported horizontal 1σ (m)")
    ax.set_ylabel("True horizontal error (m)")
    ax.legend(loc="upper left", fontsize="small")
    notes = [
        "Reported 1σ is the per-axis RMS sqrt((P_xx + P_yy)/2) of the GNSS source covariance; "
        "the dotted and dash-dotted lines are the median and 95 % quantile of the error radius "
        "of an isotropic Gaussian with that per-axis σ (a reference, not a test); "
        f"{100 * within['0.5']:.0f} % and {100 * within['0.95']:.0f} % of the fixes lie on "
        "or below them",
        *scope_note(ctx, run),
    ]
    if unscored:
        notes.append(f"{unscored} valid fix(es) without a finite score are not drawn")
    caption = build_caption(
        label=f"Figure {spec.number}b",
        title=spec.title,
        content=(
            "True horizontal error (m) of each valid GNSS fix of the run against the "
            "horizontal 1σ the receiver reported with it (m), one marker per fix"
        ),
        n=n_statement(1, n_samples=int(times.size), sample_unit="valid GNSS fixes"),
        ci_method=None,
        oracle_shown=False,
        oracle_available=ctx.oracle_available,
        dummy_shown=False,
        notes=notes,
    )
    meta = ctx.meta(
        spec,
        [run],
        estimators=(GNSS_SOURCE,),
        n_samples=int(times.size),
        extra=dict(
            sigma_definition="sqrt((P_xx + P_yy) / 2) of the source:gnss output covariance",
            rayleigh_quantiles={f"{q:g}": rayleigh_factor(q) for q in RAYLEIGH_QUANTILES},
            fraction_within=within,
            unscored_valid_fixes=unscored,
            **scope_extra(ctx, run),
        ),
    )
    return [RenderedFigure("fig15_gnss_calibration", fig, [out_src, err_src], meta, caption)]
