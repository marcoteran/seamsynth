"""Figures 12–14: EQ-008/EQ-009 fusion diagnostics, IMM mode probabilities, factor graph.

Inputs (one run; every artifact checked against its bundle manifest):

- **Figure 12** (``fig12_mfkf``, one figure per fusion filter with EQ-008/EQ-009 rows):
  ``observability_diagnostics.parquet`` — per fusion epoch and local filter the correction
  factor ``γ_i``, the degree of observability ``D_j`` per state component (EQ-008), the
  fallback flag and the availability mask (``active``) — exactly the rows
  ``thesisim.render.scene.GammaSeries`` reads; state-component names come from
  ``estimator_specs.json``. EQ-008/EQ-009 is adopted from the Neusypin-school lineage, never
  owned; the figures display the logged diagnostics and make no statement about the
  criterion.
- **Figure 12, probe** (``fig12_mfkf_probe``): ``γ_i`` of a filter and of its
  representation-probe twin (``<arm> [probe <tag>]``), labelled as an illustration — not
  thesis evidence; see SCIENTIFIC_FREEZE.md. It is not a finding.
- **Figure 13** (``fig13_imm``): mode probabilities of every multiple-model estimator from
  the ``diagnostics`` column of ``estimator_outputs.parquet``
  (``thesisim.render.signals.ModeSeries``).
- **Figure 14** (``fig14_factor_graph``): fixed-lag window diagnostics
  (``thesisim.render.signals.GraphSeries``: nodes in the window, cumulative marginalised
  nodes, factors in the window by type, total robust cost after the solve and the
  robust-weighted whitened squared residual per factor type, ``residual_cost``, whose types
  add up to the total) and the scored horizontal error of the filtering layer ``<name>``
  and the smoothed layer ``<name> (smoothed)`` (``error_series.parquet``). Bundles written
  before the per-type residuals were logged draw the total only (stated in the caption).

Per-run heavy logs: single runs and ``log_level: full`` batches (one representative run,
see ``domain_detection.representative_run``); summary batches are skipped with
"needs log_level full". Synthetic E0 only.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from thesisim.core.errors import ConfigError
from thesisim.estimation.interface import EQ_BOUNDARY
from thesisim.figures.captions import build_caption, n_statement
from thesisim.figures.domain_detection import (
    FULL_LOGS,
    bands_note,
    new_figure,
    readable,
    representative_run,
    run_signals,
    scope_extra,
    scope_note,
    time_edges,
    truth_bands,
)
from thesisim.figures.registry import (
    FigureContext,
    FigureNotApplicable,
    FigureSpec,
    RenderedFigure,
    figure,
)
from thesisim.figures.sources import RunSource, SourceFile
from thesisim.figures.style import OKABE_ITO_ORDER, TOL_BAD, SegmentInterval, add_segment_bands
from thesisim.render.scene import FloatArray

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from thesisim.render.signals import GraphSeries

OBSERVABILITY = "observability_diagnostics.parquet"
PROBE_LABEL = "illustration — not thesis evidence; see SCIENTIFIC_FREEZE.md"
"""Label of representation-probe rows (``observability_diagnostics.parquet`` ``label``)."""
BASE = "base"
LINESTYLES = ("-", "-.", ":", (0, (3, 1, 1, 1, 1, 1)))
"""Non-dashed line styles (plain dashes stay reserved for ``[ORACLE]`` series)."""
MARKERS = ("o", "s", "^", "D", "v", "P", "*", "h")
D_DYNAMIC_RANGE = 1e-6
"""Colour range of the D_j heatmap: positive values below ``max(D) * 1e-6`` take the lowest
colour (colour-bar arrow) so round-off-sized values do not stretch the scale."""


def _category_style(index: int) -> dict[str, Any]:
    """Colour, line style and marker of the ``index``-th category (local filter, mode)."""
    return dict(
        color=OKABE_ITO_ORDER[index % len(OKABE_ITO_ORDER)],
        linestyle=LINESTYLES[(index // 2) % len(LINESTYLES)],
        marker=MARKERS[index % len(MARKERS)],
    )


def _markevery(n: int) -> int:
    return max(1, n // 12)


def _time_panel(ax: Axes, bands: Sequence[SegmentInterval], annotate: bool) -> None:
    add_segment_bands(ax, bands, annotate=annotate)


# ============================================================================ figure 12
@dataclass(frozen=True)
class LocalDiagnostics:
    """EQ-008/EQ-009 rows of one local filter, on the filter's fusion epochs.

    Attributes:
        local: Local filter name (``gnss``, ``ble`` ... or ``LF1`` ...).
        gamma: ``γ_i`` per epoch (NaN where not logged).
        d: ``D_j`` per epoch and state component, shape ``(epochs, components)``.
        active: Availability mask per epoch (1 active, 0 inactive, NaN not logged).
        fallback: Fallback flag per epoch (1, 0, NaN not logged).
    """

    local: str
    gamma: FloatArray
    d: FloatArray
    active: FloatArray
    fallback: FloatArray


@dataclass(frozen=True)
class FusionDiagnostics:
    """EQ-008/EQ-009 diagnostics of one fusion filter (one representation).

    Attributes:
        estimator: Estimator (layer) name.
        representation: ``base`` or ``probe:<kind>:<branch>:<scale>``.
        label: Row label (frozen-boundary text, or the probe illustration label).
        time: Sorted fusion epochs [s].
        locals: Local filters in name order.
    """

    estimator: str
    representation: str
    label: str
    time: FloatArray
    locals: tuple[LocalDiagnostics, ...]

    @property
    def probe(self) -> bool:
        """Representation-probe twin (illustration only)."""
        return self.representation != BASE

    @property
    def n_components(self) -> int:
        """Number of state components with a ``D_j`` column."""
        return max((loc.d.shape[1] for loc in self.locals), default=0)


def _float(value: Any) -> float:
    return math.nan if value is None else float(value)


def fusion_diagnostics(columns: Mapping[str, Sequence[Any]]) -> dict[str, FusionDiagnostics]:
    """Group ``observability_diagnostics.parquet`` columns by estimator.

    Args:
        columns: ``estimator``, ``representation``, ``time_s``, ``local``, ``active``,
            ``D``, ``gamma``, ``fallback``, ``label`` (``pyarrow.Table.to_pydict()``).

    Returns:
        One entry per estimator name (its representation is the one of its rows).

    Raises:
        ConfigError: a column is missing, or one estimator mixes representations.
    """
    needed = ("estimator", "representation", "time_s", "local", "active", "D", "gamma")
    missing = [c for c in needed if c not in columns]
    if missing:
        raise ConfigError(f"{OBSERVABILITY}: missing column(s) {missing}")
    n = len(columns["estimator"])
    labels = columns.get("label", [""] * n)
    fallback = columns.get("fallback", [None] * n)
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(columns["estimator"]):
        groups.setdefault(str(name), []).append(i)
    out: dict[str, FusionDiagnostics] = {}
    for name, rows in sorted(groups.items()):
        reps = {str(columns["representation"][i]) for i in rows}
        if len(reps) != 1:
            raise ConfigError(f"{OBSERVABILITY}: {name} mixes representations {sorted(reps)}")
        times = np.unique(np.asarray([float(columns["time_s"][i]) for i in rows]))
        index = {float(t): k for k, t in enumerate(times)}
        width = max((len(columns["D"][i]) for i in rows if columns["D"][i] is not None), default=0)
        by_local: dict[str, list[int]] = {}
        for i in rows:
            by_local.setdefault(str(columns["local"][i]), []).append(i)
        locs = []
        for local, items in sorted(by_local.items()):
            gamma = np.full(times.size, np.nan)
            active = np.full(times.size, np.nan)
            fall = np.full(times.size, np.nan)
            d = np.full((times.size, width), np.nan)
            for i in items:
                k = index[float(columns["time_s"][i])]
                gamma[k] = _float(columns["gamma"][i])
                active[k] = _float(columns["active"][i])
                fall[k] = _float(fallback[i])
                values = columns["D"][i]
                if values is not None and len(values):
                    d[k, : len(values)] = np.asarray(values, dtype=np.float64)
            locs.append(LocalDiagnostics(local, gamma, d, active, fall))
        out[name] = FusionDiagnostics(
            estimator=name,
            representation=reps.pop(),
            label=str(labels[rows[0]] or ""),
            time=times,
            locals=tuple(locs),
        )
    return out


def _state_names(ctx: FigureContext, run: RunSource, name: str, width: int) -> list[str]:
    """State-component names of ``name`` from ``estimator_specs.json`` (or ``j = 1..n``)."""
    try:
        source = ctx.sources.verified(run, "estimation", "estimator_specs.json")
        with readable("estimator_specs.json"):
            specs = json.loads(source.path.read_text(encoding="utf-8"))
        state = specs.get(name, {}).get("state", [])
        names = [str(s["name"]) for s in state]
    except (ConfigError, AttributeError, KeyError, TypeError):
        names = []
    if len(names) != width:
        return [f"j={j + 1}" for j in range(width)]
    return names


def _base_name(probe_name: str) -> str:
    return probe_name.split(" [probe", 1)[0]


def _load_fusion(
    ctx: FigureContext, run: RunSource
) -> tuple[dict[str, FusionDiagnostics], SourceFile]:
    with readable(f"{OBSERVABILITY} of run {run.run_id}"):
        table, source = ctx.sources.read_parquet(run, "estimation", OBSERVABILITY)
        columns = table.to_pydict()
    return fusion_diagnostics(columns), source


def draw_fusion(
    fig: Figure,
    diag: FusionDiagnostics,
    state_names: Sequence[str],
    bands: Sequence[SegmentInterval],
) -> dict[str, Any]:
    """γ_i lines, D_j heatmap and availability raster of one filter; returns drawn facts."""
    rows = [(loc.local, j) for loc in diag.locals for j in range(loc.d.shape[1])]
    heights = [1.3, max(1.0, 0.085 * len(rows)), max(0.45, 0.14 * len(diag.locals))]
    gamma_ax, d_ax, act_ax = fig.subplots(
        3, 1, sharex=True, gridspec_kw=dict(height_ratios=heights)
    )
    _time_panel(gamma_ax, bands, annotate=True)
    edges = time_edges(diag.time)
    for i, loc in enumerate(diag.locals):
        gamma_ax.plot(
            diag.time,
            loc.gamma,
            drawstyle="steps-post",
            linewidth=1.0,
            markersize=3.0,
            markevery=_markevery(diag.time.size),
            label=f"γ ({loc.local})",
            zorder=3,
            **_category_style(i),
        )
    fallback = np.zeros(diag.time.size, dtype=bool)
    for loc in diag.locals:
        fallback |= np.nan_to_num(loc.fallback, nan=0.0) > 0.5
    if fallback.any():
        gamma_ax.plot(
            diag.time[fallback],
            np.full(int(fallback.sum()), 1.07),
            linestyle="none",
            marker="v",
            color="black",
            markersize=3.0,
            label="fallback epoch",
            zorder=4,
        )
    gamma_ax.set_ylim(-0.03, 1.15)
    gamma_ax.set_ylabel("γ_i (dimensionless)")
    gamma_ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0), fontsize="small")
    gamma_ax.tick_params(labelbottom=False)
    matrix = np.full((len(rows), diag.time.size), np.nan)
    for r, (local, j) in enumerate(rows):
        loc = next(x for x in diag.locals if x.local == local)
        matrix[r] = loc.d[:, j]
    positive = matrix[np.isfinite(matrix) & (matrix > 0)]
    cmap = colormaps["viridis"].with_extremes(bad=TOL_BAD)
    masked = np.ma.masked_where(~(np.isfinite(matrix) & (matrix > 0)), matrix)
    if positive.size:
        low, high = float(positive.min()), float(positive.max())
        floor = max(low, high * D_DYNAMIC_RANGE)
        norm = LogNorm(vmin=floor, vmax=high if high > floor else floor * 10.0)
        mesh = d_ax.pcolormesh(
            edges,
            np.arange(len(rows) + 1, dtype=np.float64),
            masked,
            cmap=cmap,
            norm=norm,
            shading="flat",
            rasterized=masked.size > 20_000,
        )
        fig.colorbar(
            mesh,
            ax=d_ax,
            label="D_j (log scale)",
            pad=0.01,
            fraction=0.04,
            extend="min" if low < floor else "neither",
        )
    else:
        low = high = floor = math.nan
        d_ax.pcolormesh(
            edges,
            np.arange(len(rows) + 1, dtype=np.float64),
            np.zeros_like(matrix),
            cmap=ListedColormap([TOL_BAD]),
            shading="flat",
        )
    d_ax.set_yticks(
        np.arange(len(rows)) + 0.5,
        [f"{local}: {state_names[j] if j < len(state_names) else j + 1}" for local, j in rows],
        fontsize=6,
    )
    d_ax.set_ylim(len(rows), 0)
    d_ax.set_ylabel("Local: state component")
    d_ax.grid(False)
    for r in range(1, len(rows)):
        if rows[r][0] != rows[r - 1][0]:
            d_ax.axhline(r, color="white", linewidth=1.0)
    d_ax.tick_params(labelbottom=False)
    active = np.vstack([np.nan_to_num(loc.active, nan=0.0) for loc in diag.locals])
    act_ax.pcolormesh(
        edges,
        np.arange(len(diag.locals) + 1, dtype=np.float64),
        active,
        cmap=ListedColormap(["#ffffff", "#08306b"]),
        vmin=0.0,
        vmax=1.0,
        shading="flat",
    )
    act_ax.set_yticks(np.arange(len(diag.locals)) + 0.5, [loc.local for loc in diag.locals])
    act_ax.set_ylim(len(diag.locals), 0)
    act_ax.set_ylabel("Active")
    act_ax.set_xlabel("Time (s)")
    act_ax.grid(False)
    for r in range(1, len(diag.locals)):
        act_ax.axhline(r, color="#bbbbbb", linewidth=0.3)
    act_ax.set_xlim(float(edges[0]), float(edges[-1]))
    fig.legend(
        handles=[
            Patch(facecolor="#08306b", label="local filter active (availability mask 1)"),
            Patch(facecolor="#ffffff", edgecolor="#777777", label="inactive (0)"),
            Patch(facecolor=TOL_BAD, label="D_j = 0 or not logged"),
        ],
        loc="outside lower center",
        ncols=3,
    )
    return dict(
        locals=[loc.local for loc in diag.locals],
        state_components=list(state_names),
        epochs=int(diag.time.size),
        fallback_epochs=int(fallback.sum()),
        d_positive_range=[low, high] if positive.size else None,
        d_colour_floor=floor if positive.size else None,
        active_fraction={
            loc.local: float(np.nanmean(loc.active)) if np.isfinite(loc.active).any() else 0.0
            for loc in diag.locals
        },
    )


def _fusion_selection(
    ctx: FigureContext, diagnostics: Mapping[str, FusionDiagnostics], probe: bool
) -> list[FusionDiagnostics]:
    wanted = {e.name for e in ctx.estimators}
    return [d for name, d in diagnostics.items() if d.probe == probe and name in wanted]


@figure(
    id="fig12_mfkf",
    number=12,
    title="EQ-008/EQ-009 fusion diagnostics: γ_i and D_j over time with the availability mask",
    applies_to="both",
    requires=FULL_LOGS,
    description="Per fusion filter: correction factors γ_i, degree of observability D_j "
    "(log heatmap) and the local-filter availability mask (one representative run of a full "
    "batch)",
)
def build_fusion(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 12 (one figure per base-representation fusion filter)."""
    run = representative_run(ctx)
    diagnostics, obs_src = _load_fusion(ctx, run)
    chosen = _fusion_selection(ctx, diagnostics, probe=False)
    if not chosen:
        raise FigureNotApplicable(
            "not applicable: no selected fusion filter with EQ-008/EQ-009 diagnostics in this run"
        )
    bands, truth_src, _ = truth_bands(ctx, run)
    specs_src = ctx.sources.verified(run, "estimation", "estimator_specs.json")
    sources = [obs_src, specs_src, *([truth_src] if truth_src is not None else [])]
    out = []
    for diag in chosen:
        names = _state_names(ctx, run, diag.estimator, diag.n_components)
        n_rows = sum(loc.d.shape[1] for loc in diag.locals)
        fig = new_figure("double", 1.3 + max(1.0, 0.085 * n_rows) + 0.14 * len(diag.locals) + 1.0)
        drawn = draw_fusion(fig, diag, names, bands)
        caption = build_caption(
            label=f"Figure {spec.number} ({diag.estimator})",
            title="EQ-008/EQ-009 diagnostics of one fusion filter",
            content=(
                "Top: correction factor γ_i of each local filter versus time (s) (colour, "
                "marker and line style identify the local filter; triangles mark fallback "
                "epochs). Middle: degree of observability D_j (EQ-008) per local filter and "
                "state component as a logarithmic heatmap (grey: D_j = 0 or not logged; "
                "values below 1e-6 of the largest take the lowest colour; D_j depends on the "
                "state and measurement units). Bottom: availability "
                "mask of the local filters per fusion epoch"
            ),
            n=n_statement(1, n_samples=int(diag.time.size), sample_unit="fusion epochs")
            + f"; {len(diag.locals)} local filters",
            ci_method=None,
            oracle_shown=False,
            oracle_available=ctx.oracle_available,
            dummy_shown=False,
            notes=[
                EQ_BOUNDARY,
                "The panels show the logged diagnostics only; they are not an assessment of "
                "the criterion",
                bands_note(bands),
                *scope_note(ctx, run),
            ],
        )
        meta = ctx.meta(
            spec,
            [run],
            estimators=(diag.estimator,),
            n_samples=int(diag.time.size),
            extra=dict(
                representation=diag.representation,
                row_label=diag.label,
                boundary=EQ_BOUNDARY,
                **drawn,
                **scope_extra(ctx, run),
            ),
        )
        slug = _slug(diag.estimator)
        out.append(RenderedFigure(f"fig12_mfkf_{slug}", fig, sources, meta, caption))
    return out


def _slug(name: str) -> str:
    text = "".join(c if c.isalnum() else "_" for c in name.lower())
    while "__" in text:
        text = text.replace("__", "_")
    return text.strip("_")


def draw_probe(
    fig: Figure,
    base: FusionDiagnostics,
    probe: FusionDiagnostics,
    bands: Sequence[SegmentInterval],
) -> dict[str, float]:
    """γ_i of base and probe twin, one panel per local filter; returns max |Δγ_i|."""
    locs = [loc.local for loc in base.locals]
    ncols = 2 if len(locs) > 1 else 1
    nrows = math.ceil(len(locs) / ncols)
    axes = fig.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False).ravel().tolist()
    for extra in axes[len(locs) :]:
        extra.set_visible(False)
    tag = probe.estimator[len(base.estimator) :].strip()
    differences: dict[str, float] = {}
    for i, (ax, local) in enumerate(zip(axes, locs, strict=False)):
        _time_panel(ax, bands, annotate=i < ncols)
        b = next(x for x in base.locals if x.local == local)
        ax.plot(
            base.time,
            b.gamma,
            color=OKABE_ITO_ORDER[0],
            linestyle="-",
            marker="o",
            markersize=2.5,
            markevery=_markevery(base.time.size),
            drawstyle="steps-post",
            label="base representation",
            zorder=3,
        )
        p = next((x for x in probe.locals if x.local == local), None)
        if p is not None:
            ax.plot(
                probe.time,
                p.gamma,
                color=OKABE_ITO_ORDER[1],
                linestyle=":",
                marker="s",
                markersize=2.5,
                markevery=_markevery(probe.time.size),
                drawstyle="steps-post",
                label=f"{tag} twin (illustration)",
                zorder=4,
            )
            common = np.intersect1d(base.time, probe.time)
            if common.size:
                gb = b.gamma[np.searchsorted(base.time, common)]
                gp = p.gamma[np.searchsorted(probe.time, common)]
                diff = np.abs(gb - gp)
                differences[local] = float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0
        ax.set_title(f"local filter {local}", loc="left")
        ax.set_ylim(-0.03, 1.05)
        if i % ncols == 0:
            ax.set_ylabel("γ_i (dimensionless)")
        if i + ncols >= len(locs):
            ax.set_xlabel("Time (s)")
            ax.tick_params(labelbottom=True)
    fig.suptitle(f"{tag} illustration — not thesis evidence; see SCIENTIFIC_FREEZE.md")
    handles = [
        Line2D([], [], color=OKABE_ITO_ORDER[0], linestyle="-", marker="o", label="base"),
        Line2D(
            [],
            [],
            color=OKABE_ITO_ORDER[1],
            linestyle=":",
            marker="s",
            label=f"{tag} twin (illustration, not evidence)",
        ),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2)
    return differences


@figure(
    id="fig12_mfkf_probe",
    number=12,
    title="Representation-probe illustration of the EQ-008/EQ-009 correction factors",
    applies_to="both",
    requires=FULL_LOGS,
    description="[probe] illustration (not thesis evidence; see SCIENTIFIC_FREEZE.md): γ_i "
    "of a fusion filter and of its representation-probe twin per local filter",
)
def build_probe(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of the figure 12 probe illustration (one figure per probe twin)."""
    run = representative_run(ctx)
    diagnostics, obs_src = _load_fusion(ctx, run)
    probes = _fusion_selection(ctx, diagnostics, probe=True)
    pairs = [
        (diagnostics[_base_name(p.estimator)], p)
        for p in probes
        if _base_name(p.estimator) in diagnostics
    ]
    if not pairs:
        raise FigureNotApplicable(
            "not applicable: no selected representation-probe twin with its base filter in this run"
        )
    bands, truth_src, _ = truth_bands(ctx, run)
    sources = [obs_src, *([truth_src] if truth_src is not None else [])]
    out = []
    for base, probe in pairs:
        nrows = math.ceil(len(base.locals) / (2 if len(base.locals) > 1 else 1))
        fig = new_figure("double", 1.25 * nrows + 0.95)
        differences = draw_probe(fig, base, probe, bands)
        caption = build_caption(
            label=f"Figure {spec.number}, probe ({probe.estimator})",
            title=f"[probe] {PROBE_LABEL}",
            content=(
                "Correction factor γ_i versus time (s) of each local filter of "
                f"{base.estimator} (solid, circles) and of its representation-probe twin "
                f"{probe.estimator} (dotted, squares), which reruns the same filter with a "
                "likelihood-preserving re-representation applied to what the weighting rule "
                f"sees ({probe.representation}); the fusion itself stays in the base "
                "representation"
            ),
            n=n_statement(1, n_samples=int(probe.time.size), sample_unit="fusion epochs"),
            ci_method=None,
            oracle_shown=False,
            oracle_available=ctx.oracle_available,
            dummy_shown=False,
            probe_shown=True,
            notes=[
                "This panel is an illustration of the frozen representation-sensitivity "
                "boundary; it is not a new result and not a finding",
                EQ_BOUNDARY,
                bands_note(bands),
                *scope_note(ctx, run),
            ],
        )
        meta = ctx.meta(
            spec,
            [run],
            estimators=(base.estimator, probe.estimator),
            n_samples=int(probe.time.size),
            extra=dict(
                illustration=True,
                row_label=probe.label,
                representation=probe.representation,
                base=base.estimator,
                max_abs_gamma_difference=differences,
                boundary=EQ_BOUNDARY,
                **scope_extra(ctx, run),
            ),
        )
        slug = _slug(probe.estimator)
        out.append(RenderedFigure(f"fig12_mfkf_probe_{slug}", fig, sources, meta, caption))
    return out


# ============================================================================ figure 13
@figure(
    id="fig13_imm",
    number=13,
    title="IMM mode probabilities over time",
    applies_to="both",
    requires=FULL_LOGS,
    description="Mode probabilities of each multiple-model estimator over truth segment bands "
    "(one representative run of a full batch)",
)
def build_imm(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 13: one panel per multiple-model estimator."""
    run = representative_run(ctx)
    signals = run_signals(ctx, run)
    wanted = {e.name for e in ctx.estimators}
    chosen = [(n, s) for n, s in sorted(signals.modes.items()) if n in wanted and s.time.size]
    if not chosen:
        raise FigureNotApplicable("not applicable: no selected IMM / multiple-model estimator")
    bands, truth_src, t_end = truth_bands(ctx, run)
    out_src = ctx.sources.verified(run, "estimation", "estimator_outputs.parquet")
    fig = new_figure("single", 1.35 * len(chosen) + 0.55)
    axes = fig.subplots(len(chosen), 1, sharex=True, squeeze=False).ravel().tolist()
    drawn: dict[str, Any] = {}
    for i, (ax, (name, series)) in enumerate(zip(axes, chosen, strict=True)):
        _time_panel(ax, bands, annotate=i == 0)
        for j, mode in enumerate(series.modes):
            ax.plot(
                series.time,
                series.probability[:, j],
                linewidth=1.0,
                markersize=2.5,
                markevery=_markevery(series.time.size),
                label=mode,
                zorder=3,
                **_category_style(j),
            )
        ax.set_ylim(-0.03, 1.45)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_ylabel("Mode probability")
        ax.set_title(ctx.styles[name].label if name in ctx.styles.styles else name, loc="left")
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(0.0, 0.93),
            fontsize="small",
            ncols=len(series.modes),
            handlelength=1.8,
            columnspacing=0.8,
        )
        if i < len(axes) - 1:
            ax.tick_params(labelbottom=False)
        drawn[name] = dict(modes=list(series.modes), epochs=int(series.time.size))
    starts = [float(s.time[0]) for _, s in chosen]
    axes[-1].set_xlim(
        min([0.0, *starts]),
        max([float(s.time[-1]) for _, s in chosen] + ([t_end] if math.isfinite(t_end) else [])),
    )
    axes[-1].set_xlabel("Time (s)")
    n_epochs = int(sum(s.time.size for _, s in chosen))
    caption = build_caption(
        label=f"Figure {spec.number}",
        title=spec.title,
        content=(
            "Mode probability of each motion mode (colour, marker and line style identify the "
            "mode) versus time (s), one panel per multiple-model estimator, as logged in the "
            "estimator diagnostics"
        ),
        n=n_statement(1, n_samples=n_epochs, sample_unit="estimator outputs"),
        ci_method=None,
        oracle_shown=False,
        oracle_available=ctx.oracle_available,
        dummy_shown=False,
        notes=[bands_note(bands), *scope_note(ctx, run)],
    )
    meta = ctx.meta(
        spec,
        [run],
        estimators=[n for n, _ in chosen],
        n_samples=n_epochs,
        extra=dict(series=drawn, **scope_extra(ctx, run)),
    )
    sources = [out_src, *([truth_src] if truth_src is not None else [])]
    return [RenderedFigure("fig13_imm", fig, sources, meta, caption)]


# ============================================================================ figure 14
SMOOTHED = " (smoothed)"


def _error_series(
    ctx: FigureContext, run: RunSource, names: Sequence[str]
) -> tuple[dict[str, tuple[FloatArray, FloatArray]], SourceFile]:
    with readable(f"error_series.parquet of run {run.run_id}"):
        table, source = ctx.sources.read_parquet(
            run, "evaluation", "error_series.parquet", ["estimator", "time_s", "error_m"]
        )
        data = table.to_pydict()
    out: dict[str, tuple[FloatArray, FloatArray]] = {}
    estimator = np.asarray(data["estimator"], dtype=object)
    t = np.asarray(data["time_s"], dtype=np.float64)
    e = np.asarray([np.nan if v is None else v for v in data["error_m"]], dtype=np.float64)
    for name in names:
        sel = estimator == name
        order = np.argsort(t[sel], kind="stable")
        out[name] = (t[sel][order], e[sel][order])
    return out, source


TOTAL_COST_LABEL = "total over factor types"
COST_FLOOR = 1e-6
"""Lower limit of the figure-14 residual axis, relative to the largest total cost."""


def residual_lines(graph: GraphSeries) -> dict[str, FloatArray]:
    """Drawn per-type residual cost of figure 14: the logged values, NaN where not positive.

    A logarithmic axis cannot show zero (a kind absent from the window) or a missing value,
    so those epochs break the line.
    """
    return {
        kind: np.where(np.isfinite(v) & (v > 0), v, np.nan)
        for kind, v in sorted(graph.residual_cost.items())
    }


def residual_closure(graph: GraphSeries) -> float | None:
    """Largest relative gap between the per-type residual sums and the logged total cost.

    Returns ``None`` when the bundle logs no per-type residuals or no positive total.
    """
    if not graph.residual_cost:
        return None
    total = np.sum(np.vstack(list(graph.residual_cost.values())), axis=0)
    ok = np.isfinite(total) & np.isfinite(graph.cost) & (graph.cost > 0)
    if not ok.any():
        return None
    return float(np.max(np.abs(total[ok] - graph.cost[ok]) / graph.cost[ok]))


@figure(
    id="fig14_factor_graph",
    number=14,
    title="Factor-graph diagnostics: window size, factors by type, residuals by type and "
    "lagged smoothing",
    applies_to="both",
    requires=FULL_LOGS,
    description="Fixed-lag window size, factors in the window by type, robust residual cost "
    "per factor type and in total after the solve, and the scored error of the filtering "
    "and smoothed layers (one representative run of a full batch)",
)
def build_factor_graph(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 14 (one figure per factor-graph estimator)."""
    run = representative_run(ctx)
    signals = run_signals(ctx, run)
    wanted = {e.name for e in ctx.estimators}
    chosen = [(n, g) for n, g in sorted(signals.graphs.items()) if n in wanted and g.time.size]
    if not chosen:
        raise FigureNotApplicable("not applicable: no selected factor-graph estimator")
    bands, truth_src, _ = truth_bands(ctx, run)
    out_src = ctx.sources.verified(run, "estimation", "estimator_outputs.parquet")
    layers = [n for name, _ in chosen for n in (name, name + SMOOTHED)]
    errors, err_src = _error_series(ctx, run, layers)
    sources = [out_src, err_src, *([truth_src] if truth_src is not None else [])]
    out = []
    for name, graph in chosen:
        fig = new_figure("double", 3.9)
        (win_ax, fac_ax), (cost_ax, err_ax) = fig.subplots(2, 2, sharex=True)
        for k, ax in enumerate((win_ax, fac_ax, cost_ax, err_ax)):
            _time_panel(ax, bands, annotate=k < 2)
        win_ax.plot(
            graph.time,
            graph.nodes,
            drawstyle="steps-post",
            label="nodes in window",
            linewidth=1.0,
            **_category_style(0),
            markevery=_markevery(graph.time.size),
            markersize=2.5,
        )
        win_ax.plot(
            graph.time,
            graph.marginalised,
            drawstyle="steps-post",
            label="marginalised nodes (cumulative)",
            linewidth=1.0,
            **_category_style(1),
            markevery=_markevery(graph.time.size),
            markersize=2.5,
        )
        win_ax.set_ylabel("Nodes (count)")
        win_ax.set_title("Window size", loc="left")
        win_ax.legend(fontsize="small", loc="best")
        for j, (kind, counts) in enumerate(sorted(graph.factors.items())):
            fac_ax.plot(
                graph.time,
                counts,
                drawstyle="steps-post",
                label=kind,
                linewidth=1.0,
                **_category_style(j),
                markevery=_markevery(graph.time.size),
                markersize=2.5,
            )
        fac_ax.set_ylabel("Factors in window (count)")
        fac_ax.set_title("Factors by type", loc="left")
        fac_ax.legend(fontsize="small", loc="best", ncols=2)
        kinds = sorted(graph.factors)
        per_type = residual_lines(graph)
        for kind, values in per_type.items():
            j = kinds.index(kind) if kind in kinds else len(kinds) + list(per_type).index(kind)
            cost_ax.plot(
                graph.time,
                values,
                drawstyle="steps-post",
                label=kind,
                linewidth=1.0,
                **_category_style(j),
                markevery=_markevery(graph.time.size),
                markersize=2.5,
            )
        positive = np.isfinite(graph.cost) & (graph.cost > 0)
        if positive.any():
            cost_ax.plot(
                graph.time[positive],
                graph.cost[positive],
                linestyle="none",
                marker=".",
                markersize=2.5,
                color="black",
                label=TOTAL_COST_LABEL,
                zorder=3,
            )
        if positive.any() or any(np.isfinite(v).any() for v in per_type.values()):
            cost_ax.set_yscale("log")
            if positive.any():
                # near-zero terms (a prior at its own mean, ~1e-25) would stretch the axis
                # over tens of decades; the axis floor is COST_FLOOR of the largest total
                # (headroom of 10^4 above it keeps the legend clear of the lines)
                largest = float(np.max(graph.cost[positive]))
                cost_ax.set_ylim(bottom=COST_FLOOR * largest, top=1e4 * largest)
            cost_ax.legend(fontsize="small", loc="upper left", ncols=3)
        cost_ax.set_ylabel("Σ w‖Lᵀr‖² (dimensionless)")
        cost_ax.set_title(
            "Residual cost by factor type" if per_type else "Window cost (total only)",
            loc="left",
        )
        cost_ax.set_xlabel("Time (s)")
        closure = residual_closure(graph)
        drawn_layers = []
        for layer in (name, name + SMOOTHED):
            t, e = errors.get(layer, (np.zeros(0), np.zeros(0)))
            if not t.size:
                continue
            style = ctx.styles.styles.get(layer)
            kwargs: dict[str, Any] = style.line_kwargs() if style is not None else dict(label=layer)
            err_ax.plot(t, e, markevery=_markevery(t.size), markersize=2.5, zorder=3, **kwargs)
            drawn_layers.append(layer)
        err_ax.set_ylabel("Horizontal error (m)")
        err_ax.set_title("Filtering versus smoothed (lagged) layer", loc="left")
        err_ax.set_xlabel("Time (s)")
        if drawn_layers:
            err_ax.legend(fontsize="small", loc="upper left")
        caption = build_caption(
            label=f"Figure {spec.number} ({name})",
            title="Fixed-lag factor-graph diagnostics",
            content=(
                "Versus time (s): top left, nodes in the sliding window and cumulative "
                "marginalised nodes; top right, factors in the window per factor type; "
                "bottom left, robust weighted squared whitened residual Σ w‖Lᵀr‖² of the "
                "window after each solve per factor type (lines, styles as top right) and "
                "its total over all types (black dots; logarithmic, zero values not drawn, "
                "axis floor 10⁻⁶ of the largest total, so smaller terms leave the panel)"
                + ("" if per_type else "; this bundle logs the total only")
                + "; bottom right, scored horizontal error (m) of the "
                "filtering layer and of the smoothed layer, which reports the node a fixed "
                "lag behind the newest one"
            ),
            n=n_statement(1, n_samples=int(graph.time.size), sample_unit="graph solves"),
            ci_method=None,
            oracle_shown=False,
            oracle_available=ctx.oracle_available,
            dummy_shown=False,
            notes=[bands_note(bands), *scope_note(ctx, run)]
            + (
                []
                if len(drawn_layers) == 2
                else [
                    f"Missing scored layer(s): {', '.join(sorted({name, name + SMOOTHED} - set(drawn_layers)))}"
                ]
            ),
        )
        meta = ctx.meta(
            spec,
            [run],
            estimators=drawn_layers,
            n_samples=int(graph.time.size),
            extra=dict(
                factor_types=sorted(graph.factors),
                residuals_by_factor_type=(
                    "drawn: robust-weighted whitened squared residual per factor type "
                    "(residual_cost); the types add up to the total window cost"
                    if per_type
                    else "not logged in this bundle; total window cost drawn"
                ),
                residual_factor_types=sorted(per_type),
                residual_closure_max_relative=closure,
                max_nodes=float(np.nanmax(graph.nodes)) if graph.nodes.size else None,
                non_positive_cost_points=int((~positive).sum()),
                **scope_extra(ctx, run),
            ),
        )
        out.append(RenderedFigure(f"fig14_factor_graph_{_slug(name)}", fig, sources, meta, caption))
    return out
