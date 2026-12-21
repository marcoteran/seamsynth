"""Figures 1 and 5: scenario map with trajectories, and spatial error heatmaps (M11, §6.12).

Both are drawn on the world of the run (``project.thesisim.yaml`` of the sensor bundle,
composed with ``thesisim.world.composition.compose_world``); the floor plans, street,
GNSS-quality zones (orange), transition zones (light blue) and doors (teal) are drawn by
``thesisim.render.world._scene`` (reused unchanged), with axis labels in ``East (m)`` /
``North (m)``. Radios come from ``thesisim.render.scene.transmitters_of``.

Figure 1 — scenario map (one run; for a batch the first completed run in plan order is the
documented representative run)
    ``fig01_scenario_map``: overview with transmitters (BLE triangles, Wi-Fi squares),
    the ground-truth path (thick translucent black) and the valid outputs of the selected
    estimators (readable default subset of :mod:`thesisim.figures.results_common`); below,
    one zoom panel per truth transition (consecutive transition runs closer than
    :data:`MERGE_GAP_S` are merged), showing the outputs within the transition
    +/- :data:`ZOOM_PAD_S`. The zoom areas are outlined and numbered on the overview.

    ``fig01_error_links`` (literature-check adoption: trajectory plot with estimate-to-truth
    links at the evaluation points, IPIN 2020-2022 evaluation style): one small panel per
    selected estimator, the truth path, the estimate at every scored output
    (``error_series.parquet`` time) and a thin segment from it to the interpolated true
    position at the same time — the horizontal error that the scorer measured. At most
    :data:`MAX_LINKS` links per panel are drawn (every k-th evaluation point; stated).

Figure 5 — spatial error heatmap (single run or batch; needs the truth log)
    Each scored output is located at the true position at its output time (linear
    interpolation of the truth log, as the scorer aligns outputs with truth) and its
    horizontal error is accumulated in a square grid of :data:`CELL_M` m cells over all runs
    of the design point. The cell value is the mean error of the outputs in the cell; cells
    with fewer than :data:`MIN_COUNT` outputs are masked (left blank). One small-multiple
    panel per selected estimator, one shared colour scale (viridis; logarithmic when the
    cell means span more than two decades) ending at the :data:`COLOR_PERCENTILE`-th
    percentile of the drawn cell means, so that one extreme cell does not flatten the rest;
    higher cells take the top colour and the colour bar shows an arrow (stated in the
    caption with the maximum). The world drawn is the first run's.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from numpy.typing import NDArray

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
    FloatArray,
    TruthData,
    caption_flags,
    log_scale_needed,
    read_errors,
    read_table,
    read_truth,
    segment_runs,
    select_series,
    span_text,
    wrap_label,
)
from thesisim.figures.sources import RunSource, SourceFile
from thesisim.figures.style import IEEE_DOUBLE_IN, TRUTH_KWARGS, figure_size

if TYPE_CHECKING:
    from thesisim.rf.config import Transmitter
    from thesisim.world.composition import World

FIG1_ID = "fig01_scenario_map"
FIG1_TITLE = "Scenario map with the ground-truth path and selected estimator trajectories"
FIG1L_ID = "fig01_error_links"
FIG1L_TITLE = "Estimated trajectories with estimate-to-truth links at the evaluation points"
FIG5_ID = "fig05_error_heatmap"
FIG5_TITLE = "Spatial map of the mean horizontal error per grid cell"
MERGE_GAP_S = 15.0
"""Transition runs closer than this [s] share one zoom panel."""
ZOOM_PAD_S = 5.0
"""Outputs this long [s] before and after a transition appear in its zoom panel."""
ZOOM_MARGIN_M = 3.0
ZOOM_MIN_M = 12.0
MAX_ZOOMS = 3
MAX_LINKS = 400
"""Largest number of estimate-to-truth links per panel of ``fig01_error_links``."""
CELL_M = 2.0
"""Heatmap cell size [m]."""
MIN_COUNT = 5
"""Heatmap cells with fewer scored outputs (pooled over runs) are masked."""
COLOR_PERCENTILE = 95.0
"""The heatmap colour scale ends at this percentile of the drawn cell means."""
BLE_MARKER = "^"
WIFI_MARKER = "s"
WORLD_LEGEND: tuple[tuple[str, dict[str, Any]], ...] = (
    ("GNSS quality zone", dict(facecolor="#e69f00", alpha=0.35, edgecolor="none")),
    ("transition zone", dict(facecolor="#56b4e9", alpha=0.16, edgecolor="#56b4e9")),
    ("walkable door", dict(facecolor="#007f73", edgecolor="none")),
)


# =========================================================================== world
@dataclass(frozen=True)
class WorldView:
    """World, radios and the source file they came from."""

    world: World
    transmitters: tuple[Transmitter, ...]
    source: SourceFile


_WORLDS: dict[str, tuple[World, tuple[Transmitter, ...]]] = {}
"""Composed worlds by the SHA-256 of the verified project file (M12 performance review:
figures 1, 1-links and 5 each composed the same world). Content-addressed, so a hit is the
world the same bytes compose; the file is still verified against its manifest every call."""
_WORLDS_MAX = 4


def load_world(ctx: FigureContext, run: RunSource) -> WorldView:
    """Compose the world and place the radios of a run's sensor project.

    Raises:
        ConfigError: no sensor bundle or an invalid saved project.
    """
    from thesisim.render.scene import transmitters_of
    from thesisim.sensors.project import load_inertial_project
    from thesisim.world.composition import compose_world

    source = ctx.sources.verified(run, "sensors", "project.thesisim.yaml")
    cached = _WORLDS.get(source.sha256)
    if cached is None:
        project = load_inertial_project(source.path)
        world = compose_world(project.world)
        cached = (world, transmitters_of(world, project))
        if len(_WORLDS) >= _WORLDS_MAX:
            _WORLDS.pop(next(iter(_WORLDS)))
        _WORLDS[source.sha256] = cached
    return WorldView(cached[0], cached[1], source)


def draw_world(ax: Axes, view: WorldView, *, radios: bool = True) -> None:
    """Floor plans, street, zones and (optionally) transmitters, ENU metres, equal aspect."""
    from thesisim.render.world import _scene

    _scene(ax, view.world, detail=False)
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.tick_params(labelsize="small")
    ax.grid(False)
    if radios and view.transmitters:
        for technology, marker, size in (("wifi", WIFI_MARKER, 4.6), ("ble", BLE_MARKER, 2.6)):
            points = [t.position_enu_m for t in view.transmitters if t.technology == technology]
            if points:
                ax.plot(
                    [p[0] for p in points],
                    [p[1] for p in points],
                    linestyle="none",
                    marker=marker,
                    markersize=size,
                    markerfacecolor="white",
                    markeredgecolor="#000000",
                    markeredgewidth=0.6,
                    zorder=4,
                )


def world_handles(view: WorldView) -> list[Any]:
    """Legend proxies of the world layers and radios."""
    handles: list[Any] = [Patch(label=text, **kw) for text, kw in WORLD_LEGEND]
    for technology, marker, text in (
        ("ble", BLE_MARKER, "BLE beacon"),
        ("wifi", WIFI_MARKER, "Wi-Fi AP"),
    ):
        if any(t.technology == technology for t in view.transmitters):
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    marker=marker,
                    markerfacecolor="white",
                    markeredgecolor="#000000",
                    label=text,
                )
            )
    return handles


def _world_bounds(view: WorldView, truth: TruthData | None) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for building in view.world.buildings:
        x0, y0, x1, y1 = building.footprint.shape().bounds
        xs += [x0, x1]
        ys += [y0, y1]
    if truth is not None:
        finite = np.isfinite(truth.xy).all(axis=1)
        xs += [float(truth.xy[finite, 0].min()), float(truth.xy[finite, 0].max())]
        ys += [float(truth.xy[finite, 1].min()), float(truth.xy[finite, 1].max())]
    return min(xs) - 2.0, min(ys) - 2.0, max(xs) + 2.0, max(ys) + 2.0


# =========================================================================== tracks
@dataclass(frozen=True)
class Trajectory:
    """Valid horizontal outputs of one estimator (time-sorted).

    Attributes:
        time: Output times [s].
        xy: ENU positions [m], shape ``(n, 2)``.
    """

    time: FloatArray
    xy: FloatArray

    def at(self, times: FloatArray) -> FloatArray:
        """Positions at exactly ``times`` (NaN where no valid output has that time)."""
        index = np.searchsorted(self.time, times)
        index = np.clip(index, 0, max(self.time.size - 1, 0))
        out = np.full((times.size, 2), np.nan)
        if self.time.size:
            hit = np.abs(self.time[index] - times) <= 1e-9
            out[hit] = self.xy[index[hit]]
        return out


def read_trajectories(
    ctx: FigureContext, run: RunSource, names: Sequence[str]
) -> tuple[dict[str, Trajectory], SourceFile]:
    """Valid, finite horizontal outputs of ``names`` from ``estimator_outputs.parquet``."""
    data, source = read_table(
        ctx,
        run,
        "estimation",
        "estimator_outputs.parquet",
        ("estimator", "time_s", "valid", "position_enu_m"),
    )
    wanted = set(names)
    rows: dict[str, list[tuple[float, float, float]]] = {}
    for name, t, valid, pos in zip(
        data["estimator"], data["time_s"], data["valid"], data["position_enu_m"], strict=True
    ):
        if name not in wanted or not valid or pos is None or len(pos) < 2:
            continue
        x, y = float(pos[0]), float(pos[1])
        if math.isfinite(x) and math.isfinite(y):
            rows.setdefault(str(name), []).append((float(t), x, y))
    out = {}
    for name in sorted(rows):
        items = sorted(rows[name])
        out[name] = Trajectory(
            np.asarray([r[0] for r in items], dtype=np.float64),
            np.asarray([(r[1], r[2]) for r in items], dtype=np.float64).reshape(-1, 2),
        )
    return out, source


def transition_windows(truth: TruthData) -> list[tuple[float, float]]:
    """``(start, end)`` of truth transitions, merging runs closer than MERGE_GAP_S."""
    runs = [
        (a, b)
        for a, b, label in segment_runs(truth.time, truth.segment)
        if label.startswith("transition")
    ]
    merged: list[tuple[float, float]] = []
    for start, end in runs:
        if merged and start - merged[-1][1] < MERGE_GAP_S:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged[:MAX_ZOOMS]


def _zoom_box(truth: TruthData, window: tuple[float, float]) -> tuple[float, float, float, float]:
    sel = (truth.time >= window[0] - ZOOM_PAD_S) & (truth.time <= window[1] + ZOOM_PAD_S)
    pts = truth.xy[sel & np.isfinite(truth.xy).all(axis=1)]
    x0, y0 = pts.min(axis=0) - ZOOM_MARGIN_M
    x1, y1 = pts.max(axis=0) + ZOOM_MARGIN_M
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    half = max(x1 - x0, y1 - y0, ZOOM_MIN_M) / 2.0
    return float(cx - half), float(cy - half), float(cx + half), float(cy + half)


def is_fix_source(ctx: FigureContext, name: str) -> bool:
    """Model/sensor source series (``kind == "source"``): independent fixes, not a track."""
    return any(e.name == name and e.kind == "source" for e in ctx.sources.estimators)


def track_kwargs(ctx: FigureContext, name: str) -> dict[str, Any]:
    """Plot style of a trajectory: filters as thin lines, fix sources as markers only."""
    kwargs = ctx.styles[name].line_kwargs()
    kwargs["linewidth"] = 0.7
    if is_fix_source(ctx, name):
        kwargs.update(linestyle="none", markersize=1.6)
    return kwargs


def _plot_track(ax: Axes, ctx: FigureContext, name: str, track: Trajectory, sel: Any) -> None:
    xy = track.xy[sel]
    if xy.shape[0] == 0:
        return
    kwargs = track_kwargs(ctx, name)
    every = 1 if is_fix_source(ctx, name) else max(1, xy.shape[0] // 10)
    ax.plot(xy[:, 0], xy[:, 1], markevery=every, zorder=3, **kwargs)


# =========================================================================== figure 1
def _representative(ctx: FigureContext) -> RunSource:
    return ctx.sources.runs[0]


def _fig1_map(ctx: FigureContext, spec: FigureSpec) -> RenderedFigure:
    run = _representative(ctx)
    view = load_world(ctx, run)
    truth, truth_source = read_truth(ctx, run)
    names = [e.name for e in ctx.estimators]
    tracks, track_source = read_trajectories(ctx, run, names)
    eligible = [n for n, t in tracks.items() if t.time.size]
    sel = select_series(ctx, eligible)
    windows = transition_windows(truth)
    x0, y0, x1, y1 = _world_bounds(view, truth)
    aspect = (y1 - y0) / max(x1 - x0, 1e-9)
    over_h = min(IEEE_DOUBLE_IN * aspect, 4.0)
    zoom_h = 2.3 if windows else 0.0
    fig = Figure(figsize=figure_size("double", height_in=over_h + zoom_h + 1.1))
    FigureCanvasAgg(fig)
    if windows:
        grid = fig.add_gridspec(2, len(windows), height_ratios=(over_h, zoom_h))
        overview = fig.add_subplot(grid[0, :])
        zooms = [fig.add_subplot(grid[1, k]) for k in range(len(windows))]
    else:
        overview = fig.add_subplot()
        zooms = []
    draw_world(overview, view)
    overview.plot(truth.xy[:, 0], truth.xy[:, 1], **TRUTH_KWARGS)
    for name in sel.drawn:
        track = tracks[name]
        _plot_track(overview, ctx, name, track, np.ones(track.time.size, dtype=bool))
    overview.set_xlim(x0, x1)
    overview.set_ylim(y0, y1)
    overview.set_title("Overview", fontsize="small", loc="left")
    for k, (window, ax) in enumerate(zip(windows, zooms, strict=True), start=1):
        bx0, by0, bx1, by1 = _zoom_box(truth, window)
        overview.add_patch(
            Rectangle(
                (bx0, by0),
                bx1 - bx0,
                by1 - by0,
                fill=False,
                edgecolor="#000000",
                linewidth=0.7,
                zorder=5,
            )
        )
        overview.text(bx0, by1, f" {k}", va="bottom", ha="left", fontsize="small", zorder=5)
        draw_world(ax, view)
        t_sel = (truth.time >= window[0] - ZOOM_PAD_S) & (truth.time <= window[1] + ZOOM_PAD_S)
        ax.plot(truth.xy[t_sel, 0], truth.xy[t_sel, 1], **{**TRUTH_KWARGS, "label": None})
        for name in sel.drawn:
            track = tracks[name]
            mask = (track.time >= window[0] - ZOOM_PAD_S) & (track.time <= window[1] + ZOOM_PAD_S)
            _plot_track(ax, ctx, name, track, mask)
        ax.set_xlim(bx0, bx1)
        ax.set_ylim(by0, by1)
        ax.set_title(
            f"Zoom {k}: transition {window[0]:.0f}–{window[1]:.0f} s (±{ZOOM_PAD_S:g} s)",
            fontsize="small",
            loc="left",
        )
    handles: list[Any] = [Line2D([], [], **TRUTH_KWARGS)]
    handles += [
        Line2D([], [], **{**track_kwargs(ctx, n), "label": wrap_label(ctx.styles[n].label)})
        for n in sel.drawn
    ]
    handles += world_handles(view)
    fig.legend(handles=handles, loc="outside lower center", ncols=4)
    notes = _map_notes(ctx, run, sel.note())
    if not sel.drawn:
        notes.append("No estimator trajectory is drawn (no selected estimator has a valid output)")
    notes.append(
        "Filter outputs are joined by thin lines; model and sensor source fixes are drawn as "
        "unconnected markers; co-located BLE and Wi-Fi radios show as a triangle inside a "
        "square"
    )
    notes.append(
        f"{len(windows)} zoom panel(s) at the truth transitions (runs closer than "
        f"{MERGE_GAP_S:g} s merged)"
        if windows
        else "The run has no truth transition, so no zoom panel is drawn"
    )
    caption = build_caption(
        label=f"Figure {spec.number}",
        title=FIG1_TITLE,
        content=(
            "Plan view in ENU metres of the synthetic world (building floor plans, street, "
            "GNSS-quality and transition zones, doors), the radios, the ground-truth path "
            "and the valid position outputs of the selected estimators (colour, marker and "
            "line style identify the estimator), with zoom panels at the transitions"
        ),
        n=n_statement(
            1,
            n_samples=int(sum(tracks[n].time.size for n in sel.drawn)),
            sample_unit="valid outputs drawn",
        ),
        ci_method=None,
        notes=notes,
        **caption_flags(ctx, sel.drawn),
    )
    meta = ctx.meta(
        spec,
        [run],
        estimators=sel.drawn,
        n_samples=int(sum(tracks[n].time.size for n in sel.drawn)),
        extra=dict(
            mode="scenario map",
            representative_run=run.run_id,
            zoom_windows_s=[list(w) for w in windows],
            zoom_pad_s=ZOOM_PAD_S,
            transmitters=len(view.transmitters),
            **sel.extra(),
        ),
    )
    return RenderedFigure(FIG1_ID, fig, [view.source, truth_source, track_source], meta, caption)


def _map_notes(ctx: FigureContext, run: RunSource, subset: str | None) -> list[str]:
    notes = []
    if ctx.sources.is_batch:
        notes.append(
            f"Representative run: {run.run_id}, the first completed run of the batch in plan order"
        )
    if subset:
        notes.append(subset)
    return notes


def _fig1_links(ctx: FigureContext, spec: FigureSpec) -> RenderedFigure:
    run = _representative(ctx)
    view = load_world(ctx, run)
    truth, truth_source = read_truth(ctx, run)
    names = [e.name for e in ctx.estimators]
    errors, error_source = read_errors(ctx, run, names)
    tracks, track_source = read_trajectories(ctx, run, names)
    eligible = [n for n in errors if n in tracks and errors[n].time.size]
    if not eligible:
        raise FigureNotApplicable("not applicable: no scored output of the selected estimators")
    sel = select_series(ctx, eligible)
    ncols = 1 if len(sel.drawn) == 1 else 2
    nrows = math.ceil(len(sel.drawn) / ncols)
    x0, y0, x1, y1 = _world_bounds(view, truth)
    width = IEEE_DOUBLE_IN / ncols
    panel_h = min(width * (y1 - y0) / max(x1 - x0, 1e-9) + 0.35, 3.0)
    fig = Figure(figsize=figure_size("double", height_in=panel_h * nrows + 0.6))
    FigureCanvasAgg(fig)
    axes = fig.subplots(nrows, ncols, squeeze=False).ravel().tolist()
    for extra in axes[len(sel.drawn) :]:
        extra.set_visible(False)
    links: dict[str, int] = {}
    points: dict[str, int] = {}
    for ax, name in zip(axes, sel.drawn, strict=False):
        draw_world(ax, view, radios=False)
        ax.plot(truth.xy[:, 0], truth.xy[:, 1], **{**TRUTH_KWARGS, "label": None})
        times = errors[name].time
        est = tracks[name].at(times)
        true = truth.position(times)
        ok = np.isfinite(est).all(axis=1) & np.isfinite(true).all(axis=1)
        idx = np.flatnonzero(ok)
        points[name] = int(idx.size)
        step = max(1, math.ceil(idx.size / MAX_LINKS))
        idx = idx[::step]
        links[name] = int(idx.size)
        style = ctx.styles[name]
        segments = np.stack([est[idx], true[idx]], axis=1)
        from matplotlib.collections import LineCollection

        ax.add_collection(
            LineCollection(list(segments), colors=style.color, linewidths=0.35, alpha=0.8, zorder=3)
        )
        ax.plot(
            est[idx, 0],
            est[idx, 1],
            linestyle="none",
            marker=style.marker,
            markersize=1.3,
            color=style.color,
            markeredgecolor=style.edgecolor,
            markeredgewidth=0.2,
            zorder=4,
        )
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_title(wrap_label(style.label, 50), fontsize="small", loc="left")
    fig.legend(
        handles=[
            Line2D([], [], **TRUTH_KWARGS),
            Line2D([], [], color="#555555", linewidth=0.5, label="estimate-to-truth link"),
        ],
        loc="outside lower center",
        ncols=2,
    )
    notes = _map_notes(ctx, run, sel.note())
    thinned = {n: (links[n], points[n]) for n in sel.drawn if links[n] < points[n]}
    if thinned:
        notes.append(
            f"At most {MAX_LINKS} links per panel (every k-th evaluation point): "
            + ", ".join(f"{n} {a} of {b}" for n, (a, b) in thinned.items())
        )
    caption = build_caption(
        label=f"Figure {spec.number}",
        title=FIG1L_TITLE,
        content=(
            "One panel per estimator: the ground-truth path (ENU metres), the estimate at "
            "every scored output (markers) and a line from each estimate to the true position "
            "at the same time (linear interpolation of the truth log); the line length is the "
            "scored horizontal error"
        ),
        n=n_statement(1, n_samples=int(sum(points.values())), sample_unit="evaluation points")
        + f" (per estimator {span_text(list(points.values()))})",
        ci_method=None,
        notes=notes,
        **caption_flags(ctx, sel.drawn),
    )
    meta = ctx.meta(
        spec,
        [run],
        estimators=sel.drawn,
        n_samples=int(sum(points.values())),
        extra=dict(
            mode="estimate-to-truth links",
            representative_run=run.run_id,
            evaluation_points=points,
            links_drawn=links,
            max_links=MAX_LINKS,
            **sel.extra(),
        ),
    )
    return RenderedFigure(
        FIG1L_ID, fig, [view.source, truth_source, error_source, track_source], meta, caption
    )


@figure(
    id=FIG1_ID,
    number=1,
    title=FIG1_TITLE,
    applies_to="both",
    requires=("truth", "full_logs"),
    description="World, radios, truth path and selected estimator trajectories with zooms at "
    "the transitions (batch: first run)",
)
def build_scenario_map(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of ``fig01_scenario_map`` (see module docstring)."""
    return [_fig1_map(ctx, spec)]


@figure(
    id=FIG1L_ID,
    number=1,
    title=FIG1L_TITLE,
    applies_to="both",
    requires=("truth", "full_logs"),
    description="Per-estimator trajectory with estimate-to-truth links at the evaluation "
    "points (batch: first run)",
)
def build_error_links(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of ``fig01_error_links`` (see module docstring)."""
    if not ctx.estimators:
        raise FigureNotApplicable("not applicable: no estimator selected")
    return [_fig1_links(ctx, spec)]


# =========================================================================== figure 5
@dataclass(frozen=True)
class CellGrid:
    """A square grid in the ENU plane.

    Attributes:
        x0: West edge [m].
        y0: South edge [m].
        cell_m: Cell side [m].
        nx: Cells along East.
        ny: Cells along North.
    """

    x0: float
    y0: float
    cell_m: float
    nx: int
    ny: int

    @classmethod
    def covering(cls, xy: FloatArray, cell_m: float) -> CellGrid:
        """Smallest grid aligned to multiples of ``cell_m`` that contains every point."""
        if not cell_m > 0:
            raise ConfigError("cell size must be positive metres")
        finite = xy[np.isfinite(xy).all(axis=1)]
        if finite.size == 0:
            raise ConfigError("no finite position to grid")
        x0 = math.floor(float(finite[:, 0].min()) / cell_m) * cell_m
        y0 = math.floor(float(finite[:, 1].min()) / cell_m) * cell_m
        nx = int(math.floor((float(finite[:, 0].max()) - x0) / cell_m)) + 1
        ny = int(math.floor((float(finite[:, 1].max()) - y0) / cell_m)) + 1
        return cls(x0, y0, cell_m, nx, ny)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """``(left, right, bottom, top)`` for ``imshow`` [m]."""
        return (
            self.x0,
            self.x0 + self.nx * self.cell_m,
            self.y0,
            self.y0 + self.ny * self.cell_m,
        )


def cell_sums(
    xy: FloatArray, values: FloatArray, grid: CellGrid
) -> tuple[FloatArray, NDArray[np.int64]]:
    """Sum and count of finite ``values`` per cell, arrays of shape ``(ny, nx)``.

    Points outside the grid or with a non-finite position or value are ignored.
    """
    ok = np.isfinite(xy).all(axis=1) & np.isfinite(values)
    ix = np.floor((xy[ok, 0] - grid.x0) / grid.cell_m).astype(np.int64)
    iy = np.floor((xy[ok, 1] - grid.y0) / grid.cell_m).astype(np.int64)
    inside = (ix >= 0) & (ix < grid.nx) & (iy >= 0) & (iy < grid.ny)
    flat = iy[inside] * grid.nx + ix[inside]
    size = grid.nx * grid.ny
    sums = np.bincount(flat, weights=values[ok][inside], minlength=size).reshape(grid.ny, grid.nx)
    counts = np.bincount(flat, minlength=size).reshape(grid.ny, grid.nx).astype(np.int64)
    return sums.astype(np.float64), counts


def cell_means(
    sums: FloatArray, counts: NDArray[np.int64], min_count: int = MIN_COUNT
) -> np.ma.MaskedArray[Any, Any]:
    """Mean per cell, masked where ``counts < min_count``."""
    mean = np.full(sums.shape, np.nan)
    np.divide(sums, counts, out=mean, where=counts > 0)
    return np.ma.masked_where(counts < min_count, mean)


def _fig5_group(
    ctx: FigureContext,
    spec: FigureSpec,
    runs: Sequence[RunSource],
    label: str,
    figure_id: str,
    point_extra: Mapping[str, Any],
) -> RenderedFigure | None:
    names = [e.name for e in ctx.estimators]
    located: dict[str, list[tuple[FloatArray, FloatArray]]] = {}
    sources: list[SourceFile] = []
    all_xy: list[FloatArray] = []
    for run in runs:
        truth, truth_source = read_truth(ctx, run)
        errors, error_source = read_errors(ctx, run, names)
        sources += [truth_source, error_source]
        all_xy.append(truth.xy)
        for name, series in errors.items():
            if series.time.size:
                located.setdefault(name, []).append((truth.position(series.time), series.error))
    if not located:
        return None
    sel = select_series(ctx, located)
    grid = CellGrid.covering(np.vstack(all_xy), CELL_M)
    means: dict[str, np.ma.MaskedArray[Any, Any]] = {}
    totals: dict[str, int] = {}
    for name in sel.drawn:
        xy = np.vstack([p for p, _ in located[name]])
        err = np.concatenate([e for _, e in located[name]])
        sums, counts = cell_sums(xy, err, grid)
        means[name] = cell_means(sums, counts)
        totals[name] = int(counts.sum())
    shown = [m.compressed() for m in means.values() if m.count()]
    if not shown:
        raise FigureNotApplicable(
            f"not applicable: no {CELL_M:g} m cell reaches {MIN_COUNT} scored outputs"
        )
    log = log_scale_needed(shown)
    pooled = np.concatenate(shown)
    top = float(pooled.max())
    vmax = float(np.percentile(pooled, COLOR_PERCENTILE))
    if not vmax > 0:
        vmax = top if top > 0 else 1.0
    clipped = top > vmax
    positive = pooled[pooled > 0]
    vmin_pos = float(positive.min()) if positive.size else vmax / 100.0
    norm: Normalize = LogNorm(vmin=vmin_pos, vmax=vmax) if log else Normalize(0.0, vmax)
    view = load_world(ctx, runs[0])
    sources.append(view.source)
    x0, y0, x1, y1 = _world_bounds(view, None)
    gx0, gx1, gy0, gy1 = grid.extent
    x0, x1, y0, y1 = min(x0, gx0), max(x1, gx1), min(y0, gy0), max(y1, gy1)
    ncols = 1 if len(sel.drawn) == 1 else 2
    nrows = math.ceil(len(sel.drawn) / ncols)
    width = IEEE_DOUBLE_IN / ncols
    panel_h = min(width * (y1 - y0) / max(x1 - x0, 1e-9) + 0.35, 3.0)
    fig = Figure(figsize=figure_size("double", height_in=panel_h * nrows + 0.7))
    FigureCanvasAgg(fig)
    axes = fig.subplots(nrows, ncols, squeeze=False).ravel().tolist()
    for extra in axes[len(sel.drawn) :]:
        extra.set_visible(False)
    import matplotlib as mpl

    cmap = mpl.colormaps["viridis"].with_extremes(bad=(0, 0, 0, 0))
    image = None
    for ax, name in zip(axes, sel.drawn, strict=False):
        draw_world(ax, view, radios=False)
        image = ax.imshow(
            means[name],
            origin="lower",
            extent=grid.extent,
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            zorder=6,
        )
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_title(wrap_label(ctx.styles[name].label, 50), fontsize="small", loc="left")
    if image is not None:
        fig.colorbar(
            image,
            ax=axes[: len(sel.drawn)],
            location="bottom",
            shrink=0.6,
            extend="max" if clipped else "neither",
            label="Mean horizontal error per cell (m)" + (", log scale" if log else ""),
        )
    notes = [
        f"Cells of {CELL_M:g} m x {CELL_M:g} m; cells with fewer than {MIN_COUNT} scored "
        "outputs (pooled over runs) are blank",
        "Each output is placed at the true position at its output time (linear interpolation "
        "of the truth log)",
        "One colour scale for all panels"
        + (" (logarithmic: the cell means span more than two decades)" if log else " from 0 m"),
    ]
    if clipped:
        notes.append(
            f"The colour scale ends at the {COLOR_PERCENTILE:g}th percentile of all drawn cell "
            f"means ({vmax:.3g} m); cells above it (maximum {top:.3g} m) take the top colour "
            "(arrow on the colour bar)"
        )
    if ctx.sources.is_batch:
        notes.append(f"World drawn from run {runs[0].run_id}")
    if sel.note():
        notes.append(str(sel.note()))
    caption = build_caption(
        label=label,
        title=FIG5_TITLE,
        content=(
            "Mean horizontal position error (m) of the scored outputs in each grid cell of "
            "the ENU plane, one panel per estimator, over the synthetic floor plans and "
            "street"
        ),
        n=n_statement(len(runs), n_samples=int(sum(totals.values())))
        + f" (per estimator {span_text(list(totals.values()))})",
        ci_method=None
        if len(runs) == 1
        else "No confidence interval is shown; cells pool the outputs of every run",
        notes=notes,
        **caption_flags(ctx, sel.drawn),
    )
    if ctx.sources.is_batch:
        sources.append(ctx.sources.batch_file("batch_index.json"))
    meta = ctx.meta(
        spec,
        runs,
        estimators=sel.drawn,
        n_samples=int(sum(totals.values())),
        extra=dict(
            mode="spatial error heatmap",
            cell_m=CELL_M,
            min_count=MIN_COUNT,
            grid=dict(x0=grid.x0, y0=grid.y0, nx=grid.nx, ny=grid.ny),
            color_scale="log" if log else "linear",
            color_max_m=vmax,
            color_clipped=clipped,
            cell_mean_max_m=top,
            outputs_per_estimator=totals,
            cells_shown={n: int(m.count()) for n, m in means.items()},
            **point_extra,
            **sel.extra(),
        ),
    )
    return RenderedFigure(figure_id, fig, sources, meta, caption)


@figure(
    id=FIG5_ID,
    number=5,
    title=FIG5_TITLE,
    applies_to="both",
    requires=("truth",),
    description=f"Mean error per {CELL_M:g} m cell (truth position; >= {MIN_COUNT} outputs) "
    "per estimator; batch: pooled over the runs of each design point",
)
def build_error_heatmap(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 5 (see module docstring)."""
    if not ctx.estimators:
        raise FigureNotApplicable("not applicable: no estimator selected")
    if not ctx.sources.is_batch:
        out = _fig5_group(ctx, spec, ctx.sources.runs, f"Figure {spec.number}", FIG5_ID, {})
        if out is None:
            raise FigureNotApplicable("not applicable: no scored output to map")
        return [out]
    rendered = []
    for point in ctx.sources.design_points:
        item = _fig5_group(
            ctx,
            spec,
            ctx.sources.runs_of(point.index),
            f"Figure {spec.number} ({point.label()})",
            f"{FIG5_ID}_dp{point.index:03d}",
            dict(design_point=point.index, levels=dict(point.levels)),
        )
        if item is not None:
            rendered.append(item)
    return rendered
