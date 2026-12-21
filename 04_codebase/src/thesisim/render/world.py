"""Static headless world overview; no Qt, truth, simulation or estimator output."""

from __future__ import annotations

from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as PolygonPatch
from shapely import Polygon
from shapely.geometry.base import BaseGeometry

from thesisim.core.errors import OutputExistsError
from thesisim.world.composition import World, validate_world
from thesisim.world.geometry import aperture_line, polygon_components


def _polygon(ax: Axes, geometry: BaseGeometry, color: str, alpha: float = 1.0) -> None:
    for part in polygon_components(geometry):
        ax.add_patch(
            PolygonPatch(list(part.exterior.coords), facecolor=color, edgecolor="none", alpha=alpha)
        )
        for ring in part.interiors:
            ax.add_patch(PolygonPatch(list(ring.coords), facecolor="white", edgecolor="none"))


def _scene(ax: Axes, world: World, *, detail: bool) -> None:
    _polygon(ax, world.outdoor.road.shape(), "#c5c9cd")
    for shape in world.outdoor.walkable:
        _polygon(ax, shape.shape(), "#e5e9ed")
    for neighbor in world.outdoor.neighbors:
        _polygon(ax, neighbor.footprint.shape(), "#87929b")
    for building in world.buildings:
        _polygon(ax, building.footprint.shape(), "#faf9f4")
        for room in building.rooms:
            center = room.footprint.shape().representative_point()
            if detail:
                ax.text(
                    center.x, center.y, room.name, ha="center", va="center", fontsize=6, alpha=0.7
                )
        for solid in building.solids:
            _polygon(
                ax,
                solid.footprint.shape(),
                "#586c80"
                if solid.kind == "column"
                else "#8d7959"
                if solid.kind == "chair"
                else "#bea87e",
            )
        walls = {wall.id: wall for wall in building.walls}
        for wall in building.walls:
            _polygon(ax, wall.line().buffer(wall.thickness.value / 2, cap_style="flat"), "#333d48")
        for opening in building.apertures:
            line = aperture_line(opening, walls[opening.wall_id])
            _polygon(
                ax,
                line.buffer(walls[opening.wall_id].thickness.value / 2 + 0.01, cap_style="flat"),
                "#007f73"
                if opening.walkable
                else "#60b7d4"
                if opening.kind == "window"
                else "#a84b36",
            )
        if detail:
            points = [p.position for p in building.access_points if p.kind == "workstation"]
            ax.scatter(
                [p[0] for p in points], [p[1] for p in points], s=9, color="#007f73", marker="+"
            )
    for zone in world.outdoor.quality_zones:
        _polygon(ax, zone.zone.footprint.shape(), "#e69f00", 0.35)
    for transition in world.transition_zones:
        _polygon(ax, transition.footprint.shape(), "#56b4e9", 0.16)
    ax.set_aspect("equal")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)


def render_world(world: World, path: Path, *, dpi: int = 150) -> None:
    """Write an exclusive PNG overview plus two floor details, in ENU meters.

    This is a configuration preview, not a publication result figure. The same
    scene/settings produce identical PNG bytes in the pinned local environment;
    cross-machine font/renderer byte identity is not promised.
    """
    validate_world(world).require_valid()
    if not 50 <= dpi <= 600:
        raise ValueError("Preview dpi must lie in [50, 600]")
    figure = Figure(figsize=(13, 10), facecolor="white")
    figure.subplots_adjust(left=0.065, right=0.98, bottom=0.07, top=0.92, hspace=0.24, wspace=0.18)
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(2, 2, height_ratios=(1.2, 1))
    overview = figure.add_subplot(grid[0, :])
    _scene(overview, world, detail=False)
    overview.autoscale_view()
    overview.set_title("A → street → B", fontsize=12)
    for index, building in enumerate(world.buildings):
        ax = figure.add_subplot(grid[1, index])
        _scene(ax, world, detail=True)
        footprint: Polygon = building.footprint.shape()
        x0, y0, x1, y1 = footprint.bounds
        ax.set_xlim(x0 - 1, x1 + 1)
        ax.set_ylim(y0 - 1, y1 + 1)
        ax.set_title(f"Building {building.id} | green: open door; blue: window", fontsize=9)
    figure.suptitle("thesisim · SYNTHETIC SIMULATION · configuration preview (E0)", fontsize=14)
    try:
        with path.open("xb") as handle:
            figure.savefig(handle, format="png", dpi=dpi, metadata={"Software": "thesisim"})
    except FileExistsError as exc:
        raise OutputExistsError(f"{path} exists; choose a new preview directory") from exc
    finally:
        figure.clear()
