"""Figures 9 and 10: radio-map panels and the magnetic field (generator fields, no new physics).

- **Figure 9** (``fig09_radiomap``) reads one or more **radio-map survey bundles** of the
  run (``thesisim.radiomap.generate.write_radiomap`` output) and never re-evaluates
  propagation:

  * ``rasters/<transmitter>.npz``: deterministic baseline mean RSS on the regular ENU raster
    of ``thesisim.radiomap.raster.write_field_rasters`` (NaN outside the walkable mask) —
    one heatmap per transmitter, one shared colour scale;
  * ``qa/maps.npz`` of ``thesisim.radiomap.qa.write_qa``: coverage count (transmitters whose
    deterministic mean device response of the first declared receiver reaches the
    technology sensitivity) and the unit-range horizontal GDOP (geometry only, not RSS
    positioning precision; non-finite values are marked, not drawn) at the survey points;
  * ``mean_fields/<transmitter>.npz`` and ``transmitters.parquet``: the deterministic mean
    RSS of every survey point against its slant range to the transmitter, with a
    descriptive ordinary-least-squares log-distance fit per technology
    (``thesisim.radiomap.diagnostics.fit_log_distance``; reference distance ``d0`` of the
    survey's propagation config; points closer than ``d0`` are excluded and counted). The
    fit summarises the baseline world, whose walls, antenna patterns and backend effects
    it does not model; it is not a calibration.

  Survey bundles are found (in this order, de-duplicated) from the ``radio_map`` entries of
  the run's saved model project (relative paths resolve against the run directory, then
  the figure-source root) and from ``radiomap/<bundle>/`` folders in the run directory and
  in the source root. Without one the figure is skipped with that reason.
- **Figure 10** (``fig10_magnetic``): the generator field of the run's saved sensor project
  (``thesisim.render.overlay.overlay_raster`` kind ``magnetic`` for ``|B|``;
  ``thesisim.magnetic.field.MagneticField.at`` on the same walkable grid for the world-frame
  ENU components), at time zero and the median truth body height, plus — when the sensor log
  is present — the magnitude of the run's magnetometer reports. Component interpretation is
  limited (BLK-005): the histograms are world-frame generator components, not device-frame
  measurements; horizontal/vertical components derived from device data depend on the
  attitude convention (decided for thesisim by ADR-059), and only the magnitude is
  convention-free.

Both draw one representative run of a batch (``domain_detection.representative_run``).
Synthetic E0 only; these fields are hidden simulator truth, never estimator inputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm

from thesisim.core.errors import ConfigError
from thesisim.figures.captions import build_caption, n_statement
from thesisim.figures.domain_detection import (
    new_figure,
    readable,
    representative_run,
    scope_extra,
    scope_note,
)
from thesisim.figures.registry import (
    FigureContext,
    FigureNotApplicable,
    FigureSpec,
    RenderedFigure,
    figure,
)
from thesisim.figures.sources import RunSource, SourceFile
from thesisim.figures.style import OKABE_ITO_ORDER
from thesisim.render.scene import FloatArray

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.image import AxesImage

    from thesisim.world.composition import World

RADIOMAP_DIR = "radiomap"
SURVEY_MARKER = "fingerprints.parquet"
"""A directory is a survey bundle when its manifest lists this table."""
MAGNETIC_SPACING_M = 1.0
"""Cell size of the magnetic map [m] (the GUI overlay default; a display choice)."""
TECH_STYLE: dict[str, dict[str, Any]] = {
    "ble": dict(facecolors=OKABE_ITO_ORDER[0], edgecolors="none", marker="o", s=5),
    "wifi": dict(facecolors="none", edgecolors=OKABE_ITO_ORDER[1], marker="s", s=9),
}
"""Scatter encoding per technology (filled circles / hollow squares, so coincident points of
co-located transmitters stay visible)."""
BLK005_NOTE = (
    "Component interpretation is limited (BLK-005): the histograms show world-frame (ENU) "
    "components of the generator field, not device-frame measurements; horizontal and "
    "vertical components derived from device data depend on the attitude convention "
    "(decided for thesisim by ADR-059, Android getOrientation), and only the magnitude is "
    "convention-free"
)
HIDDEN_NOTE = (
    "The fields are generator fields of the saved project (hidden simulator truth, never an "
    "estimator input)"
)


# ============================================================================ shared drawing
def draw_plan(ax: Axes, world: World) -> None:
    """Building outlines and wall centre lines (thin, dark) above a raster."""
    for building in world.buildings:
        x, y = building.footprint.shape().exterior.xy
        ax.plot(x, y, color="#333d48", linewidth=0.5, zorder=4)
        for wall in building.walls:
            line = wall.line()
            wx, wy = line.xy
            ax.plot(wx, wy, color="#333d48", linewidth=0.35, zorder=4)


def _extent(east: FloatArray, north: FloatArray) -> tuple[float, float, float, float]:
    de = float(east[1] - east[0]) if east.size > 1 else 1.0
    dn = float(north[1] - north[0]) if north.size > 1 else 1.0
    return (
        float(east[0]) - de / 2,
        float(east[-1]) + de / 2,
        float(north[0]) - dn / 2,
        float(north[-1]) + dn / 2,
    )


def show_raster(
    ax: Axes,
    east: FloatArray,
    north: FloatArray,
    values: FloatArray,
    *,
    vmin: float,
    vmax: float,
    cmap: str = "viridis",
) -> AxesImage:
    """Raster rows = north, columns = east; NaN cells left as the background."""
    image = ax.imshow(
        np.ma.masked_invalid(values),
        origin="lower",
        extent=_extent(east, north),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        zorder=2,
    )
    ax.set_aspect("equal")
    ax.grid(False)
    return image


# ============================================================================ survey bundles
def _is_survey(path: Path) -> bool:
    import json

    manifest = path / "run_manifest.json"
    if not manifest.is_file():
        return False
    try:
        hashes = json.loads(manifest.read_text(encoding="utf-8")).get("artifact_hashes") or {}
    except (OSError, ValueError):
        return False
    return SURVEY_MARKER in hashes


def survey_bundles(ctx: FigureContext, run: RunSource) -> list[Path]:
    """Radio-map survey bundles of ``run`` (see the module docstring for the search order)."""
    import yaml

    found: list[Path] = []
    roots = [run.directory, ctx.sources.root]
    if "models" in run.bundles:
        try:
            source = ctx.sources.verified(run, "models", "project.thesisim.yaml")
            document = yaml.safe_load(source.path.read_text(encoding="utf-8"))
        except (ConfigError, OSError, yaml.YAMLError):
            document = None
        models = document.get("models", []) if isinstance(document, dict) else []
        for model in models if isinstance(models, list) else []:
            text = model.get("radio_map") if isinstance(model, dict) else None
            if not text:
                continue
            path = Path(str(text))
            candidates = [path] if path.is_absolute() else [r / path for r in roots]
            for candidate in candidates:
                if _is_survey(candidate):
                    found.append(candidate.resolve())
                    break
    for root in roots:
        folder = root / RADIOMAP_DIR
        if folder.is_dir():
            found += [p.resolve() for p in sorted(folder.iterdir()) if _is_survey(p)]
    return list(dict.fromkeys(found))


@dataclass
class SurveyReader:
    """Manifest-verified reads from one survey bundle, collecting sidecar sources."""

    ctx: FigureContext
    bundle: Path
    sources: list[SourceFile]

    def path(self, name: str) -> Path:
        """Verified path of an artifact (recorded as a source)."""
        from thesisim.models.sensor_log import verified_artifact

        path, digest = verified_artifact(self.bundle, name)
        self.sources.append(
            SourceFile(
                path.resolve(),
                self.ctx.sources.relative(path),
                digest,
                f"{name} of radio-map bundle {self.bundle.name}",
            )
        )
        return path

    def npz(self, name: str) -> dict[str, np.ndarray[Any, Any]]:
        """Arrays of a verified ``.npz`` artifact."""
        with readable(f"{self.bundle.name}/{name}"), np.load(self.path(name)) as data:
            return {k: np.asarray(data[k]) for k in data.files}


@dataclass(frozen=True)
class SurveyData:
    """What figure 9 draws from one survey bundle."""

    name: str
    world: World
    ids: tuple[str, ...]
    technology: tuple[str, ...]
    tx_xyz: FloatArray
    east: FloatArray
    north: FloatArray
    rss_rasters: FloatArray
    points: FloatArray
    coverage: FloatArray
    gdop: FloatArray
    point_means: FloatArray
    d0_m: float
    receiver_note: str


def load_survey(reader: SurveyReader) -> SurveyData:
    """Read the rasters, QA maps, point means, transmitters and project of a survey bundle.

    Raises:
        ConfigError: an artifact is missing, unreadable or fails verification.
    """
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    from thesisim.radiomap.project import load_radiomap_project
    from thesisim.world.composition import compose_world

    with readable(f"radio-map bundle {reader.bundle.name}"):
        project = load_radiomap_project(reader.path("project.thesisim.yaml"))
        table = pq.read_table(
            reader.path("transmitters.parquet"), columns=["id", "technology", "position_enu_m"]
        ).to_pydict()
    world = compose_world(project.world)
    order = np.argsort(np.asarray(table["id"], dtype=object), kind="stable")
    ids = tuple(str(table["id"][i]) for i in order)
    technology = tuple(str(table["technology"][i]) for i in order)
    tx_xyz = np.asarray([table["position_enu_m"][i] for i in order], dtype=np.float64)
    rasters, means = [], []
    east = north = np.zeros(0)
    points = np.zeros((0, 3))
    for tx in ids:
        raster = reader.npz(f"rasters/{tx}.npz")
        east, north = raster["east_m"].astype(np.float64), raster["north_m"].astype(np.float64)
        rasters.append(raster["mean_rss_dbm"].astype(np.float64))
        field = reader.npz(f"mean_fields/{tx}.npz")
        points = field["position_enu_m"].astype(np.float64)
        means.append(field["mean_rss_dbm"].astype(np.float64))
    maps = reader.npz("qa/maps.npz")
    receiver = project.collection.devices[0]
    return SurveyData(
        name=reader.bundle.name,
        world=world,
        ids=ids,
        technology=technology,
        tx_xyz=tx_xyz,
        east=east,
        north=north,
        rss_rasters=np.stack(rasters) if rasters else np.zeros((0, 1, 1)),
        points=maps["position_enu_m"].astype(np.float64),
        coverage=maps["coverage_count"].astype(np.float64),
        gdop=maps["geometric_dop"].astype(np.float64),
        point_means=np.stack(means, axis=1) if means else np.zeros((len(points), 0)),
        d0_m=float(project.propagation.reference_distance.value),
        receiver_note=f"first declared receiver ({getattr(receiver, 'id', 'device 0')})",
    )


@dataclass(frozen=True)
class DistanceFit:
    """Descriptive log-distance fit of one technology (``fit_log_distance``)."""

    technology: str
    intercept_dbm: float
    exponent: float
    sigma_db: float
    n_points: int
    excluded: int


def rss_distance(
    data: SurveyData,
) -> tuple[dict[str, tuple[FloatArray, FloatArray]], dict[str, DistanceFit]]:
    """Slant range [m] and mean RSS [dBm] per technology, and the OLS fit per technology."""
    from thesisim.radiomap.diagnostics import fit_log_distance

    pairs: dict[str, tuple[FloatArray, FloatArray]] = {}
    fits: dict[str, DistanceFit] = {}
    for tech in sorted(set(data.technology)):
        cols = [j for j, t in enumerate(data.technology) if t == tech]
        ranges = np.concatenate(
            [np.linalg.norm(data.points - data.tx_xyz[j], axis=1) for j in cols]
        )
        rss = np.concatenate([data.point_means[:, j] for j in cols])
        keep = np.isfinite(ranges) & np.isfinite(rss) & (ranges >= data.d0_m)
        pairs[tech] = (ranges[keep], rss[keep])
        try:
            fit = fit_log_distance(ranges[keep], rss[keep], data.d0_m)
        except ConfigError:
            continue
        fits[tech] = DistanceFit(
            tech,
            fit.intercept_dbm,
            fit.exponent,
            fit.sigma_db,
            int(keep.sum()),
            int((~keep).sum()),
        )
    return pairs, fits


def _rss_figure(ctx: FigureContext, data: SurveyData) -> tuple[Any, dict[str, Any]]:
    n = len(data.ids)
    ncols = 4 if n > 3 else n
    nrows = math.ceil(n / ncols)
    span_e = float(data.east[-1] - data.east[0]) if data.east.size > 1 else 1.0
    span_n = float(data.north[-1] - data.north[0]) if data.north.size > 1 else 1.0
    panel_h = 6.6 / ncols * span_n / span_e + 0.32
    fig = new_figure("double", nrows * panel_h + 0.55)
    axes = fig.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False).ravel().tolist()
    finite = data.rss_rasters[np.isfinite(data.rss_rasters)]
    vmin, vmax = (float(finite.min()), float(finite.max())) if finite.size else (-100.0, -30.0)
    image = None
    for k, ax in enumerate(axes):
        if k >= n:
            ax.set_visible(False)
            continue
        image = show_raster(ax, data.east, data.north, data.rss_rasters[k], vmin=vmin, vmax=vmax)
        draw_plan(ax, data.world)
        ax.plot(
            data.tx_xyz[k, 0],
            data.tx_xyz[k, 1],
            marker="*",
            markersize=6,
            color="white",
            markeredgecolor="black",
            markeredgewidth=0.5,
            linestyle="none",
            zorder=5,
        )
        ax.set_title(f"{data.ids[k]} ({data.technology[k]})", fontsize=7, loc="left")
        if k % ncols == 0:
            ax.set_ylabel("North (m)")
        if k + ncols >= n:
            ax.set_xlabel("East (m)")
            ax.tick_params(labelbottom=True)
    if image is not None:
        fig.colorbar(image, ax=axes, label="Mean RSS (dBm)", shrink=0.9, pad=0.01, aspect=30)
    return fig, dict(transmitters=list(data.ids), rss_range_dbm=[vmin, vmax])


def _qa_figure(
    ctx: FigureContext, data: SurveyData
) -> tuple[Any, dict[str, Any], dict[str, DistanceFit]]:
    span_e = float(data.east[-1] - data.east[0]) if data.east.size > 1 else 1.0
    span_n = float(data.north[-1] - data.north[0]) if data.north.size > 1 else 1.0
    map_h = 3.2 * span_n / span_e + 0.45
    fig = new_figure("double", map_h + 2.35)
    top, bottom = cast("Any", fig.subfigures(2, 1, height_ratios=[map_h, 2.35]))
    cov_ax, dop_ax = top.subplots(1, 2, sharey=True)
    pts = data.points
    size = max(1.0, min(9.0, 9000.0 / max(len(pts), 1)))
    max_count = int(np.nanmax(data.coverage)) if data.coverage.size else 0
    bounds = np.arange(-0.5, max_count + 1.5, 1.0)
    cmap = _discrete_viridis(max_count + 1)
    sc = cov_ax.scatter(
        pts[:, 0],
        pts[:, 1],
        c=data.coverage,
        cmap=cmap,
        norm=BoundaryNorm(bounds, cmap.N),
        s=size,
        marker="s",
        linewidths=0,
        zorder=3,
        rasterized=len(pts) > 2000,
    )
    top.colorbar(
        sc,
        ax=cov_ax,
        label="Transmitters (count)",
        ticks=np.arange(0, max_count + 1, max(1, (max_count + 1) // 6)),
        shrink=0.9,
    )
    cov_ax.set_title("Coverage count", loc="left")
    finite = np.isfinite(data.gdop)
    if finite.any():
        values = data.gdop[finite]
        low, high = float(values.min()), float(values.max())
        norm: Any = LogNorm(vmin=low, vmax=high) if high / max(low, 1e-12) > 10 else None
        sd = dop_ax.scatter(
            pts[finite, 0],
            pts[finite, 1],
            c=values,
            cmap="viridis",
            norm=norm,
            s=size,
            marker="s",
            linewidths=0,
            zorder=3,
            rasterized=len(pts) > 2000,
        )
        top.colorbar(
            sd,
            ax=dop_ax,
            label="GDOP (-, log scale)" if norm is not None else "GDOP (-)",
            shrink=0.9,
        )
    if (~finite).any():
        dop_ax.scatter(
            pts[~finite, 0],
            pts[~finite, 1],
            marker="x",
            s=size * 1.5,
            color="#7f7f7f",
            linewidths=0.5,
            zorder=3,
            label="singular geometry",
        )
        dop_ax.legend(fontsize="small", loc="upper right")
    dop_ax.set_title("Unit-range horizontal GDOP", loc="left")
    for ax in (cov_ax, dop_ax):
        draw_plan(ax, data.world)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlabel("East (m)")
    cov_ax.set_ylabel("North (m)")
    ax_rd = bottom.subplots()
    pairs, fits = rss_distance(data)
    for tech, (ranges, rss) in pairs.items():
        style = TECH_STYLE.get(
            tech, dict(facecolors=OKABE_ITO_ORDER[2], edgecolors="none", marker="^", s=6)
        )
        ax_rd.scatter(
            ranges,
            rss,
            alpha=0.6,
            linewidths=0.5,
            label=f"{tech} survey points (n = {ranges.size})",
            rasterized=ranges.size > 2000,
            zorder=2,
            **style,
        )
        fit = fits.get(tech)
        if fit is not None and ranges.size:
            grid = np.geomspace(max(float(ranges.min()), data.d0_m), float(ranges.max()), 100)
            ax_rd.plot(
                grid,
                fit.intercept_dbm + fit.exponent * (-10.0 * np.log10(grid / data.d0_m)),
                color="black",
                linestyle="-" if tech == "ble" else "-.",
                linewidth=1.0,
                label=(
                    f"{tech} OLS fit: {fit.intercept_dbm:.1f} dBm at d0 = {data.d0_m:g} m, "
                    f"n = {fit.exponent:.2f}, σ = {fit.sigma_db:.1f} dB"
                ),
                zorder=3,
            )
    ax_rd.set_xscale("log")
    ax_rd.set_xlabel("Slant range to the transmitter (m, log scale)")
    ax_rd.set_ylabel("Mean RSS (dBm)")
    ax_rd.set_title("Deterministic mean RSS versus range (all transmitters)", loc="left")
    ax_rd.legend(fontsize="small", loc="lower left")
    facts = dict(
        survey_points=int(len(pts)),
        coverage_max=max_count,
        gdop_non_finite=int((~finite).sum()),
        fits={
            t: dict(
                intercept_dbm=f.intercept_dbm,
                exponent=f.exponent,
                sigma_db=f.sigma_db,
                n_points=f.n_points,
                excluded_below_d0_or_non_finite=f.excluded,
            )
            for t, f in fits.items()
        },
        d0_m=data.d0_m,
    )
    return fig, facts, fits


def _discrete_viridis(n: int) -> ListedColormap:
    """``n`` evenly spaced viridis colours (one per integer count)."""
    from matplotlib import colormaps

    base = colormaps["viridis"].resampled(max(n, 2))
    return ListedColormap([base(i) for i in range(max(n, 2))][: max(n, 1)])


@figure(
    id="fig09_radiomap",
    number=9,
    title="Radio-map panels: per-transmitter RSS, coverage, GDOP and RSS versus range",
    applies_to="both",
    description="From the run's radio-map survey bundle(s): mean RSS heatmap per transmitter; "
    "coverage-count and unit-range GDOP maps; mean RSS versus slant range with a descriptive "
    "log-distance fit per technology",
)
def build_radiomap(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 9 (two figures per survey bundle)."""
    run = representative_run(ctx)
    bundles = survey_bundles(ctx, run)
    if not bundles:
        raise FigureNotApplicable(
            "not applicable: no radio-map survey bundle for this run (none is referenced by "
            f"its model project and there is no {RADIOMAP_DIR}/ folder); generate one with "
            "`thesisim radiomap generate`"
        )
    out = []
    for k, bundle in enumerate(bundles):
        suffix = "" if len(bundles) == 1 else f"_m{k:02d}"
        reader = SurveyReader(ctx, bundle, [])
        data = load_survey(reader)
        if not data.ids:
            continue
        common = [
            f"Radio-map survey bundle {data.name}; deterministic baseline session, no "
            "stochastic noise, body loss or receiver effects",
            HIDDEN_NOTE,
            *scope_note(ctx, run),
        ]
        fig_a, facts_a = _rss_figure(ctx, data)
        caption_a = build_caption(
            label=f"Figure {spec.number}a" + (f" ({data.name})" if suffix else ""),
            title="Mean RSS per transmitter",
            content=(
                "Deterministic mean RSS (dBm) of each transmitter on the regular ENU raster of "
                "the survey (east and north in m; shared colour scale; blank cells lie outside "
                "the walkable mask); the star marks the transmitter, lines the walls"
            ),
            n=n_statement(1, n_samples=len(data.ids), sample_unit="transmitters"),
            ci_method=None,
            oracle_shown=False,
            oracle_available=ctx.oracle_available,
            dummy_shown=False,
            notes=common,
        )
        meta_a = ctx.meta(
            spec,
            [run],
            estimators=(),
            n_samples=len(data.ids),
            extra=dict(bundle=data.name, **facts_a, **scope_extra(ctx, run)),
        )
        sources_a = list(reader.sources)
        out.append(
            RenderedFigure(f"fig09_radiomap_rss{suffix}", fig_a, sources_a, meta_a, caption_a)
        )
        fig_b, facts_b, fits = _qa_figure(ctx, data)
        notes_b = [
            f"Coverage and GDOP use the {data.receiver_note}, the baseline session and the "
            "deterministic mean only (thesisim.radiomap.qa); GDOP assumes equal unit range "
            "noise and is geometry only, not RSS positioning precision; non-finite GDOP "
            "(singular geometry) is marked with crosses",
            "The fit lines are descriptive ordinary-least-squares log-distance fits per "
            "technology (thesisim.radiomap.diagnostics.fit_log_distance) to the baseline-world "
            "means; walls, antenna patterns and backend effects are not part of the fit, and "
            "it is not a calibration",
            *common,
        ]
        excluded = sum(f.excluded for f in fits.values())
        if excluded:
            notes_b.append(f"{excluded} point(s) closer than d0 or non-finite are not fitted")
        caption_b = build_caption(
            label=f"Figure {spec.number}b" + (f" ({data.name})" if suffix else ""),
            title="Radio-map coverage, geometry and range dependence",
            content=(
                "Top: number of transmitters above sensitivity and unit-range horizontal GDOP "
                "at each survey point (east and north in m). Bottom: deterministic mean RSS "
                "(dBm) of every survey point and transmitter against the slant range (m, "
                "logarithmic), colour and marker by technology, with the fitted log-distance "
                "line per technology"
            ),
            n=n_statement(1, n_samples=int(len(data.points)), sample_unit="survey points")
            + f" and {len(data.ids)} transmitters",
            ci_method=None,
            oracle_shown=False,
            oracle_available=ctx.oracle_available,
            dummy_shown=False,
            notes=notes_b,
        )
        meta_b = ctx.meta(
            spec,
            [run],
            estimators=(),
            n_samples=int(len(data.points)),
            extra=dict(bundle=data.name, **facts_b, **scope_extra(ctx, run)),
        )
        sources_b = list(reader.sources)
        out.append(
            RenderedFigure(f"fig09_radiomap_qa{suffix}", fig_b, sources_b, meta_b, caption_b)
        )
    return out


# ============================================================================ figure 10
@dataclass(frozen=True)
class MagneticMap:
    """Generator field on the walkable grid of a run's world (time zero).

    Attributes:
        east: Raster east coordinates [m].
        north: Raster north coordinates [m].
        magnitude: ``|B|`` raster [µT] (``overlay_raster`` kind ``magnetic``).
        components: ENU components at the walkable cells [µT], shape ``(cells, 3)``.
        height_m: Receiver height [m].
    """

    east: FloatArray
    north: FloatArray
    magnitude: FloatArray
    components: FloatArray
    height_m: float


def magnetic_map(project: Any, world: World, height_m: float) -> MagneticMap:
    """Evaluate the run's magnetic generator field with the existing overlay and field code."""
    from thesisim.core.rng import RandomStreams
    from thesisim.magnetic.field import MagneticField
    from thesisim.radiomap.raster import field_grid
    from thesisim.render.overlay import _indoor, overlay_raster

    raster = overlay_raster(
        project, world, (), "magnetic", spacing_m=MAGNETIC_SPACING_M, height_m=height_m
    )
    grid = field_grid(world, MAGNETIC_SPACING_M, height_m)
    field = MagneticField(world, project.magnetic, RandomStreams(project.survey_seed))
    vectors = field.at(grid.points, 0.0, _indoor(world, grid.points))
    return MagneticMap(raster.east_m, raster.north_m, raster.values, vectors, height_m)


def _height(ctx: FigureContext, run: RunSource) -> tuple[float, SourceFile | None]:
    if not run.has_truth:
        return 1.0, None
    with readable(f"truth log of run {run.run_id}"):
        table, source = ctx.sources.read_parquet(
            run, "sensors", "truth_log.parquet", ["body_position_enu_m"]
        )
        heights = [
            p[2] for p in table.column("body_position_enu_m").to_pylist() if p and len(p) >= 3
        ]
    finite = [h for h in heights if h is not None and math.isfinite(h)]
    return (float(np.median(finite)) if finite else 1.0), source


def _measured_magnitude(ctx: FigureContext, run: RunSource) -> tuple[FloatArray, SourceFile | None]:
    try:
        source = ctx.sources.verified(run, "sensors", "sensor_log.parquet")
    except ConfigError:
        return np.zeros(0), None
    from thesisim.models.sensor_log import SensorLog

    with readable(f"sensor log of run {run.run_id}"):
        log = SensorLog.from_bundle(run.bundles["sensors"])
    values = log.magnetometer.value
    if not values.size:
        return np.zeros(0), source
    return np.linalg.norm(values, axis=1), source


@figure(
    id="fig10_magnetic",
    number=10,
    title="Magnetic field magnitude map and component histograms",
    applies_to="both",
    description="Generator |B| map of the run's world at t = 0 with world-frame component "
    "histograms and the measured magnetometer magnitude (BLK-005: component interpretation "
    "is limited)",
)
def build_magnetic(ctx: FigureContext, spec: FigureSpec) -> list[RenderedFigure]:
    """Builder of figure 10 (see module docstring)."""
    from thesisim.sensors.project import load_inertial_project
    from thesisim.world.composition import compose_world

    run = representative_run(ctx)
    try:
        project_src = ctx.sources.verified(run, "sensors", "project.thesisim.yaml")
    except ConfigError as exc:
        raise FigureNotApplicable(
            f"not applicable: the sensor bundle of run {run.run_id} has no saved project ({exc})"
        ) from exc
    with readable(f"saved sensor project of run {run.run_id}"):
        project = load_inertial_project(project_src.path)
    world = compose_world(project.world)
    height, height_src = _height(ctx, run)
    field = magnetic_map(project, world, height)
    measured, sensor_src = _measured_magnitude(ctx, run)
    sources = [project_src, *(s for s in (height_src, sensor_src) if s is not None)]

    span_e = float(field.east[-1] - field.east[0]) if field.east.size > 1 else 1.0
    span_n = float(field.north[-1] - field.north[0]) if field.north.size > 1 else 1.0
    map_h = 6.4 * span_n / span_e + 0.4
    fig = new_figure("double", map_h + 1.75)
    top, bottom = cast("Any", fig.subfigures(2, 1, height_ratios=[map_h, 1.75]))
    ax_map = top.subplots()
    finite = field.magnitude[np.isfinite(field.magnitude)]
    vmin, vmax = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    image = show_raster(ax_map, field.east, field.north, field.magnitude, vmin=vmin, vmax=vmax)
    draw_plan(ax_map, world)
    ax_map.set_xlabel("East (m)")
    ax_map.set_ylabel("North (m)")
    ax_map.set_title(f"|B| at t = 0 s, height {height:.2f} m", loc="left")
    top.colorbar(image, ax=ax_map, label="|B| (µT)", shrink=0.9, pad=0.01)
    axes = bottom.subplots(1, 4)
    magnitude = np.linalg.norm(field.components, axis=1)
    hist_bins = 40
    axes[0].hist(
        magnitude,
        bins=hist_bins,
        density=True,
        histtype="stepfilled",
        color=OKABE_ITO_ORDER[0],
        alpha=0.45,
        label="generator field (grid)",
    )
    if measured.size:
        axes[0].hist(
            measured,
            bins=hist_bins,
            density=True,
            histtype="step",
            color="black",
            linestyle="-.",
            linewidth=1.0,
            label="magnetometer reports (run)",
        )
    axes[0].set_title("|B| (convention-free)", loc="left", fontsize=8)
    axes[0].set_xlabel("|B| (µT)")
    axes[0].legend(fontsize=6, loc="upper left")
    for k, (ax, name) in enumerate(zip(axes[1:], ("B_E", "B_N", "B_U"), strict=True)):
        ax.hist(
            field.components[:, k],
            bins=hist_bins,
            density=True,
            histtype="stepfilled",
            color=OKABE_ITO_ORDER[0],
            alpha=0.45,
            edgecolor=OKABE_ITO_ORDER[0],
        )
        ax.set_title(f"{name} (world frame)", loc="left", fontsize=8)
        ax.set_xlabel(f"{name} (µT)")
    axes[0].set_ylabel("Density (1/µT)")
    for ax in axes:
        ax.grid(False)
    caption = build_caption(
        label=f"Figure {spec.number}",
        title=spec.title,
        content=(
            "Top: magnetic field magnitude |B| (µT) of the generator field on a "
            f"{MAGNETIC_SPACING_M:g} m walkable raster at t = 0 s (east and north in m; blank "
            "cells lie outside the walkable mask; lines are walls). Bottom: density histograms "
            "of |B| and of the east, north and up components over the walkable cells, with the "
            "magnitude of the run's magnetometer reports overlaid when the sensor log is present"
        ),
        n=n_statement(1, n_samples=int(len(field.components)), sample_unit="grid cells")
        + (f" and {measured.size} magnetometer reports" if measured.size else ""),
        ci_method=None,
        oracle_shown=False,
        oracle_available=ctx.oracle_available,
        dummy_shown=False,
        notes=[
            BLK005_NOTE,
            HIDDEN_NOTE + "; the receiver height is the median truth body height"
            if height_src is not None
            else HIDDEN_NOTE + "; receiver height 1 m (no truth log)",
            *(
                []
                if measured.size
                else ["No sensor log on disk, so no measured magnitude is overlaid"]
            ),
            *scope_note(ctx, run),
        ],
    )
    meta = ctx.meta(
        spec,
        [run],
        estimators=(),
        n_samples=int(len(field.components)),
        extra=dict(
            spacing_m=MAGNETIC_SPACING_M,
            height_m=height,
            time_s=0.0,
            magnitude_range_ut=[vmin, vmax],
            measured_reports=int(measured.size),
            blk005=BLK005_NOTE,
            **scope_extra(ctx, run),
        ),
    )
    return [RenderedFigure("fig10_magnetic", fig, sources, meta, caption)]
