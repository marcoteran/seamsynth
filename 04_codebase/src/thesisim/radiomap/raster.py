"""Regular ENU field rasters, distinct from survey captures and receiver reports."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from shapely import contains_xy

from thesisim.core.errors import ConfigError
from thesisim.core.rng import RandomStreams
from thesisim.io.preview import _json
from thesisim.magnetic.field import MagneticField
from thesisim.radiomap.project import RadioMapProject
from thesisim.rf.config import Transmitter
from thesisim.rf.itu import ITUIndoorMean
from thesisim.rf.propagation import FloatArray, make_propagation
from thesisim.world.composition import World


@dataclass(frozen=True)
class FieldGrid:
    """N-by-M rows=north/columns=east, with an explicit body-clear mask."""

    x: FloatArray
    y: FloatArray
    mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]
    points: FloatArray

    def scatter(self, values: FloatArray) -> FloatArray:
        """Place masked-point values into raster cells; unsampled cells are NaN."""
        if values.ndim == 0 or values.shape[0] != len(self.points):
            raise ConfigError("Raster values must match the masked point count")
        output = np.full((*self.mask.shape, *values.shape[1:]), np.nan)
        output[self.mask] = values
        return output


def field_grid(world: World, spacing_m: float, height_m: float) -> FieldGrid:
    """Build an ENU-origin-aligned grid; bound rectangular storage before allocation."""
    if not all(math.isfinite(v) and v > 0 for v in (spacing_m, height_m)):
        raise ConfigError("Raster spacing/height must be finite positive meters")
    free = world.free_space()
    if free.is_empty:
        raise ConfigError("Raster needs nonempty body-clear space")
    xmin, ymin, xmax, ymax = free.bounds
    if not all(math.isfinite(v / spacing_m) for v in free.bounds):
        raise ConfigError("Raster coordinate/spacing ratio must be finite")
    a, b, c, d = (
        math.ceil(xmin / spacing_m),
        math.floor(xmax / spacing_m),
        math.ceil(ymin / spacing_m),
        math.floor(ymax / spacing_m),
    )
    if b < a or d < c or (b - a + 1) * (d - c + 1) > 250000:
        raise ConfigError("Raster requires 1..250000 cells; revise spacing")
    x = np.arange(a, b + 1, dtype=np.float64) * spacing_m
    y = np.arange(c, d + 1, dtype=np.float64) * spacing_m
    xx, yy = np.meshgrid(x, y)
    mask = np.asarray(contains_xy(free, xx, yy), dtype=np.bool_)
    if not mask.any():
        raise ConfigError("Raster has no walkable grid cells; reduce spacing")
    points = np.column_stack((xx[mask], yy[mask], np.full(int(mask.sum()), height_m)))
    return FieldGrid(x, y, mask, points)


def write_field_rasters(
    root: Path, world: World, project: RadioMapProject, radios: tuple[Transmitter, ...]
) -> None:
    """Export deterministic S1 rasters; no session changes, receiver effects or interpolation.

    Grid spacing/height come from the saved survey design, even for random/custom
    or walking captures. IGRF/anomalies use the saved magnetic date and time zero.
    """
    grid = field_grid(world, project.survey.spacing.value, project.survey.height.value)
    model = make_propagation(project.propagation)
    magnetic = MagneticField(world, project.magnetic, RandomStreams(project.survey_seed))
    indoor = np.zeros(len(grid.points))
    for building in world.buildings:
        indoor[contains_xy(building.footprint.shape(), grid.points[:, 0], grid.points[:, 1])] = 1.0
    root.mkdir()
    for tx in radios:
        if isinstance(model, ITUIndoorMean):
            means, regimes = model.predict_with_regime(tx, grid.points, world, tx.band)
        else:
            means = model.mean_rss_dbm(tx, grid.points, world, tx.band)
            regimes = (project.propagation.model,) * len(grid.points)
        regime_raster = np.full(grid.mask.shape, "outside_walkable_mask", dtype="U32")
        regime_raster[grid.mask] = regimes
        np.savez_compressed(
            root / f"{tx.id}.npz",
            east_m=grid.x,
            north_m=grid.y,
            walkable_mask=grid.mask,
            height_m=np.array(project.survey.height.value),
            mean_rss_dbm=grid.scatter(means),
            regime=regime_raster,
        )
    field = magnetic.at(grid.points, 0.0, indoor)
    np.savez_compressed(
        root / "magnetic_map.npz",
        east_m=grid.x,
        north_m=grid.y,
        walkable_mask=grid.mask,
        height_m=np.array(project.survey.height.value),
        magnetic_enu_ut=grid.scatter(field),
        magnetic_magnitude_ut=grid.scatter(np.linalg.norm(field, axis=1)),
        time_s=np.array(0.0),
    )
    _json(
        root / "scope.json",
        dict(
            scope="Unmodified S1 world, original transmitters, magnetic time zero; no session drift/failure/replacement/furniture or receiver effects",
            evidence_label="E0",
            axis_order="[north_index, east_index, optional_ENU_component]",
            shape=list(grid.mask.shape),
            valid_cells=int(grid.mask.sum()),
            spacing_m=project.survey.spacing.value,
            height_m=project.survey.height.value,
            missing="NaN outside walkable_mask; no interpolation",
        ),
    )
