"""Headless canvas heatmap overlays (REQ-GUI-025): RSS, coverage, GNSS quality, |B| (no Qt).

Each overlay is a regular ENU raster of a *generator* field of the run's saved project,
evaluated with the published models and no new numerics:

- ``rss``: mean RSS of one transmitter (``PropagationModel.mean_rss_dbm``), without
  shadowing, fading, body loss, receiver response or missingness;
- ``coverage``: number of transmitters whose mean device response
  (``gain * mean RSS + offset`` of the saved ``ReceiverProfile``) reaches the sensitivity of
  their technology; no detection probability, packet loss or scan timing;
- ``gnss_quality``: the GNSS error-sigma scale of ``GnssReceiver.environment`` (regime,
  facade penetration and quality zones), the hidden synthesis context of the S3 generator;
- ``magnetic``: |B| in µT of ``MagneticField.at`` at time zero, with indoor weight 1 inside
  building footprints (as ``thesisim.radiomap.raster``).

These are views of the simulator's hidden ground-truth fields, never available to an
estimator, and synthetic E0. Cells outside the body-clear walkable mask are NaN.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from shapely import contains_xy

from thesisim.core.errors import ConfigError
from thesisim.core.rng import RandomStreams
from thesisim.gnss.receiver import GnssReceiver
from thesisim.magnetic.field import MagneticField
from thesisim.radiomap.raster import field_grid
from thesisim.rf.config import Transmitter
from thesisim.rf.propagation import FloatArray, make_propagation
from thesisim.sensors.project import InertialProject
from thesisim.world.composition import World

OverlayKind = Literal["rss", "coverage", "gnss_quality", "magnetic"]
OVERLAY_KINDS: tuple[OverlayKind, ...] = ("rss", "coverage", "gnss_quality", "magnetic")
DEFAULT_SPACING_M = 1.0
"""Default overlay cell size [m] (a display choice, not a survey design)."""

GENERATOR_NOTE = "generator field of the saved project; hidden from estimators; synthetic E0"


@dataclass(frozen=True)
class OverlayRaster:
    """One overlay raster: rows are north, columns east; NaN outside the walkable mask."""

    kind: OverlayKind
    title: str
    unit: str
    east_m: FloatArray
    north_m: FloatArray
    values: FloatArray
    spacing_m: float
    height_m: float
    note: str

    @property
    def finite_range(self) -> tuple[float, float]:
        """Minimum and maximum over finite cells (``(nan, nan)`` when none)."""
        finite = self.values[np.isfinite(self.values)]
        if not finite.size:
            return (float("nan"), float("nan"))
        return (float(finite.min()), float(finite.max()))


def _indoor(world: World, points: FloatArray) -> FloatArray:
    indoor = np.zeros(len(points))
    for building in world.buildings:
        inside = contains_xy(building.footprint.shape(), points[:, 0], points[:, 1])
        indoor[inside] = 1.0
    return indoor


def overlay_raster(
    project: InertialProject,
    world: World,
    transmitters: tuple[Transmitter, ...],
    kind: OverlayKind,
    *,
    transmitter_id: str | None = None,
    spacing_m: float = DEFAULT_SPACING_M,
    height_m: float = 1.0,
) -> OverlayRaster:
    """Evaluate one overlay on a regular grid of the body-clear walkable space.

    Args:
        project: Saved S3 project of the run (radio, GNSS and magnetic configuration).
        world: Composed world of ``project``.
        transmitters: Placed radios of the run (``thesisim.render.scene.transmitters_of``).
        kind: ``rss``, ``coverage``, ``gnss_quality`` or ``magnetic``.
        transmitter_id: Required for ``rss``: the transmitter to show.
        spacing_m: Cell size [m]; positive.
        height_m: Receiver height above ground [m]; positive.

    Raises:
        ConfigError: when the project lacks the block the overlay needs, the transmitter is
            unknown, or the grid is invalid (``field_grid`` rules).
    """
    grid = field_grid(world, spacing_m, height_m)
    points = grid.points
    if kind in ("rss", "coverage"):
        if project.radio is None or not transmitters:
            raise ConfigError("This run has no radio block: no RSS or coverage overlay")
        model = make_propagation(project.radio.propagation)
        if kind == "rss":
            tx = next((t for t in transmitters if t.id == transmitter_id), None)
            if tx is None:
                raise ConfigError(f"Unknown transmitter {transmitter_id!r} for the RSS overlay")
            values = model.mean_rss_dbm(tx, points, world, tx.band)
            return OverlayRaster(
                "rss",
                f"Mean RSS of {tx.id} ({tx.technology})",
                "dBm",
                grid.x,
                grid.y,
                grid.scatter(values),
                spacing_m,
                height_m,
                "mean path-loss field only (no shadowing, fading, body loss or receiver "
                f"response); {GENERATOR_NOTE}",
            )
        profile = project.radio.receiver
        count = np.zeros(len(points))
        for tx in transmitters:
            response = (
                profile.gain.value * model.mean_rss_dbm(tx, points, world, tx.band)
                + profile.offset.value
            )
            floor = (
                profile.ble_sensitivity.value
                if tx.technology == "ble"
                else profile.wifi_sensitivity.value
            )
            count += response >= floor
        return OverlayRaster(
            "coverage",
            "Coverage: transmitters above sensitivity",
            "count",
            grid.x,
            grid.y,
            grid.scatter(count),
            spacing_m,
            height_m,
            "mean device response >= technology sensitivity (no detection probability, "
            f"packet loss or scan timing); {GENERATOR_NOTE}",
        )
    if kind == "gnss_quality":
        if project.gnss is None:
            raise ConfigError("This run has no GNSS block: no GNSS quality overlay")
        receiver = GnssReceiver(world, project.gnss, (), RandomStreams(project.run_seed))
        values = np.array(
            [
                receiver.environment((float(p[0]), float(p[1]), float(p[2]))).sigma_scale
                for p in points
            ]
        )
        return OverlayRaster(
            "gnss_quality",
            "GNSS error-sigma scale (regime and quality zones)",
            "× nominal σ",
            grid.x,
            grid.y,
            grid.scatter(values),
            spacing_m,
            height_m,
            f"GnssReceiver.environment sigma_scale; {GENERATOR_NOTE}",
        )
    if kind == "magnetic":
        field = MagneticField(world, project.magnetic, RandomStreams(project.survey_seed))
        vectors = field.at(points, 0.0, _indoor(world, points))
        return OverlayRaster(
            "magnetic",
            "Magnetic field magnitude |B| at t = 0",
            "µT",
            grid.x,
            grid.y,
            grid.scatter(np.linalg.norm(vectors, axis=1)),
            spacing_m,
            height_m,
            f"MagneticField.at (main field, object dipoles, seeded perturbation); {GENERATOR_NOTE}",
        )
    raise ConfigError(f"Unknown overlay kind {kind!r}; choose one of {OVERLAY_KINDS}")
