"""Deterministic native direct-path propagation over immutable world geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from shapely import LineString, Point, STRtree
from shapely.geometry.base import BaseGeometry

from thesisim.core.errors import ConfigError
from thesisim.rf.config import Band, PropagationConfig, Transmitter
from thesisim.world.composition import World
from thesisim.world.geometry import Aperture, Solid, Wall, obstacles

FloatArray = NDArray[np.float64]


class PropagationModel(Protocol):
    """RF backend: receiver matrix N x 3 ENU meters to N mean RSS values in dBm."""

    def mean_rss_dbm(
        self, tx: Transmitter, rx_points: FloatArray, world: World, band: Band
    ) -> FloatArray:
        """Compute deterministic mean dBm, without fading, noise or missingness."""
        ...

    def describe(self) -> dict[str, object]:
        """Return exact equations, geometry assumptions and parameter provenance."""
        ...


def receiver_points(points: FloatArray) -> FloatArray:
    """Require finite N x 3 ENU input; preserve empty arrays for batch composition."""
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ConfigError("Receiver positions must be a finite N x 3 ENU-meter array")
    return values


@dataclass(frozen=True, slots=True)
class PathObstruction:
    """One penetrated object's full material loss, counted once per direct path."""

    building_id: str
    object_id: str
    material: str
    loss_db: float


class NativePropagation:
    """Log-distance, continuous dual-slope or material multi-wall propagation.

    Walls are 2D extrusions with unlimited height. A path must enter a polygon's
    interior for positive length: tangency/boundary travel does not count. An open
    door removes its leaf loss. Furniture is counted once, not once per face.
    Optional saturation is S*(1-exp(-sum(loss)/S)), a declared assumption, not
    an implementation of a verified COST/ITU formula. Neighbor blocks have no
    material in the world schema and are explicitly excluded from attenuation.
    """

    def __init__(self, config: PropagationConfig) -> None:
        if config.model in ("itu_p1238_style", "raytrace_2d"):
            raise ConfigError(f"Use make_propagation for the {config.model} backend")
        self.config = config
        self._world: World | None = None
        self._shapes: tuple[BaseGeometry, ...] = ()
        self._objects: tuple[tuple[str, str, str], ...] = ()
        self._tree: STRtree | None = None

    def _index(self, world: World) -> None:
        if self._world is world:
            return
        shapes: list[BaseGeometry] = []
        objects: list[tuple[str, str, str]] = []
        for building in world.buildings:
            elements: tuple[Wall | Aperture | Solid, ...] = (
                *building.walls,
                *building.apertures,
                *building.solids,
            )
            materials = {obj.id: obj.material for obj in elements}
            for name, shape in sorted(obstacles(building).items()):
                if not shape.is_empty:
                    world.config.materials.get(materials[name])
                    shapes.append(shape)
                    objects.append((building.id, name, materials[name]))
        self._world = world
        self._shapes, self._objects = tuple(shapes), tuple(objects)
        self._tree = STRtree(shapes)

    def obstructions(
        self, tx: Transmitter, rx_point: tuple[float, float, float], world: World, band: Band
    ) -> tuple[PathObstruction, ...]:
        """Inspect exact material crossings; positive interior overlap is NLOS."""
        receiver_points(np.array([rx_point]))
        if band != tx.band:
            raise ConfigError("Requested band differs from transmitter band")
        self._index(world)
        start, end = tx.position_enu_m[:2], rx_point[:2]
        if tx.position_enu_m == rx_point:
            return ()
        path = Point(start) if start == end else LineString((start, end))
        assert self._tree is not None
        result = []
        for i in sorted(self._tree.query(path).tolist()):
            shape = self._shapes[i]
            hit = (
                shape.contains(path)
                if isinstance(path, Point)
                else path.relate_pattern(shape, "1********")
            )
            if hit:
                building_id, object_id, name = self._objects[i]
                material = world.config.materials.get(name)
                loss = material.loss_24 if band == "2.4GHz" else material.loss_5
                result.append(PathObstruction(building_id, object_id, name, loss.value))
        return tuple(result)

    def mean_rss_dbm(
        self, tx: Transmitter, rx_points: FloatArray, world: World, band: Band
    ) -> FloatArray:
        """Evaluate clamped slant range, optional penetrations and antenna response."""
        points = receiver_points(rx_points)
        if band != tx.band:
            raise ConfigError("Requested band differs from transmitter band")
        delta = points - np.asarray(tx.position_enu_m)
        distance = np.maximum(np.linalg.norm(delta, axis=1), self.config.reference_distance.value)
        d0, n = self.config.reference_distance.value, self.config.exponent.value
        attenuation = 10 * n * np.log10(distance / d0)
        if self.config.model == "dual_slope":
            b = self.config.breakpoint.value
            attenuation = 10 * n * np.log10(np.minimum(distance, b) / d0)
            attenuation += (
                10 * self.config.far_exponent.value * np.log10(np.maximum(distance / b, 1))
            )
        elif self.config.model == "multi_wall":
            loss = np.array(
                [
                    sum(obj.loss_db for obj in self.obstructions(tx, tuple(p), world, band))
                    for p in points
                ]
            )
            if self.config.saturation_loss is not None:
                ceiling = self.config.saturation_loss.value
                loss = -ceiling * np.expm1(-loss / ceiling)
            attenuation += loss
        if tx.antenna == "cosine":
            angle = np.arctan2(delta[:, 1], delta[:, 0]) - tx.antenna_heading.value
            # Power pattern: max(back-floor, max(cos(angle),0)**exponent).
            floor = 10 ** (-tx.antenna_back_loss.value / 10)
            power = np.maximum(floor, np.maximum(np.cos(angle), 0) ** tx.antenna_exponent.value)
            attenuation -= 10 * np.log10(power)
        rss = tx.reference_rss.value - attenuation
        if not np.isfinite(rss).all():
            raise ConfigError("RF parameters/coordinates exceed representable numerical range")
        return np.asarray(rss, dtype=np.float64)

    def describe(self) -> dict[str, object]:
        """Report inspectable equations and all physical configuration provenance."""
        return {
            "backend": "native",
            "config": self.config.model_dump(mode="json"),
            "log_distance": "RSS0 - 10*n*log10(max(d,d0)/d0)",
            "dual_slope": "RSS0 - 10*n*log10(min(max(d,d0),b)/d0) - 10*n_far*log10(max(d/b,1))",
            "multi_wall": "log_distance - sum(per-object material loss)",
            "saturation": "S*(1-exp(-sum(loss)/S)); declared_assumption",
            "geometry": "3D slant range; 2D unlimited-height obstacles; each object counted once",
            "exclusions": ["neighbor blocks without material", "diffraction", "reflections"],
            "evidence_label": "E0",
            "calibrated": False,
        }


def make_propagation(config: PropagationConfig) -> PropagationModel:
    """Construct a supported backend; optional imports never affect native defaults."""
    if config.model == "itu_p1238_style":
        from thesisim.rf.itu import ITUIndoorMean

        return ITUIndoorMean(config)
    if config.model == "raytrace_2d":
        from thesisim.rf.raytrace import RayTrace2D

        return RayTrace2D(config)
    return NativePropagation(config)
