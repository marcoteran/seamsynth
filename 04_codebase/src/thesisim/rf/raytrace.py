"""Optional native 2D image-method ray tracing (REQ-RF-021); off by default, E0 only.

The model adds specular wall reflections to the direct path of the material multi-wall
model. Walls are the same 2D unlimited-height obstacle polygons that ``multi_wall`` uses;
every polygon edge is a candidate mirror whose amplitude reflection magnitude comes from
the world's material table. Unfolded path length is the 3D slant range of the image path
(vertical walls preserve the vertical offset), so reflection order 0 reproduces
``multi_wall`` and an empty world reproduces ``log_distance``.

Not a validated propagation model: no diffraction, scattering, floor/ceiling reflection,
polarization or angle-dependent reflection; amplitudes follow the configured log-distance
exponent. Nothing here is calibrated or measured (evidence label E0).
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
import shapely
from numpy.typing import NDArray
from pydantic import Field, model_validator
from shapely import STRtree
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.rf.config import Band, PropagationConfig, Transmitter
from thesisim.rf.propagation import FloatArray, receiver_points
from thesisim.world.composition import World
from thesisim.world.geometry import Aperture, Solid, Wall, obstacles
from thesisim.world.materials import quantity

IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

SPEED_OF_LIGHT_M_S = 299_792_458.0
"""Exact by the SI definition of the metre; used only for the coherent phase."""

SIDE_TOLERANCE_M = 1e-9
"""Numerical tolerance: endpoints closer than this to a mirror line do not reflect."""

LOSS_NUDGE_M = 1e-9
"""Reflection points move this far off the mirror before leg losses are evaluated, so
floating-point error cannot count the mirror's own polygon as penetrated."""

COHERENT_FLOOR = 1e-30
"""Relative power floor (-300 dB below the strongest path) for exact coherent nulls."""

LEG_CHUNK = 200_000
"""Leg segments evaluated per vectorized Shapely call (memory bound, not physics)."""


def _assumption(note: str) -> Provenance:
    return Provenance(kind="declared_assumption", reference=None, note=note, verified=False)


def _frequency(value_hz: float, band: str) -> PhysicalParameter:
    return PhysicalParameter(
        value=value_hz,
        unit="Hz",
        provenance=_assumption(
            f"Nominal {band} carrier for the coherent phase only; an engineering "
            "placeholder, not a channel plan or measured value."
        ),
    )


class RaytraceSettings(ConfigModel):
    """Image-method options; the physical defaults are declared assumptions.

    Attributes:
        max_order: Maximum number of specular reflections per path (0 = direct only).
            Image count grows roughly as (number of faces) ** order.
        summation: ``power`` adds path powers (incoherent, no wavelength-scale fringes);
            ``coherent`` adds complex amplitudes with free-space phase -2*pi*d/lambda and
            a phase of pi per reflection (real negative coefficient, declared).
        frequency_24: Carrier for coherent phase in the 2.4GHz band, hertz.
        frequency_5: Carrier for coherent phase in the 5GHz band, hertz.
        max_image_sources: Guard on the pruned image tree size; exceeding it raises.
        cache_entries: Least-recently-used result cache size (0 disables caching).
    """

    max_order: int = Field(default=2, ge=0, le=3)
    summation: Literal["power", "coherent"] = "power"
    frequency_24: PhysicalParameter = Field(default_factory=lambda: _frequency(2.44e9, "2.4GHz"))
    frequency_5: PhysicalParameter = Field(default_factory=lambda: _frequency(5.5e9, "5GHz"))
    max_image_sources: int = Field(default=200_000, ge=1)
    cache_entries: int = Field(default=32, ge=0, le=4096)

    @model_validator(mode="after")
    def positive_frequencies(self) -> Self:
        """Require explicit hertz and strictly positive carriers."""
        quantity(self.frequency_24, "Hz", positive=True)
        quantity(self.frequency_5, "Hz", positive=True)
        return self


@dataclass(frozen=True, slots=True)
class _Scene:
    """World obstacles as Shapely polygons plus oriented mirror faces (ENU meters)."""

    shapes: NDArray[np.object_]
    tree: STRtree
    loss_24: FloatArray
    loss_5: FloatArray
    face_a: FloatArray
    face_b: FloatArray
    face_normal: FloatArray
    face_reflection: FloatArray
    face_object: IntArray


def _polygons(shape: BaseGeometry) -> list[Polygon]:
    return [part for part in shapely.get_parts(shape).tolist() if isinstance(part, Polygon)]


def _scene(world: World) -> _Scene:
    shapes: list[BaseGeometry] = []
    loss_24: list[float] = []
    loss_5: list[float] = []
    face_a: list[tuple[float, float]] = []
    face_b: list[tuple[float, float]] = []
    reflection: list[float] = []
    owner: list[int] = []
    for building in world.buildings:
        elements: tuple[Wall | Aperture | Solid, ...] = (
            *building.walls,
            *building.apertures,
            *building.solids,
        )
        materials = {obj.id: obj.material for obj in elements}
        for name, shape in sorted(obstacles(building).items()):
            if shape.is_empty:
                continue
            material = world.config.materials.get(materials[name])
            index = len(shapes)
            shapes.append(shape)
            loss_24.append(material.loss_24.value)
            loss_5.append(material.loss_5.value)
            gamma = material.reflection_magnitude.value
            if gamma <= 0:
                continue
            for polygon in _polygons(shape):
                oriented = orient(polygon, sign=1.0)
                for ring in (oriented.exterior, *oriented.interiors):
                    coords = np.asarray(ring.coords, dtype=np.float64)[:, :2]
                    for start, end in zip(coords[:-1], coords[1:], strict=True):
                        if np.hypot(*(end - start)) > SIDE_TOLERANCE_M:
                            face_a.append((float(start[0]), float(start[1])))
                            face_b.append((float(end[0]), float(end[1])))
                            reflection.append(gamma)
                            owner.append(index)
    a = np.asarray(face_a, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(face_b, dtype=np.float64).reshape(-1, 2)
    edge = b - a
    length = np.hypot(edge[:, 0], edge[:, 1])
    # Oriented rings keep material on the left, so the right-hand normal points outward.
    normal = np.column_stack((edge[:, 1], -edge[:, 0])) / np.where(length > 0, length, 1)[:, None]
    geometry = np.empty(len(shapes), dtype=object)
    geometry[:] = shapes
    return _Scene(
        shapes=geometry,
        tree=STRtree(shapes),
        loss_24=np.asarray(loss_24, dtype=np.float64),
        loss_5=np.asarray(loss_5, dtype=np.float64),
        face_a=a,
        face_b=b,
        face_normal=normal,
        face_reflection=np.asarray(reflection, dtype=np.float64),
        face_object=np.asarray(owner, dtype=np.int64),
    )


def _mirror(points: FloatArray, a: FloatArray, normal: FloatArray) -> FloatArray:
    """Reflect points (S x 2) across the lines through a (S x 2) with unit normals."""
    signed = np.einsum("ij,ij->i", points - a, normal)
    return np.asarray(points - 2 * signed[:, None] * normal, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class _Paths:
    """Valid reflected paths of one order, one row per (image sequence, receiver)."""

    receiver: IntArray
    faces: IntArray  # P x order mirror face indices, tx side first
    points: FloatArray  # P x order x 2 reflection points, tx side first
    unfolded_2d: FloatArray
    gamma: FloatArray
    order: int


class RayTrace2D:
    """Direct path plus specular image-method reflections up to ``max_order``.

    Each path's mean level is the multi-wall expression evaluated on its unfolded length:
    ``RSS0 - 10 n log10(max(d,d0)/d0) - L + 20 log10(prod |Gamma|) + G_tx(departure)``,
    where ``L`` sums every penetrated obstacle's band loss over all legs (optionally
    saturated as in ``multi_wall``). Paths are combined by power or coherent summation.
    """

    def __init__(self, config: PropagationConfig, settings: RaytraceSettings | None = None) -> None:
        if config.model != "raytrace_2d":
            raise ConfigError("RayTrace2D requires propagation model 'raytrace_2d'")
        self.config = config
        self.settings = settings if settings is not None else RaytraceSettings()
        self._world: World | None = None
        self._scene: _Scene | None = None
        self._cache: OrderedDict[tuple[str, str, str], FloatArray] = OrderedDict()

    def _index(self, world: World) -> _Scene:
        if self._world is not world or self._scene is None:
            self._world, self._scene = world, _scene(world)
            self._cache.clear()
        return self._scene

    # Geometry -------------------------------------------------------------------------

    def _image_tree(self, scene: _Scene, source: FloatArray) -> list[tuple[IntArray, FloatArray]]:
        """Return per order k: face sequences (S x k) and final images (S x 2)."""
        levels: list[tuple[IntArray, FloatArray]] = []
        faces = np.arange(len(scene.face_a), dtype=np.int64)
        if self.settings.max_order == 0 or not len(faces):
            return levels
        side = np.einsum("ij,ij->i", source[None, :] - scene.face_a, scene.face_normal)
        first = faces[side > SIDE_TOLERANCE_M]
        sequences = first[:, None]
        images = _mirror(
            np.repeat(source[None, :], len(first), 0),
            scene.face_a[first],
            scene.face_normal[first],
        )
        total = len(first)
        levels.append((sequences, images))
        for _ in range(1, self.settings.max_order):
            # An image must lie strictly outside the next mirror (necessary for a real path).
            sides = (
                np.einsum("sk,fk->sf", images, scene.face_normal)
                - np.einsum("fk,fk->f", scene.face_a, scene.face_normal)[None, :]
            )
            valid = sides > SIDE_TOLERANCE_M
            valid &= faces[None, :] != sequences[:, -1:]
            parent, face = np.nonzero(valid)
            total += len(parent)
            if total > self.settings.max_image_sources:
                raise ConfigError(
                    f"raytrace_2d image tree exceeds max_image_sources="
                    f"{self.settings.max_image_sources}; lower max_order or simplify the world"
                )
            sequences = np.column_stack((sequences[parent], face)).astype(np.int64)
            images = _mirror(images[parent], scene.face_a[face], scene.face_normal[face])
            levels.append((sequences, images))
            if not len(parent):
                break
        return levels

    def _trace(
        self, scene: _Scene, sequences: IntArray, images: FloatArray, rx: FloatArray
    ) -> _Paths:
        """Back-trace every image sequence to every receiver; keep valid specular paths."""
        order = sequences.shape[1]
        source_images = [images]
        # Recover intermediate images I_1..I_k (I_k is given) by unmirroring backwards.
        for j in range(order - 1, 0, -1):
            face = sequences[:, j]
            source_images.insert(
                0, _mirror(source_images[0], scene.face_a[face], scene.face_normal[face])
            )
        receivers: list[IntArray] = []
        face_rows: list[IntArray] = []
        reflection_points: list[FloatArray] = []
        unfolded: list[FloatArray] = []
        gammas: list[FloatArray] = []
        block = max(1, 2_000_000 // max(len(rx), 1))
        for lo in range(0, len(sequences), block):
            hi = min(lo + block, len(sequences))
            query = np.broadcast_to(rx[None, :, :], (hi - lo, len(rx), 2)).copy()
            valid = np.ones((hi - lo, len(rx)), dtype=np.bool_)
            hits: list[FloatArray] = []
            for j in range(order - 1, -1, -1):
                face = sequences[lo:hi, j]
                a = scene.face_a[face][:, None, :]
                edge = (scene.face_b[face] - scene.face_a[face])[:, None, :]
                normal = scene.face_normal[face][:, None, :]
                image = source_images[j][lo:hi][:, None, :]
                side = np.sum((query - a) * normal, axis=2)
                direction = query - image
                denominator = np.sum(direction * normal, axis=2)
                valid &= side > SIDE_TOLERANCE_M
                safe = np.where(valid, denominator, 1.0)
                t = np.sum((a - image) * normal, axis=2) / safe
                point = image + t[:, :, None] * direction
                u = np.sum((point - a) * edge, axis=2) / np.sum(edge * edge, axis=2)
                valid &= (u > 0) & (u < 1)
                hits.insert(0, point)
                query = point
            seq, rec = np.nonzero(valid)
            if not len(seq):
                continue
            receivers.append(rec.astype(np.int64))
            face_rows.append(sequences[lo:hi][seq])
            reflection_points.append(np.stack([hit[seq, rec] for hit in hits], axis=1))
            final = images[lo:hi][seq]
            offset = rx[rec] - final
            unfolded.append(np.hypot(offset[:, 0], offset[:, 1]))
            gammas.append(np.prod(scene.face_reflection[sequences[lo:hi][seq]], axis=1))
        if not receivers:
            empty = np.zeros(0, dtype=np.float64)
            none = np.zeros((0, order), dtype=np.int64)
            return _Paths(none[:, 0], none, np.zeros((0, order, 2)), empty, empty, order)
        return _Paths(
            np.concatenate(receivers),
            np.concatenate(face_rows),
            np.concatenate(reflection_points),
            np.concatenate(unfolded),
            np.concatenate(gammas),
            order,
        )

    # Losses ---------------------------------------------------------------------------

    def _segment_losses(
        self, scene: _Scene, start: FloatArray, end: FloatArray, object_loss: FloatArray
    ) -> FloatArray:
        """Sum the band loss of every obstacle whose interior a 2D segment enters.

        Same predicate as ``NativePropagation.obstructions``: interior overlap of positive
        length (DE-9IM ``1********``); zero-length segments use point containment. Each
        object counts once per segment, summed in ascending object order.
        """
        total = np.zeros(len(start), dtype=np.float64)
        for lo in range(0, len(start), LEG_CHUNK):
            s, e = start[lo : lo + LEG_CHUNK], end[lo : lo + LEG_CHUNK]
            degenerate = np.all(s == e, axis=1)
            geometry = np.empty(len(s), dtype=object)
            if (~degenerate).any():
                geometry[~degenerate] = shapely.linestrings(
                    np.stack((s[~degenerate], e[~degenerate]), axis=1)
                )
            if degenerate.any():
                geometry[degenerate] = shapely.points(s[degenerate])
            pairs = np.asarray(scene.tree.query(geometry), dtype=np.int64)
            if not pairs.size:
                continue
            segment, obj = pairs[0], pairs[1]
            order = np.lexsort((obj, segment))
            segment, obj = segment[order], obj[order]
            point_rows = degenerate[segment]
            hit = np.zeros(len(segment), dtype=np.bool_)
            line_rows = ~point_rows
            if line_rows.any():
                hit[line_rows] = np.asarray(
                    shapely.relate_pattern(
                        geometry[segment[line_rows]], scene.shapes[obj[line_rows]], "1********"
                    ),
                    dtype=np.bool_,
                )
            if point_rows.any():
                hit[point_rows] = np.asarray(
                    shapely.contains(scene.shapes[obj[point_rows]], geometry[segment[point_rows]]),
                    dtype=np.bool_,
                )
            total[lo : lo + len(s)] = np.bincount(
                segment[hit], weights=object_loss[obj[hit]], minlength=len(s)
            )
        return total

    def _saturate(self, loss: FloatArray) -> FloatArray:
        if self.config.saturation_loss is None:
            return loss
        ceiling = self.config.saturation_loss.value
        return np.asarray(-ceiling * np.expm1(-loss / ceiling), dtype=np.float64)

    def _antenna_db(self, tx: Transmitter, departure: FloatArray) -> FloatArray:
        """Transmit power-pattern gain in dB along 2D departure vectors (N x 2)."""
        if tx.antenna != "cosine":
            return np.zeros(len(departure), dtype=np.float64)
        angle = np.arctan2(departure[:, 1], departure[:, 0]) - tx.antenna_heading.value
        floor = 10 ** (-tx.antenna_back_loss.value / 10)
        power = np.maximum(floor, np.maximum(np.cos(angle), 0) ** tx.antenna_exponent.value)
        return np.asarray(10 * np.log10(power), dtype=np.float64)

    # Public API -----------------------------------------------------------------------

    def mean_rss_dbm(
        self, tx: Transmitter, rx_points: FloatArray, world: World, band: Band
    ) -> FloatArray:
        """Mean dBm at N x 3 ENU-meter receivers: deterministic, no fading or noise."""
        points = receiver_points(rx_points)
        if band != tx.band:
            raise ConfigError("Requested band differs from transmitter band")
        scene = self._index(world)
        key = (
            tx.model_dump_json(),
            band,
            hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest() + str(points.shape),
        )
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key].copy()
        rss = self._compute(tx, points, scene, band)
        if self.settings.cache_entries:
            self._cache[key] = rss.copy()
            while len(self._cache) > self.settings.cache_entries:
                self._cache.popitem(last=False)
        return rss

    def _compute(
        self, tx: Transmitter, points: FloatArray, scene: _Scene, band: Band
    ) -> FloatArray:
        if not len(points):
            return np.zeros(0, dtype=np.float64)
        object_loss = scene.loss_24 if band == "2.4GHz" else scene.loss_5
        source3 = np.asarray(tx.position_enu_m, dtype=np.float64)
        source = source3[:2]
        d0, n = self.config.reference_distance.value, self.config.exponent.value
        rx = points[:, :2]
        dz = points[:, 2] - source3[2]

        # Direct path: exactly the multi_wall operations, in the same order.
        delta = points - source3
        slant = np.linalg.norm(delta, axis=1)
        distance = np.maximum(slant, d0)
        attenuation = 10 * n * np.log10(distance / d0)
        same = np.all(points == source3, axis=1)
        direct_loss = np.zeros(len(points), dtype=np.float64)
        if (~same).any():
            starts = np.repeat(source[None, :], int((~same).sum()), 0)
            direct_loss[~same] = self._segment_losses(scene, starts, rx[~same], object_loss)
        attenuation += self._saturate(direct_loss)
        attenuation -= self._antenna_db(tx, delta[:, :2])
        level = [np.asarray(tx.reference_rss.value - attenuation, dtype=np.float64)]
        receiver = [np.arange(len(points), dtype=np.int64)]
        length = [slant]
        bounces = [np.zeros(len(points), dtype=np.int64)]

        for sequences, images in self._image_tree(scene, source):
            paths = self._trace(scene, sequences, images, rx)
            if not len(paths.receiver):
                continue
            normals = scene.face_normal[paths.faces]
            nudged = paths.points + LOSS_NUDGE_M * normals
            nodes = np.concatenate(
                (
                    np.repeat(source[None, None, :], len(paths.receiver), 0),
                    nudged,
                    rx[paths.receiver][:, None, :],
                ),
                axis=1,
            )
            legs = nodes.shape[1] - 1
            starts = nodes[:, :-1].reshape(-1, 2)
            ends = nodes[:, 1:].reshape(-1, 2)
            loss = self._segment_losses(scene, starts, ends, object_loss)
            loss = loss.reshape(-1, legs).sum(axis=1)
            unfolded = np.hypot(paths.unfolded_2d, dz[paths.receiver])
            path_attenuation = 10 * n * np.log10(np.maximum(unfolded, d0) / d0)
            path_attenuation += self._saturate(loss)
            path_attenuation -= 20 * np.log10(paths.gamma)
            path_attenuation -= self._antenna_db(tx, paths.points[:, 0] - source)
            level.append(np.asarray(tx.reference_rss.value - path_attenuation, dtype=np.float64))
            receiver.append(paths.receiver)
            length.append(unfolded)
            bounces.append(np.full(len(paths.receiver), paths.order, dtype=np.int64))

        rss = self._combine(
            np.concatenate(level),
            np.concatenate(receiver),
            np.concatenate(length),
            np.concatenate(bounces),
            len(points),
            band,
        )
        if not np.isfinite(rss).all():
            raise ConfigError("RF parameters/coordinates exceed representable numerical range")
        return rss

    def _combine(
        self,
        level: FloatArray,
        receiver: IntArray,
        length: FloatArray,
        bounces: IntArray,
        count: int,
        band: Band,
    ) -> FloatArray:
        """Sum paths per receiver relative to the strongest one (exact for one path)."""
        strongest = np.full(count, -np.inf)
        np.maximum.at(strongest, receiver, level)
        relative = level - strongest[receiver]
        if self.settings.summation == "power":
            total = np.zeros(count, dtype=np.float64)
            np.add.at(total, receiver, 10 ** (relative / 10))
        else:
            carrier = self.settings.frequency_24 if band == "2.4GHz" else self.settings.frequency_5
            wavelength = SPEED_OF_LIGHT_M_S / carrier.value
            phase = -2 * np.pi * length / wavelength + np.pi * bounces
            # Reference phase: the first strongest path per receiver (direct paths lead).
            rank = np.lexsort((np.arange(len(level)), -level, receiver))
            first = rank[np.r_[True, receiver[rank][1:] != receiver[rank][:-1]]]
            reference = np.zeros(count, dtype=np.float64)
            reference[receiver[first]] = phase[first]
            field = np.zeros(count, dtype=np.complex128)
            np.add.at(
                field, receiver, 10 ** (relative / 20) * np.exp(1j * (phase - reference[receiver]))
            )
            total = np.maximum(np.abs(field) ** 2, COHERENT_FLOOR)
        return np.asarray(strongest + 10 * np.log10(total), dtype=np.float64)

    def describe(self) -> dict[str, object]:
        """Report equations, settings, provenance and limitations of this E0 model."""
        return {
            "backend": "raytrace_2d",
            "config": self.config.model_dump(mode="json"),
            "settings": self.settings.model_dump(mode="json"),
            "path_level": (
                "RSS0 - 10*n*log10(max(d_k,d0)/d0) - L_k + 20*log10(prod|Gamma|) + G_tx; "
                "d_k = 3D length of the unfolded image path"
            ),
            "power_sum": "10*log10(sum_k 10**(P_k/10))",
            "coherent_sum": (
                "20*log10|sum_k 10**(P_k/20)*exp(j*(-2*pi*d_k/lambda + pi*m_k))|; "
                "phase pi per reflection is a declared assumption"
            ),
            "transmission": "multi_wall obstacle loss summed over every leg of each path",
            "geometry": "2D unlimited-height obstacle edges as mirrors; vertical offset kept",
            "exclusions": [
                "diffraction",
                "scattering",
                "floor and ceiling reflections",
                "angle-dependent or complex reflection coefficients",
                "dual-slope breakpoint (single exponent n for every path)",
                "neighbor blocks without material",
            ],
            "evidence_label": "E0",
            "calibrated": False,
            "validated": False,
        }
