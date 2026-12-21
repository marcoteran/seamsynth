"""Synthetic street geometry and configurable quality-zone descriptors."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from importlib.resources import files
from typing import Literal, Self

import yaml
from pydantic import model_validator
from shapely import LineString, Point, Polygon

from thesisim.core.config import ConfigModel
from thesisim.core.errors import GeometryError
from thesisim.core.provenance import PhysicalParameter
from thesisim.world.geometry import Coordinate, Polygon2, Zone
from thesisim.world.materials import quantity
from thesisim.world.office_generator import rectangle


class StreetConfig(ConfigModel):
    """Street dimensions in meters; GNSS descriptors are scenario assumptions."""

    sidewalk_width: PhysicalParameter
    road_width: PhysicalParameter
    building_offset: PhysicalParameter
    street_margin: PhysicalParameter
    crosswalk_width: PhysicalParameter
    crosswalk_x: PhysicalParameter
    canyon_start: PhysicalParameter
    canyon_length: PhysicalParameter
    transition_width: PhysicalParameter
    neighbor_width: PhysicalParameter
    neighbor_depth: PhysicalParameter
    neighbor_height: PhysicalParameter
    canyon_sigma_scale: PhysicalParameter
    canyon_bias: PhysicalParameter
    canyon_outlier_probability: PhysicalParameter
    canyon_availability_probability: PhysicalParameter
    canyon_tau: PhysicalParameter
    rain_enabled: bool

    @model_validator(mode="after")
    def valid_units(self) -> Self:
        """Check units, positive extents and probability bounds without simulating GNSS."""
        for name in type(self).model_fields:
            value = getattr(self, name)
            if not isinstance(value, PhysicalParameter):
                continue
            unit = (
                "1"
                if name.endswith(("scale", "probability"))
                else "s"
                if name.endswith("tau")
                else "m"
            )
            quantity(value, unit, positive=not name.endswith(("probability", "bias")))
            if name.endswith("probability") and value.value > 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        return self


class QualityZone(ConfigModel):
    """GNSS zone parameters: sigma multiplier, ENU bias magnitude and stochastic descriptors.

    sigma_scale multiplies standard deviation, not variance. Rain is only a
    scenario proxy; no L-band rain attenuation calculation is performed here.
    """

    zone: Zone
    sigma_scale: PhysicalParameter
    bias_m: PhysicalParameter
    outlier_probability: PhysicalParameter
    availability_probability: PhysicalParameter
    tau_s: PhysicalParameter

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Reject invalid units, nonpositive scales/times and probabilities above one."""
        quantity(self.sigma_scale, "1", positive=True)
        quantity(self.bias_m, "m")
        quantity(self.tau_s, "s", positive=True)
        for probability in (self.outlier_probability, self.availability_probability):
            if quantity(probability, "1") > 1:
                raise ValueError("Quality-zone probabilities must be in [0, 1]")
        return self


def buffered_quality_zone(
    zone_id: str,
    anchor: Sequence[Coordinate],
    radius: PhysicalParameter,
    kind: Literal["urban_canyon", "rain", "custom"],
    *,
    sigma_scale: PhysicalParameter,
    bias_m: PhysicalParameter,
    outlier_probability: PhysicalParameter,
    availability_probability: PhysicalParameter,
    tau_s: PhysicalParameter,
    quad_segments: int = 8,
) -> QualityZone:
    """Generate a quality zone as an ENU buffer of radius r around a point or polyline.

    One anchor coordinate buffers a point; two or more buffer a round-capped
    polyline. The resulting vertices are stored explicitly, so the saved zone is
    an ordinary polygon that replays without recomputing the buffer, and a new
    radius yields a new configuration rather than editing an existing one.
    """
    r = quantity(radius, "m", positive=True)
    if not 1 <= quad_segments <= 64:
        raise GeometryError("Buffer quad_segments must lie in [1, 64]")
    if not anchor or not all(len(c) == 2 and all(map(math.isfinite, c)) for c in anchor):
        raise GeometryError("Buffer anchor needs finite ENU coordinates")
    path = Point(anchor[0]) if len(anchor) == 1 else LineString(anchor)
    if len(anchor) > 1 and path.length <= 0:
        raise GeometryError("Buffer polyline must have positive length")
    shape = path.buffer(r, quad_segs=quad_segments)
    if not isinstance(shape, Polygon) or shape.is_empty:
        raise GeometryError("Buffer did not produce a single polygon")
    footprint = Polygon2(
        exterior=tuple((float(x), float(y)) for x, y in shape.exterior.coords[:-1]),
        holes=tuple(
            tuple((float(x), float(y)) for x, y in ring.coords[:-1]) for ring in shape.interiors
        ),
        provenance=radius.provenance,
    )
    return QualityZone(
        zone=Zone(id=zone_id, footprint=footprint, tags=(kind, "gnss_degraded")),
        sigma_scale=sigma_scale,
        bias_m=bias_m,
        outlier_probability=outlier_probability,
        availability_probability=availability_probability,
        tau_s=tau_s,
    )


class Neighbor(ConfigModel):
    """Nonwalkable neighboring footprint and declared façade height in meters."""

    id: str
    footprint: Polygon2
    height: PhysicalParameter


class Outdoor(ConfigModel):
    """Walkable sidewalks/crosswalk, nonwalkable road, neighbors and semantic zones."""

    walkable: tuple[Polygon2, ...]
    road: Polygon2
    zones: tuple[Zone, ...]
    quality_zones: tuple[QualityZone, ...]
    neighbors: tuple[Neighbor, ...]


def default_street_config() -> StreetConfig:
    """Load assumption-only dimensions/descriptors from the shipped street YAML."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("street.yaml").read_text("utf-8"))
    return StreetConfig.model_validate_json(json.dumps(raw))


def generate_street(config: StreetConfig, building_width_m: float) -> Outdoor:
    """Generate the street south of A; B's façade is at y=−(2 sidewalk+road).

    All positions/distances are local ENU meters. Positive crosswalk width and
    known street extents are validated again during whole-world composition.
    """
    c = config
    s, road, offset, margin = (
        c.sidewalk_width.value,
        c.road_width.value,
        c.building_offset.value,
        c.street_margin.value,
    )
    left, length = -margin, offset + building_width_m + 2 * margin
    provenance = c.sidewalk_width.provenance

    def rect(x: float, y: float, w: float, h: float) -> Polygon2:
        return rectangle(x, y, w, h, provenance)

    sidewalk_a = rect(left, -s, length, s)
    sidewalk_b = rect(left, -2 * s - road, length, s)
    crosswalk = rect(
        c.crosswalk_x.value - c.crosswalk_width.value / 2, -s - road, c.crosswalk_width.value, road
    )
    road_polygon = rect(left, -s - road, length, road)
    zones = [
        Zone(id="sidewalk-A", footprint=sidewalk_a, tags=("sidewalk",)),
        Zone(id="sidewalk-B", footprint=sidewalk_b, tags=("sidewalk",)),
        Zone(id="crosswalk", footprint=crosswalk, tags=("crosswalk",)),
        Zone(id="road", footprint=road_polygon, tags=("road",)),
    ]
    canyon = Zone(
        id="canyon",
        footprint=rect(c.canyon_start.value, -s, c.canyon_length.value, s),
        tags=("urban_canyon", "gnss_degraded"),
    )
    zones.append(canyon)
    quality = [
        QualityZone(
            zone=canyon,
            sigma_scale=c.canyon_sigma_scale,
            bias_m=c.canyon_bias,
            outlier_probability=c.canyon_outlier_probability,
            availability_probability=c.canyon_availability_probability,
            tau_s=c.canyon_tau,
        )
    ]
    if c.rain_enabled:
        rain = Zone(id="rain", footprint=sidewalk_b, tags=("rain", "gnss_degraded"))
        zones.append(rain)
        quality.append(quality[0].model_copy(update={"zone": rain}))
    nw, nd = c.neighbor_width.value, c.neighbor_depth.value
    neighbors = (
        Neighbor(
            id="neighbor-north",
            footprint=rect(c.canyon_start.value, 0, nw, nd),
            height=c.neighbor_height,
        ),
        Neighbor(
            id="neighbor-south",
            footprint=rect(c.canyon_start.value, -2 * s - road - nd, nw, nd),
            height=c.neighbor_height,
        ),
    )
    return Outdoor(
        walkable=(sidewalk_a, sidewalk_b, crosswalk),
        road=road_polygon,
        zones=tuple(zones),
        quality_zones=tuple(quality),
        neighbors=neighbors,
    )
