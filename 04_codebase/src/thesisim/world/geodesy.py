"""WGS84 geodetic/ECEF/local ENU conversion; radians and ellipsoidal meters.

Equations and parameter provenance are documented in reference/world.md.
No projection zone, orthometric/geoid correction or datum epoch is implied.
"""

from __future__ import annotations

import json
import math
from importlib.resources import files
from typing import Self

import yaml
from pydantic import Field, model_validator

from thesisim.core.config import ConfigModel
from thesisim.core.errors import GeometryError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.world.materials import quantity

Vector3 = tuple[float, float, float]


class GeodeticPosition(ConfigModel):
    """Ellipsoidal latitude/longitude in radians and height in meters.

    Height range bounds the terrestrial/smartphone use case; it excludes the
    Earth center where the geodetic inverse is singular. Longitude is canonical
    in [-pi, pi]; either endpoint is accepted.
    """

    latitude_rad: float = Field(ge=-math.pi / 2, le=math.pi / 2)
    longitude_rad: float = Field(ge=-math.pi, le=math.pi)
    height_m: float = Field(ge=-10000, le=1000000)


class Ellipsoid(ConfigModel):
    """Oblate ellipsoid specified by semimajor axis in meters and inverse flattening."""

    semimajor_axis: PhysicalParameter
    inverse_flattening: PhysicalParameter

    @model_validator(mode="after")
    def valid_ellipsoid(self) -> Self:
        """Require a positive semimajor axis and inverse flattening greater than one."""
        quantity(self.semimajor_axis, "m", positive=True)
        if quantity(self.inverse_flattening, "1", positive=True) <= 1:
            raise ValueError("inverse_flattening must exceed one for a nondegenerate ellipsoid")
        return self

    @property
    def eccentricity_squared(self) -> float:
        """Return e²=2f−f², a dimensionless geometric quantity."""
        f = 1 / self.inverse_flattening.value
        return 2 * f - f * f


class AnchorPreset(ConfigModel):
    """Editable external geodetic boundary; degrees are converted on load to radians."""

    latitude: PhysicalParameter
    longitude: PhysicalParameter
    height: PhysicalParameter

    def position(self) -> GeodeticPosition:
        """Validate degree/meter units and convert the external anchor to SI angles."""
        if self.latitude.unit != "deg" or self.longitude.unit != "deg" or self.height.unit != "m":
            raise ValueError("Anchor units must be deg, deg, m; convert explicitly")
        return GeodeticPosition(
            latitude_rad=math.radians(self.latitude.value),
            longitude_rad=math.radians(self.longitude.value),
            height_m=self.height.value,
        )

    @model_validator(mode="after")
    def validate_position(self) -> Self:
        """Validate angular range and terrestrial ellipsoidal height."""
        self.position()
        return self


class GeodesyPreset(ConfigModel):
    """Provenance-bearing WGS84 definition and editable Bogotá placeholder anchor."""

    ellipsoid: Ellipsoid
    anchor: AnchorPreset


def default_geodesy() -> GeodesyPreset:
    """Load physical constants and the explicitly unverified anchor from package YAML."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("geodesy.yaml").read_text("utf-8"))
    return GeodesyPreset.model_validate_json(json.dumps(raw))


def geodetic_to_ecef(position: GeodeticPosition, ellipsoid: Ellipsoid) -> Vector3:
    """Convert ellipsoidal radians/meters to Earth-centered Earth-fixed XYZ meters."""
    lat, lon, height = position.latitude_rad, position.longitude_rad, position.height_m
    e2 = ellipsoid.eccentricity_squared
    n = ellipsoid.semimajor_axis.value / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    return (
        (n + height) * math.cos(lat) * math.cos(lon),
        (n + height) * math.cos(lat) * math.sin(lon),
        (n * (1 - e2) + height) * math.sin(lat),
    )


def _finite_vector(vector: Vector3) -> None:
    if len(vector) != 3 or not all(math.isfinite(value) for value in vector):
        raise GeometryError("Expected three finite coordinates in meters")


def ecef_to_geodetic(vector: Vector3, ellipsoid: Ellipsoid) -> GeodeticPosition:
    """Invert ECEF XYZ meters using a bounded latitude iteration, including poles.

    Raises:
        GeometryError: Nonfinite/singular input, nonconvergence or a point outside
            the supported height interval [-10000, 1000000] meters.
    """
    _finite_vector(vector)
    x, y, z = vector
    p = math.hypot(x, y)
    a, e2 = ellipsoid.semimajor_axis.value, ellipsoid.eccentricity_squared
    if math.hypot(p, z) < a / 2:
        raise GeometryError("ECEF point is near the Earth center, outside terrestrial geodesy")
    lon = math.atan2(y, x)
    lat = math.atan2(z, p * (1 - e2))
    for _ in range(32):
        n = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
        updated = math.atan2(z + e2 * n * math.sin(lat), p)
        if abs(updated - lat) < 1e-14:
            lat = updated
            break
        lat = updated
    else:
        raise GeometryError(
            "ECEF latitude iteration did not converge; check ellipsoid and position"
        )
    n = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    # Normal projection avoids p/cos(lat), which is unstable at the poles.
    height = p * math.cos(lat) + z * math.sin(lat) - n * (1 - e2 * math.sin(lat) ** 2)
    if not -10000 <= height <= 1000000:
        raise GeometryError("ECEF point lies outside supported terrestrial height range")
    return GeodeticPosition(latitude_rad=lat, longitude_rad=lon, height_m=height)


class LocalFrame(ConfigModel):
    """Right-handed ENU tangent frame anchored on an ellipsoid, all internal angles radians."""

    anchor: GeodeticPosition
    ellipsoid: Ellipsoid
    anchor_provenance: Provenance

    def _rotation(self) -> tuple[Vector3, Vector3, Vector3]:
        lat, lon = self.anchor.latitude_rad, self.anchor.longitude_rad
        return (
            (-math.sin(lon), math.cos(lon), 0.0),
            (-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)),
            (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)),
        )

    def to_enu(self, position: GeodeticPosition) -> Vector3:
        """Return east/north/up meters relative to the anchor (not map-projected distance)."""
        point, origin = (
            geodetic_to_ecef(position, self.ellipsoid),
            geodetic_to_ecef(self.anchor, self.ellipsoid),
        )
        delta = tuple(p - o for p, o in zip(point, origin, strict=True))
        rows = self._rotation()
        return (
            sum(rows[0][i] * delta[i] for i in range(3)),
            sum(rows[1][i] * delta[i] for i in range(3)),
            sum(rows[2][i] * delta[i] for i in range(3)),
        )

    def to_geodetic(self, enu: Vector3) -> GeodeticPosition:
        """Convert east/north/up meters using the transpose rotation and ellipsoid inverse."""
        _finite_vector(enu)
        rows = self._rotation()
        origin = geodetic_to_ecef(self.anchor, self.ellipsoid)
        xyz: Vector3 = (
            origin[0] + sum(rows[i][0] * enu[i] for i in range(3)),
            origin[1] + sum(rows[i][1] * enu[i] for i in range(3)),
            origin[2] + sum(rows[i][2] * enu[i] for i in range(3)),
        )
        return ecef_to_geodetic(xyz, self.ellipsoid)


def compass_to_yaw(heading_rad: float) -> float:
    """Convert north-clockwise compass radians to east-CCW ENU yaw in [0, 2pi)."""
    if not math.isfinite(heading_rad):
        raise GeometryError("Heading must be finite radians")
    return (math.pi / 2 - heading_rad) % math.tau


def yaw_to_compass(yaw_rad: float) -> float:
    """Convert east-CCW ENU yaw radians to north-clockwise compass in [0, 2pi)."""
    return compass_to_yaw(yaw_rad)
