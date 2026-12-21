"""Analytic frame cases and deterministic property-based terrestrial round trips."""

import math

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import ValidationError

from thesisim.core.errors import GeometryError
from thesisim.world.geodesy import (
    GeodeticPosition,
    LocalFrame,
    compass_to_yaw,
    default_geodesy,
    ecef_to_geodetic,
    geodetic_to_ecef,
    yaw_to_compass,
)


def test_default_anchor_provenance_and_analytic_axes() -> None:
    preset = default_geodesy()
    assert preset.ellipsoid.semimajor_axis.provenance.verified
    assert not preset.anchor.latitude.provenance.verified
    a = preset.ellipsoid.semimajor_axis.value
    b = a * (1 - 1 / preset.ellipsoid.inverse_flattening.value)
    cases = [
        (0.0, 0.0, (a, 0, 0)),
        (0.0, math.pi / 2, (0, a, 0)),
        (math.pi / 2, 0.0, (0, 0, b)),
        (-math.pi / 2, 0.0, (0, 0, -b)),
    ]
    for lat, lon, xyz in cases:
        point = GeodeticPosition(latitude_rad=lat, longitude_rad=lon, height_m=0.0)
        assert geodetic_to_ecef(point, preset.ellipsoid) == pytest.approx(xyz, abs=1e-8)
        back = ecef_to_geodetic(xyz, preset.ellipsoid)
        assert back.latitude_rad == pytest.approx(lat, abs=1e-13)
        assert back.height_m == pytest.approx(0, abs=1e-8)
    frame = LocalFrame(
        anchor=GeodeticPosition(latitude_rad=0.0, longitude_rad=0.0, height_m=0.0),
        ellipsoid=preset.ellipsoid,
        anchor_provenance=preset.anchor.latitude.provenance,
    )
    translated = geodetic_to_ecef(frame.to_geodetic((10.0, 20.0, 30.0)), preset.ellipsoid)
    assert translated == pytest.approx((a + 30, 10, 20), abs=1e-7)


@given(
    st.floats(-math.pi / 2, math.pi / 2, allow_nan=False),
    st.floats(-math.pi, math.pi, allow_nan=False),
    st.floats(-1000, 10000, allow_nan=False),
    st.tuples(*(st.floats(-1000, 1000, allow_nan=False) for _ in range(3))),
)
@settings(max_examples=100, database=None, derandomize=True)
def test_geodetic_and_local_roundtrips(lat: float, lon: float, height: float, enu: tuple) -> None:
    preset = default_geodesy()
    point = GeodeticPosition(latitude_rad=lat, longitude_rad=lon, height_m=height)
    back = ecef_to_geodetic(geodetic_to_ecef(point, preset.ellipsoid), preset.ellipsoid)
    assert back.latitude_rad == pytest.approx(lat, abs=1e-12)
    assert back.longitude_rad == pytest.approx(lon, abs=1e-12)
    assert back.height_m == pytest.approx(height, abs=1e-6)
    frame = LocalFrame(
        anchor=point,
        ellipsoid=preset.ellipsoid,
        anchor_provenance=preset.anchor.latitude.provenance,
    )
    assert frame.to_enu(frame.to_geodetic(enu)) == pytest.approx(enu, abs=1e-6)
    assert frame.to_enu(point) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "yaw,compass", [(0, math.pi / 2), (math.pi / 2, 0), (math.pi, 3 * math.pi / 2)]
)
def test_heading_conventions(yaw: float, compass: float) -> None:
    assert yaw_to_compass(yaw) == pytest.approx(compass)
    assert compass_to_yaw(compass) == pytest.approx(yaw)


def test_geodesy_rejects_invalid_units_domains_and_nonfinite_inputs() -> None:
    preset = default_geodesy()
    for vector in [(0.0, 0.0, 0.0), (float("nan"), 1.0, 2.0), (1e9, 0.0, 0.0)]:
        with pytest.raises(GeometryError):
            ecef_to_geodetic(vector, preset.ellipsoid)
    with pytest.raises(GeometryError, match="finite"):
        yaw_to_compass(float("inf"))
    with pytest.raises(ValidationError):
        GeodeticPosition(latitude_rad=2.0, longitude_rad=0.0, height_m=0.0)
    raw = preset.anchor.model_dump()
    raw["latitude"]["unit"] = "rad"
    with pytest.raises(ValidationError, match="units"):
        type(preset.anchor).model_validate(raw)
