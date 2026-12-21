"""Firewalled centerline schema: immutable, finite, explicit SI fields."""

import pytest
from pydantic import ValidationError

from thesisim.truth.kinematics import KinematicSample


def test_sample_roundtrip_finite_fields_and_immutability() -> None:
    sample = KinematicSample(
        time_s=0.0,
        path_distance_m=0.0,
        position_enu_m=(0.0, 0.0),
        velocity_enu_mps=(0.0, 0.0),
        acceleration_enu_mps2=(0.0, 0.0),
        speed_mps=0.0,
        heading_rad=0.0,
        yaw_rate_radps=0.0,
        phase="rest",
    )
    assert KinematicSample.model_validate_json(sample.model_dump_json()) == sample
    with pytest.raises(ValidationError, match="frozen"):
        sample.speed_mps = 1.0
    for field, value in (
        ("time_s", -1.0),
        ("speed_mps", float("inf")),
        ("position_enu_m", (0.0, float("nan"))),
        ("phase", "seated"),
    ):
        with pytest.raises(ValidationError):
            KinematicSample(**{**sample.model_dump(), field: value})
