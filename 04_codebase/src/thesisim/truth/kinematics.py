"""Firewalled S3 centerline samples; not the complete smartphone truth-log schema."""

from typing import Literal

from pydantic import Field

from thesisim.core.config import ConfigModel

MotionPhase = Literal["accelerating", "cruising", "braking", "turning", "dwell", "rest"]


class KinematicSample(ConfigModel):
    """Synthetic planar centerline state in local ENU, seconds, meters and radians.

    Velocity and acceleration are ENU vectors in m/s and m/s². Heading is body
    centerline yaw (zero east, CCW positive), including during stationary turns.
    This type has no device attitude, steps, seating or world semantic labels;
    it must not be presented as the complete REQ-PED-014 smartphone truth log.
    Acceleration/mode are right-continuous at phase boundaries. At the terminal
    instant the sample is stationary. path_distance_m excludes dwell and turns.
    """

    time_s: float = Field(ge=0)
    path_distance_m: float = Field(ge=0)
    position_enu_m: tuple[float, float]
    velocity_enu_mps: tuple[float, float]
    acceleration_enu_mps2: tuple[float, float]
    speed_mps: float = Field(ge=0)
    heading_rad: float
    yaw_rate_radps: float
    phase: MotionPhase
    waypoint_id: str | None = None
