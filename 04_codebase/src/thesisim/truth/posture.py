"""Firewalled synthetic body-reference state, not device attitude or full truth logs."""

from typing import Literal

from pydantic import Field

from thesisim.core.config import ConfigModel
from thesisim.truth.kinematics import MotionPhase

Posture = Literal["upright", "seated", "sitting", "rising", "seat_transfer"]


class PostureSample(ConfigModel):
    """Body-reference ENU kinematics (m, s, rad) with explicit chair-support identity.

    Up is height above the planar floor, not phone altitude. route_distance_m
    excludes chair transfers and vertical motion. heading is body yaw, which
    may oppose velocity during a backward chair transfer. No gait/device model,
    room/segment labels, steps, crossing events or full REQ-PED-014 log yet.
    """

    time_s: float = Field(ge=0)
    route_distance_m: float = Field(ge=0)
    position_enu_m: tuple[float, float, float]
    velocity_enu_mps: tuple[float, float, float]
    acceleration_enu_mps2: tuple[float, float, float]
    heading_rad: float
    yaw_rate_radps: float
    posture: Posture
    motion_phase: MotionPhase | None
    dwell: bool
    waypoint_id: str | None = None
    support_building_id: str | None = None
    support_chair_id: str | None = None
