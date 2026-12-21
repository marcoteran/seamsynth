"""Firewalled carrying-orientation truth; no phone translation or sensor measurements."""

from typing import Literal

from pydantic import Field

from thesisim.core.config import ConfigModel
from thesisim.truth.gait import GaitSample

CarryingMode = Literal["handheld_texting", "swinging_hand", "trouser_pocket", "phone_call"]
Vector3 = tuple[float, float, float]
Matrix3 = tuple[Vector3, Vector3, Vector3]


class DeviceSample(ConfigModel):
    """Synthetic orientation at body.time_s (seconds), with the unchanged body state.

    Matrices actively map column vectors from device axes (right, top, screen
    outward) to body (forward, left, up) or local ENU. They include mounting
    misalignment. ENU Euler angles use Rz(yaw) Ry(pitch) Rx(roll), in radians;
    the matrix remains authoritative at Euler singularities. Angular velocity
    is expressed in actual device axes, rad/s, before any sensor noise/bias.
    During transitions carrying_mode names the target, transition_from the
    source, and transition_fraction the smooth blend weight. Body-reference
    position is not a phone position; device lever arms are not modeled here.
    """

    body: GaitSample
    carrying_mode: CarryingMode
    transition_from: CarryingMode | None = None
    transition_fraction: float = Field(ge=0, le=1)
    rotation_device_to_body: Matrix3
    rotation_device_to_enu: Matrix3
    attitude_enu_rpy_rad: Vector3
    angular_velocity_device_radps: Vector3
