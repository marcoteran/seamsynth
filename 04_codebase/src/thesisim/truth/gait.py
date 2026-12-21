"""Firewalled synthetic step completions and body gait state, without phone sensors."""

from pydantic import Field

from thesisim.core.config import ConfigModel
from thesisim.truth.posture import PostureSample


class StepEvent(ConfigModel):
    """Completion of one planned arclength step, not an observed foot strike.

    index is one-based across the run; leg_index is zero-based in the POI route.
    time_s is absolute simulation time. Length/distance are walking-route meters,
    excluding chair transfers and vertical motion. Position is the ENU body center
    on the planar path, not a foot position. An event may coincide with arrival
    at a dwell/turn boundary and remains owned by the arriving leg.
    """

    index: int = Field(ge=1)
    leg_index: int = Field(ge=0)
    time_s: float = Field(gt=0)
    route_distance_m: float = Field(gt=0)
    step_length_m: float = Field(gt=0)
    position_enu_m: tuple[float, float]


class GaitSample(PostureSample):
    """Body-reference ENU state after vertical lift and body-yaw sway.

    Inherited heading_rad/yaw_rate_radps now describe the swaying body. The
    centerline fields preserve the original walking/turn heading. Planar
    position and derivatives remain identical to PostureSample. Up is still a
    body reference, not phone altitude. step_phase is in [0, 1), with None
    outside walking; cadence_hz is instantaneous speed / planned step length.
    Step events are separate from these regular samples so none are lost at
    low sampling rates. No device attitude or complete truth-log schema yet.
    """

    centerline_heading_rad: float
    centerline_yaw_rate_radps: float
    leg_index: int | None = Field(default=None, ge=0)
    step_phase: float | None = Field(default=None, ge=0, lt=1)
    step_length_m: float | None = Field(default=None, gt=0)
    cadence_hz: float = Field(default=0.0, ge=0)
    vertical_offset_m: float = Field(default=0.0, ge=0)
    heading_sway_rad: float = 0.0
