"""Firewalled semantic trajectory and exact door-crossing event records."""

from typing import Literal

from pydantic import Field

from thesisim.core.config import ConfigModel
from thesisim.truth.device import DeviceSample


class TrajectorySample(ConfigModel):
    """Synthetic body/device orientation state with deterministic map membership.

    Multiple zones can overlap. Building/room boundary ties use the first sorted
    ID; no membership means None. Positions remain explicitly body referenced.
    """

    device: DeviceSample
    building_id: str | None
    room_id: str | None
    zone_ids: tuple[str, ...]
    segment_label: str
    activity_label: str
    horizontal_speed_mps: float = Field(ge=0)


class DoorCrossing(ConfigModel):
    """Two-sided finite-portal passage; times are independent of output samples.

    time_s is first arrival at the door plane. departure_time_s records the end
    of any dwell at the plane. Direction is relative to the oriented wall normal,
    never an implicit indoor/outdoor classification. Position is planar ENU m.
    """

    index: int = Field(ge=1)
    time_s: float = Field(ge=0)
    departure_time_s: float = Field(ge=0)
    building_id: str
    door_id: str
    direction: Literal[-1, 1]
    route_distance_m: float = Field(ge=0)
    position_enu_m: tuple[float, float]
