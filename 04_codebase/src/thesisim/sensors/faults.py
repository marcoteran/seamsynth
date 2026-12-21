"""Time/zone fault injection with explicit absence and per-link replayable state."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
from pydantic import model_validator

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter
from thesisim.core.rng import RandomStreams
from thesisim.world.geometry import Identifier
from thesisim.world.materials import quantity


class FaultRule(ConfigModel):
    """Optional half-open time window AND optional zone membership; explicit units."""

    id: Identifier
    sensor_id: Identifier
    channel_id: Identifier | None = None
    mode: Literal["hard", "degrade", "intermittent", "stuck", "bias_jump", "outlier_burst"]
    start: PhysicalParameter | None = None
    end: PhysicalParameter | None = None
    zones: tuple[Identifier, ...] = ()
    parameter: PhysicalParameter | None = None
    vector: tuple[PhysicalParameter, ...] = ()

    @model_validator(mode="after")
    def valid_rule(self) -> Self:
        """Reject ambiguous windows, unused parameters and mixed vector units."""
        if (self.start is None) != (self.end is None):
            raise ValueError("Fault time windows require both start and end")
        if self.start is None and not self.zones:
            raise ValueError("Fault needs a time window or zones")
        if self.start is not None and self.end is not None:
            if quantity(self.end, "s") <= quantity(self.start, "s"):
                raise ValueError("Fault end must follow start")
        if len(set(self.zones)) != len(self.zones):
            raise ValueError("Fault zones must be unique")
        if self.mode in ("degrade", "intermittent"):
            if self.parameter is None or self.vector:
                raise ValueError("Degrade/intermittent require one scalar parameter")
            value = quantity(self.parameter, "1")
            if (self.mode == "degrade" and value < 1) or (
                self.mode == "intermittent" and value > 1
            ):
                raise ValueError("Degrade requires sigma scale >= 1; intermittent requires p <= 1")
        elif self.parameter is not None:
            raise ValueError("Scalar parameter does not apply to this fault mode")
        if self.mode in ("bias_jump", "outlier_burst"):
            if not self.vector or len({v.unit for v in self.vector}) != 1:
                raise ValueError("Bias/outlier fault needs a nonempty single-unit vector")
            if self.mode == "outlier_burst" and any(v.value < 0 for v in self.vector):
                raise ValueError("Outlier standard deviations must be nonnegative")
        elif self.vector:
            raise ValueError("Vector does not apply to this fault mode")
        return self

    def active(self, time_s: float, zones: frozenset[str]) -> bool:
        """Both restrictions apply; zone-only and time-only faults are supported."""
        timed = self.start is None or (
            self.end is not None and self.start.value <= time_s < self.end.value
        )
        return timed and (not self.zones or bool(zones.intersection(self.zones)))


@dataclass(frozen=True, slots=True)
class FaultReport:
    """Synthesis/audit result; active fault IDs are not ordinary inference features."""

    value: tuple[float, ...] | None
    active_rule_ids: tuple[str, ...]
    sigma_scale: float


class FaultLink:
    """Own fault state for one sensor/channel and its fixed-dimensional unit vector.

    Caller supplies nominal value and a separately seeded additive noise draw.
    Degrade scales that draw's standard deviation only; it does not scale the
    nominal value. Apply before final sensor quantization/saturation. Absent
    reports never become sentinels. Sensor clocks and rules are independent.
    """

    def __init__(
        self,
        sensor_id: str,
        channel_id: str,
        dimension: int,
        unit: str,
        rules: tuple[FaultRule, ...],
        streams: RandomStreams,
    ) -> None:
        if type(dimension) is not int or dimension < 1 or not unit:
            raise ConfigError("Fault link requires a positive dimension and explicit unit")
        if len({r.id for r in rules}) != len(rules):
            raise ConfigError("Fault rule IDs must be unique")
        self.rules = tuple(
            sorted(
                (
                    r
                    for r in rules
                    if r.sensor_id == sensor_id and r.channel_id in (None, channel_id)
                ),
                key=lambda r: r.id,
            )
        )
        for rule in self.rules:
            if rule.vector and (
                len(rule.vector) != dimension or any(v.unit != unit for v in rule.vector)
            ):
                raise ConfigError("Fault vector shape/unit differs from sensor channel")
        self.dimension = dimension
        self.rng = {
            r.id: streams.generator(f"sensor_fault/{sensor_id}/{channel_id}/{r.id}")
            for r in self.rules
        }
        self.last_time: float | None = None
        self.last_value: tuple[float, ...] | None = None
        self.held_value: tuple[float, ...] | None = None

    def sample(
        self,
        time_s: float,
        nominal: tuple[float, ...],
        noise: tuple[float, ...],
        *,
        zones: frozenset[str] = frozenset(),
        available: bool = True,
    ) -> FaultReport:
        """Process increasing acquisition times, including unavailable attempts."""
        if (
            not math.isfinite(time_s)
            or time_s < 0
            or (self.last_time is not None and time_s <= self.last_time)
        ):
            raise ConfigError(
                "Fault link times must be finite, nonnegative and strictly increasing"
            )
        base, perturbation = np.asarray(nominal, dtype=float), np.asarray(noise, dtype=float)
        if (
            base.shape != (self.dimension,)
            or perturbation.shape != base.shape
            or not np.isfinite(base).all()
            or not np.isfinite(perturbation).all()
        ):
            raise ConfigError("Fault link needs finite nominal/noise vectors of its declared shape")
        scale, stuck = 1.0, False
        bias = np.zeros(self.dimension)
        active = []
        for rule in self.rules:
            rng = self.rng[rule.id]
            lost = (
                bool(rng.random() < rule.parameter.value)
                if rule.mode == "intermittent" and rule.parameter
                else False
            )
            outlier = rng.normal(size=self.dimension) if rule.mode == "outlier_burst" else None
            if not rule.active(time_s, zones):
                continue
            active.append(rule.id)
            if rule.mode == "hard" or lost:
                available = False
            elif rule.mode == "degrade" and rule.parameter:
                scale = max(scale, rule.parameter.value)
            elif rule.mode == "stuck":
                stuck = True
            elif rule.vector:
                vector = np.array([v.value for v in rule.vector])
                bias += vector if outlier is None else vector * outlier
        if not stuck:
            self.held_value = None
        value = None
        if available:
            result = base + scale * perturbation + bias
            if not np.isfinite(result).all():
                raise ConfigError("Fault-injected value overflowed")
            candidate = tuple(float(v) for v in result)
            if stuck:
                if self.held_value is None:
                    self.held_value = self.last_value if self.last_value is not None else candidate
                value = self.held_value
            else:
                value = candidate
            self.last_value = value
        self.last_time = time_s
        return FaultReport(value, tuple(active), scale)
