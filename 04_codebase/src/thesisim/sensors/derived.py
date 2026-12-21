"""Optional event-driven output clocks/noise/faults after truth-free step/PDR algorithms."""

from importlib.resources import files
import json
import math
from typing import Any, Literal, Self

import numpy as np
from pydantic import model_validator
import yaml

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.measurements import OdometryQuality, PdrObservation, StepObservation, StepQuality
from thesisim.core.rng import RandomStreams
from thesisim.sensors.clock import SensorClock
from thesisim.sensors.faults import FaultLink, FaultRule
from thesisim.sensors.optional_config import ChannelConfig


class DerivedOutputConfig(ConfigModel):
    """Candidate-rate cap and output instrument; absent blocks preserve historical behavior.

    Offset gates source receipt time. Latency is additional delivery delay; jitter
    changes only the observed timestamp. Rate is a cap, not invented periodic
    steps or displacement samples. Step faults affect prominence, never counters.
    """

    clock: SensorClock
    instrument: ChannelConfig

    @model_validator(mode="after")
    def valid_output(self) -> Self:
        """Two supported channels, with positive prominence and finite PDR lengths."""
        if self.clock.id not in ("step_detector", "pdr"):
            raise ValueError("Derived output clock must be step_detector or pdr")
        c = self.instrument
        unit = "m/s2" if self.clock.id == "step_detector" else "m"
        if c.sigma.unit != unit:
            raise ValueError(f"Derived output instrument requires {unit}")
        if self.clock.id == "step_detector":
            if c.minimum.value <= 0:
                raise ValueError("Step prominence ADC minimum must be positive")
        elif not c.minimum.value < 0 < c.maximum.value or not math.isfinite(
            math.sqrt(2) * max(abs(c.minimum.value), abs(c.maximum.value))
        ):
            raise ValueError("PDR output ADC must span zero and have finite vector norms")
        return self


def default_derived_output(kind: Literal["step_detector", "pdr"]) -> DerivedOutputConfig:
    """Load declared E0 transport defaults, used only when an output block is selected."""
    raw = yaml.safe_load(
        files("thesisim.presets").joinpath("derived_output.yaml").read_text("utf-8")
    )
    return DerivedOutputConfig.model_validate_json(json.dumps(raw[kind]))


class DerivedOutput:
    """Advance transport on every algorithm candidate, including disabled/lost reports."""

    def __init__(
        self, config: DerivedOutputConfig, rules: tuple[FaultRule, ...], streams: RandomStreams
    ) -> None:
        self.config = config
        self.kind = config.clock.id
        self.channel = "prominence" if self.kind == "step_detector" else "displacement"
        self.dimension = 1 if self.kind == "step_detector" else 2
        self.faults = FaultLink(
            self.kind, self.channel, self.dimension, config.instrument.sigma.unit, rules, streams
        )
        self.jitter = streams.generator(f"derived_output/{self.kind}/timestamp")
        self.dropout = streams.generator(f"derived_output/{self.kind}/dropout")
        self.noise = streams.generator(f"derived_output/{self.kind}/white")
        self.last_time: float | None = None
        self.last_index = -1
        self.last_slot: float | None = None
        self.emitted = 0

    def sample(
        self,
        observation: StepObservation | PdrObservation,
        zones: frozenset[str] = frozenset(),
    ) -> tuple[StepObservation | PdrObservation | None, dict[str, Any]]:
        """Apply causal delivery/quality controls without altering the source algorithm.

        Caller selects zones at candidate source-report time in the synthesis
        layer. No true pose or membership enters the detector or odometer.
        """
        now = observation.report_time_s
        if (
            observation.sensor != self.kind
            or observation.index != self.last_index + 1
            or (self.last_time is not None and now <= self.last_time)
        ):
            raise ConfigError(
                "Derived output requires every consecutive candidate in source-report order"
            )
        clock, c = self.config.clock, self.config.instrument
        jitter = float(self.jitter.uniform(-1.0, 1.0)) * clock.timestamp_jitter.value
        lost = bool(self.dropout.random() < clock.dropout_probability.value)
        noise = self.noise.normal(size=self.dimension) * c.sigma.value
        timestamp, report_time = observation.timestamp_s + jitter, now + clock.latency.value
        if not math.isfinite(timestamp) or not math.isfinite(report_time):
            raise ConfigError("Derived output timestamp/report clock overflowed")
        before_offset = now < clock.offset.value
        limited = self.last_slot is not None and now - self.last_slot < 1 / clock.rate.value
        eligible = clock.enabled and not before_offset and not limited
        if eligible:
            self.last_slot = now  # Dropped attempts still consume this rate opportunity.
        ideal = (
            (observation.step.prominence_mps2,)
            if isinstance(observation, StepObservation)
            else observation.value
        )
        fault = self.faults.sample(
            now, ideal, tuple(noise), zones=zones, available=eligible and not lost
        )
        self.last_time, self.last_index = now, observation.index
        status = (
            "disabled"
            if not clock.enabled
            else "before_offset"
            if before_offset
            else "rate_limited"
            if limited
            else "clock_dropout"
            if lost
            else "fault_dropout"
            if fault.value is None
            else "reported"
        )
        audit: dict[str, Any] = dict(
            sensor=self.kind,
            channel_id=self.channel,
            index=observation.index,
            source_report_time_s=now,
            source_timestamp_s=observation.timestamp_s,
            ideal_value=ideal,
            unit=c.sigma.unit,
            zone_ids=sorted(zones),
            active_fault_ids=fault.active_rule_ids,
            noise_sigma_scale=fault.sigma_scale,
            eligible=eligible,
            clock_dropped=lost,
            rate_limited=limited,
            status=status,
            reported=False,
            clipped=None,
        )
        if fault.value is None:
            return None, audit
        raw = np.asarray(fault.value)
        lo, hi, quantum = c.minimum.value, c.maximum.value, c.quantum.value
        clipped = (raw < lo) | (raw > hi)
        values = np.clip(raw, lo, hi)
        if quantum:
            values = quantum * np.rint(values / quantum)
        clipped |= (values < lo) | (values > hi)
        values = np.clip(values, lo, hi)
        audit["clipped"] = [bool(v) for v in clipped]
        if isinstance(observation, StepObservation):
            result: StepObservation | PdrObservation = StepObservation(
                **(
                    observation.model_dump()
                    | {
                        "timestamp_s": timestamp,
                        "report_time_s": report_time,
                        "step": StepQuality(
                            count=observation.step.count, prominence_mps2=float(values[0])
                        ),
                    }
                )
            )
        else:
            vector = float(values[0]), float(values[1])
            length = math.hypot(*vector)
            if length == 0:
                audit["status"] = "zero_displacement"
                return None, audit
            quality = (
                observation.odometry
                if vector == observation.value
                else OdometryQuality(
                    heading_rad=math.atan2(vector[1], vector[0]),
                    step_length_m=length,
                    step_count=observation.odometry.step_count,
                )
            )
            result = PdrObservation(
                **(
                    observation.model_dump()
                    | {
                        "timestamp_s": timestamp,
                        "report_time_s": report_time,
                        "value": vector,
                        "odometry": quality,
                    }
                )
            )
        audit["reported"] = True
        self.emitted += 1
        return result, audit
