"""Deterministic multi-rate acquisition attempts with distinct stamped/report clocks."""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Self

from pydantic import model_validator

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter
from thesisim.core.rng import RandomStreams
from thesisim.world.geometry import Identifier
from thesisim.world.materials import quantity


class SensorClock(ConfigModel):
    """Explicit Hz/s/dimensionless parameters; uniform timestamp half-width in s.

    Jitter changes the device timestamp, not physical acquisition or delivery.
    It can make timestamps negative or nonmonotone, as a faulty device clock can.
    """

    id: Identifier
    enabled: bool = True
    rate: PhysicalParameter
    offset: PhysicalParameter
    latency: PhysicalParameter
    timestamp_jitter: PhysicalParameter
    dropout_probability: PhysicalParameter

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """No implicit units, negative durations or probabilities beyond one."""
        quantity(self.rate, "Hz", positive=True)
        for value in (self.offset, self.latency, self.timestamp_jitter):
            quantity(value, "s")
        if quantity(self.dropout_probability, "1") > 1:
            raise ValueError("Sensor dropout probability must be in [0, 1]")
        return self


@dataclass(frozen=True, slots=True)
class AcquisitionAttempt:
    """Internal synthesis event; exact acquisition time must not leak to inference.

    A dropped attempt is an audit record, not an observation with an imputed value.
    Report time denotes planned delivery even when the observation is dropped.
    """

    sensor_id: str
    index: int
    acquisition_time_s: float
    timestamp_s: float
    report_time_s: float
    dropped: bool


def _count(clock: SensorClock, duration_s: float) -> int:
    """Count inclusive integer ticks without accumulated period additions."""
    if not clock.enabled or clock.offset.value > duration_s:
        return 0
    raw = (duration_s - clock.offset.value) * clock.rate.value
    if not math.isfinite(raw) or raw > 10_000_000:
        raise ConfigError("Sensor clock exceeds 10000000 acquisition attempts")
    count = math.floor(raw) + 1
    # Floating multiplication may round to a neighboring integer. Compare using
    # the same division/addition expression that defines the actual event clock.
    while count and clock.offset.value + (count - 1) / clock.rate.value > duration_s:
        count -= 1
    if clock.offset.value + count / clock.rate.value <= duration_s:
        count += 1
    if count > 1 and 1 / clock.rate.value < math.ulp(
        clock.offset.value + (count - 1) / clock.rate.value
    ):
        raise ConfigError("Sensor acquisition period is not representable at this clock offset")
    return count


def acquisition_schedule(
    clocks: tuple[SensorClock, ...],
    duration_s: float,
    streams: RandomStreams,
    *,
    max_attempts: int = 10_000_000,
) -> Iterator[AcquisitionAttempt]:
    """Merge fixed-rate streams by causal delivery; keep dropped and late attempts.

    Validation runs when iteration begins. Storage scales with sensor count,
    not event count. Sensor ID and tick index break simultaneous-report ties.
    Adding/reordering unrelated sensors leaves existing per-sensor events intact.
    """
    if not math.isfinite(duration_s) or duration_s < 0:
        raise ConfigError("Sensor acquisition duration must be finite and nonnegative")
    if type(max_attempts) is not int or not 1 <= max_attempts <= 10_000_000:
        raise ConfigError("max_attempts must be an integer in [1, 10000000]")
    if len({clock.id for clock in clocks}) != len(clocks):
        raise ConfigError("Sensor clock IDs must be unique, including disabled clocks")
    counts = [_count(clock, duration_s) for clock in clocks]
    if sum(counts) > max_attempts:
        raise ConfigError("Combined sensor clocks exceed max_attempts")

    def attempts(clock: SensorClock, count: int) -> Iterator[AcquisitionAttempt]:
        jitter = streams.generator(f"sensor_clock/{clock.id}/timestamp")
        dropout = streams.generator(f"sensor_clock/{clock.id}/dropout")
        for index in range(count):
            acquired = clock.offset.value + index / clock.rate.value
            stamp = acquired + float(jitter.uniform(-1.0, 1.0)) * clock.timestamp_jitter.value
            report = acquired + clock.latency.value
            if not math.isfinite(stamp) or not math.isfinite(report):
                raise ConfigError("Sensor timestamp/report clock overflowed")
            yield AcquisitionAttempt(
                clock.id,
                index,
                acquired,
                stamp,
                report,
                bool(dropout.random() < clock.dropout_probability.value),
            )

    yield from heapq.merge(
        *(attempts(clock, count) for clock, count in zip(clocks, counts, strict=True)),
        key=lambda event: (event.report_time_s, event.sensor_id, event.index),
    )
