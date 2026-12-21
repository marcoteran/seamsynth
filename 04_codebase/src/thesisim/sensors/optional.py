"""Optional E0 synthesis with separate safe observations and forbidden truth audit."""

import math
from typing import Any, Literal, cast

import numpy as np
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from thesisim.core.errors import ConfigError
from thesisim.core.measurements import ScalarObservation, RelativePoseInterval, VioObservation
from thesisim.core.rng import RandomStreams
from thesisim.sensors.clock import AcquisitionAttempt, _count
from thesisim.sensors.faults import FaultLink, FaultRule
from thesisim.sensors.optional_config import ChannelConfig, OptionalSensorsConfig
from thesisim.world.composition import World
from thesisim.world.geometry import obstacles


class _Channel:
    """One independent white-noise/fault/ADC stream, advanced even when unavailable."""

    def __init__(
        self,
        sensor: str,
        name: str,
        config: ChannelConfig,
        dimension: int,
        rules: tuple[FaultRule, ...],
        streams: RandomStreams,
    ) -> None:
        self.sensor, self.name, self.config, self.dimension = sensor, name, config, dimension
        self.noise = streams.generator(f"optional/{sensor}/{name}/white")
        self.fault = FaultLink(sensor, name, dimension, config.sigma.unit, rules, streams)

    def sample(
        self,
        event: AcquisitionAttempt,
        ideal: tuple[float, ...],
        bias: tuple[float, ...],
        indoor: bool,
        zones: frozenset[str],
        available: bool,
        nlos: bool | None = None,
    ) -> tuple[tuple[float, ...] | None, tuple[bool, ...], dict[str, Any]]:
        c = self.config
        noise = self.noise.normal(size=self.dimension) * c.sigma.value
        report = self.fault.sample(
            event.acquisition_time_s,
            tuple(a + b for a, b in zip(ideal, bias, strict=True)),
            tuple(noise),
            zones=zones,
            available=available and not event.dropped,
        )
        row = dict(
            sensor=self.sensor,
            channel_id=self.name,
            index=event.index,
            acquisition_time_s=event.acquisition_time_s,
            ideal=ideal,
            hidden_error=bias,
            unit=c.sigma.unit,
            indoor=indoor,
            zone_ids=sorted(zones),
            nlos=nlos,
            available=available,
            clock_dropped=event.dropped,
            active_fault_ids=report.active_rule_ids,
            noise_sigma_scale=report.sigma_scale,
            reported=report.value is not None,
        )
        if report.value is None:
            return None, (), row
        raw = np.asarray(report.value)
        lo, hi, quantum = c.minimum.value, c.maximum.value, c.quantum.value
        clipped = (raw < lo) | (raw > hi)
        output = np.clip(raw, lo, hi)
        if quantum:
            output = quantum * np.rint(output / quantum)
        clipped |= (output < lo) | (output > hi)
        output = np.clip(output, lo, hi)
        return tuple(float(v) for v in output), tuple(bool(v) for v in clipped), row


class OptionalSensors:
    """Independent clocked instruments; synthesis inputs never enter observation metadata."""

    def __init__(
        self,
        world: World,
        config: OptionalSensorsConfig,
        rules: tuple[FaultRule, ...],
        streams: RandomStreams,
    ) -> None:
        self.config = config
        self.clocks = tuple(
            c.clock
            for c in (config.barometer, config.vio, config.uwb, config.context)
            if c.clock.enabled
        )
        self.kinds = tuple(c.id for c in self.clocks)
        self.last: dict[str, AcquisitionAttempt] = {}
        self.channels: dict[tuple[str, str], _Channel] = {}
        for sensor, name, channel, dimension in (
            ("barometer", "pressure", config.barometer.channel, 1),
            ("vio", "translation", config.vio.translation, 2),
            ("vio", "heading", config.vio.heading, 1),
            *(("uwb", a.id, config.uwb.channel, 1) for a in config.uwb.anchors),
            *(("context", c.id, c.channel, 1) for c in config.context.channels),
        ):
            self.channels[sensor, name] = _Channel(sensor, name, channel, dimension, rules, streams)
        zones = (
            *world.outdoor.zones,
            *world.transition_zones,
            *(z for b in world.buildings for z in b.zones),
        )
        if set(config.vio.low_texture_zones) - {z.id for z in zones}:
            raise ConfigError("VIO low-texture zone is not in the world")
        self.low_texture = set(config.vio.low_texture_zones) | {
            z.id for z in zones if set(z.tags) & set(config.vio.low_texture_tags)
        }
        self.weather_rng = streams.generator("optional/barometer/weather")
        self.weather = 0.0
        b = config.barometer
        altitude = world.config.geodesy.anchor.height.value + b.floor_up.value
        exponent = -(altitude - b.reference_height.value) / b.scale_height.value
        try:
            self.pressure = b.reference_pressure.value * math.exp(exponent)
        except OverflowError as exc:
            raise ConfigError("Barometer pressure exponent overflowed") from exc
        if not math.isfinite(self.pressure) or self.pressure <= 0:
            raise ConfigError("Barometer pressure must remain finite and positive")
        self.previous_pose: tuple[float, float, float] | None = None
        self.previous_tracking = False
        self.distance = 0.0
        self.heading_error = config.vio.initial_heading_error.value
        self.anchor_positions = {
            a.id: tuple(p.value for p in a.position) for a in config.uwb.anchors
        }
        self.nlos_rng = {
            a.id: streams.generator(f"optional/uwb/{a.id}/nlos") for a in config.uwb.anchors
        }
        shapes: list[BaseGeometry] = []
        for building in world.buildings:
            ids = {w.id for w in building.walls} | {a.id for a in building.apertures}
            shapes.extend(shape for name, shape in obstacles(building).items() if name in ids)
        self.obstacles = STRtree(shapes)

    def validate_budget(self, duration_s: float, max_attempts: int) -> None:
        """Bound the expanded audit rows before any bundle is created."""
        multipliers = {"barometer": 1, "vio": 2, "uwb": len(self.config.uwb.anchors), "context": 4}
        count = sum(_count(c, duration_s) * multipliers[c.id] for c in self.clocks)
        if count > max_attempts:
            raise ConfigError("Optional sensor expanded audit exceeds max_attempts")

    def nlos(self, position: tuple[float, float, float], anchor: tuple[float, ...]) -> bool:
        """Positive-length wall-interior crossing; boundary tangencies do not obstruct."""
        if position[:2] == anchor[:2]:
            point = Point(position[:2])
            return any(
                self.obstacles.geometries[i].contains(point) for i in self.obstacles.query(point)
            )
        ray = LineString((position[:2], anchor[:2]))
        return any(
            ray.relate_pattern(self.obstacles.geometries[i], "1********")
            for i in self.obstacles.query(ray)
        )

    def sample(
        self,
        event: AcquisitionAttempt,
        position: tuple[float, float, float],
        heading_rad: float,
        indoor: bool,
        zones: frozenset[str] = frozenset(),
    ) -> tuple[list[ScalarObservation | VioObservation], list[dict[str, Any]]]:
        """Advance every capture; return observations and a separately stored hidden audit."""
        previous = self.last.get(event.sensor_id)
        time = event.acquisition_time_s
        if (
            event.sensor_id not in self.kinds
            or not math.isfinite(time)
            or time < 0
            or event.index != (previous.index + 1 if previous else 0)
            or (previous is not None and time <= previous.acquisition_time_s)
        ):
            raise ConfigError("Optional sensor requires every consecutive acquisition attempt")
        if len(position) != 3 or not all(math.isfinite(v) for v in (*position, heading_rad)):
            raise ConfigError("Optional synthesis requires finite position and heading")
        if event.sensor_id == "vio":
            result = self._vio(event, previous, position, heading_rad, indoor, zones)
            self.last[event.sensor_id] = event
            return result
        values: list[tuple[str, float, float, bool, bool | None]] = []
        if event.sensor_id == "barometer":
            b = self.config.barometer
            dt = time - (previous.acquisition_time_s if previous else 0)
            self.weather += b.weather_diffusion.value * math.sqrt(dt) * self.weather_rng.normal()
            bias = (
                self.weather
                + b.weather_drift.value * time
                + (b.indoor_offset.value if indoor else 0)
            )
            values.append(("pressure", self.pressure, float(bias), True, None))
        elif event.sensor_id == "uwb":
            u = self.config.uwb
            for name, anchor in sorted(self.anchor_positions.items()):
                distance = math.dist(position, anchor)
                obstructed = self.nlos(position, anchor)
                spread = self.nlos_rng[name].exponential() * u.nlos_spread.value
                values.append(
                    (
                        name,
                        distance,
                        float(u.nlos_bias.value + spread) if obstructed else 0,
                        distance <= u.maximum_range.value,
                        obstructed,
                    )
                )
        else:
            for c in sorted(self.config.context.channels, key=lambda c: c.id):
                values.append((c.id, c.indoor.value if indoor else c.outdoor.value, 0, True, None))
        observations: list[ScalarObservation | VioObservation] = []
        rows = []
        for name, ideal, bias, available, nlos in values:
            channel = self.channels[event.sensor_id, name]
            value, clipped, row = channel.sample(
                event, (ideal,), (bias,), indoor, zones, available, nlos
            )
            rows.append(row)
            if value is not None:
                observations.append(
                    ScalarObservation(
                        sensor=cast(Literal["barometer", "uwb", "context"], event.sensor_id),
                        channel_id=name,
                        index=event.index,
                        timestamp_s=event.timestamp_s,
                        report_time_s=event.report_time_s,
                        value=(value[0],),
                        unit=channel.config.sigma.unit,
                        clipped=(clipped[0],),
                    )
                )
        self.last[event.sensor_id] = event
        return observations, rows

    def _vio(
        self,
        event: AcquisitionAttempt,
        previous: AcquisitionAttempt | None,
        position: tuple[float, float, float],
        yaw: float,
        indoor: bool,
        zones: frozenset[str],
    ) -> tuple[list[ScalarObservation | VioObservation], list[dict[str, Any]]]:
        c = self.config.vio
        pose = position[0], position[1], yaw
        before = self.previous_pose or pose
        dx, dy = pose[0] - before[0], pose[1] - before[1]
        dyaw = math.remainder(yaw - before[2], 2 * math.pi)
        distance = math.hypot(dx, dy)
        self.distance += distance
        log_scale = math.log(c.initial_scale.value) + c.log_scale_drift.value * self.distance
        error = c.initial_heading_error.value + c.heading_drift.value * self.distance
        if not math.isfinite(error) or not math.isfinite(log_scale) or abs(log_scale) > 700:
            raise ConfigError("VIO accumulated drift is not representable")
        scale, angle = math.exp(log_scale), math.remainder(error, 2 * math.pi)
        nominal = (
            scale * (math.cos(angle) * dx - math.sin(angle) * dy),
            scale * (math.sin(angle) * dx + math.cos(angle) * dy),
        )
        tracking = not bool(zones & self.low_texture)
        available = previous is not None and tracking and self.previous_tracking
        translation, tc, tr = self.channels["vio", "translation"].sample(
            event, (dx, dy), (nominal[0] - dx, nominal[1] - dy), indoor, zones, available
        )
        heading, hc, hr = self.channels["vio", "heading"].sample(
            event, (dyaw,), (error - self.heading_error,), indoor, zones, available
        )
        self.previous_pose, self.previous_tracking, self.heading_error = pose, tracking, error
        reported = translation is not None and heading is not None
        tr["reported"] = hr["reported"] = reported
        if not reported:
            return [], [tr, hr]
        assert translation is not None and heading is not None and previous is not None
        return [
            VioObservation(
                index=event.index,
                timestamp_s=event.timestamp_s,
                report_time_s=event.report_time_s,
                value=(translation[0], translation[1], heading[0]),
                clipped=(tc[0], tc[1], hc[0]),
                relative_pose=RelativePoseInterval(
                    start_timestamp_s=previous.timestamp_s, start_index=previous.index
                ),
            )
        ], [tr, hr]
