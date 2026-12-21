"""Instance-owned sensor adapters and a common, explicit S3 plugin runtime contract."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import inspect
import json
import math
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError, PluginError
from thesisim.core.measurements import (
    SENSOR_UNITS,
    GnssObservation,
    PdrObservation,
    PluginObservation,
    RadioObservation,
    ScalarObservation,
    StepObservation,
    VectorObservation,
    VioObservation,
)
from thesisim.core.provenance import PhysicalParameter
from thesisim.core.registry import Registry
from thesisim.core.rng import RandomStreams
from thesisim.gnss.receiver import GnssConfig, GnssReceiver
from thesisim.magnetic.field import MagneticField
from thesisim.sensors.clock import AcquisitionAttempt, SensorClock, _count
from thesisim.sensors.faults import FaultRule
from thesisim.sensors.optional import OptionalSensors, _Channel
from thesisim.sensors.optional_config import OptionalSensorsConfig
from thesisim.sensors.pdr import PdrConfig, PdrOdometry
from thesisim.sensors.plugin_config import PluginSelection, PluginSensorConfig
from thesisim.sensors.radio import RadioScanners, RadioSensorConfig
from thesisim.sensors.steps import StepDetector, StepDetectorConfig
from thesisim.sensors.vector import (
    VectorInstrument,
    VectorInstrumentConfig,
    rotate_to_device,
    specific_force,
)
from thesisim.truth.trajectory import TrajectorySample
from thesisim.world.composition import World

Observation: TypeAlias = (
    VectorObservation
    | GnssObservation
    | RadioObservation
    | StepObservation
    | PdrObservation
    | ScalarObservation
    | VioObservation
    | PluginObservation
)


@dataclass(frozen=True)
class SensorEmission:
    """Typed safe records plus separately routed synthesis-only audit rows."""

    observations: tuple[Observation, ...] = ()
    audit: tuple[dict[str, Any], ...] = ()
    archive: Literal["synthesis", "radio", "optional", "plugin"] = "synthesis"


@dataclass
class SensorContext:
    """Run-local synthesis resources; never an input to observation-driven updates."""

    world: World
    rules: tuple[FaultRule, ...]
    streams: RandomStreams
    magnetic: MagneticField
    gravity: PhysicalParameter
    radio_config: RadioSensorConfig | None = None
    optional_config: OptionalSensorsConfig | None = None
    _radio: RadioScanners | None = field(default=None, init=False)
    _optional: OptionalSensors | None = field(default=None, init=False)

    def radio(self) -> RadioScanners:
        """Reuse native links across the Wi-Fi/BLE adapters in this run only."""
        if self.radio_config is None:
            raise PluginError("Radio adapter requires the saved radio config")
        if self._radio is None:
            self._radio = RadioScanners(self.world, self.radio_config, self.rules, self.streams)
        return self._radio

    def optional(self) -> OptionalSensors:
        """Reuse independent optional engines without changing their historical streams."""
        if self.optional_config is None:
            raise PluginError("Optional adapter requires the saved optional config")
        if self._optional is None:
            self._optional = OptionalSensors(
                self.world, self.optional_config, self.rules, self.streams
            )
        return self._optional


class SensorPlugin:
    """One runtime contract with acquisition, packet and delivered-observation entrypoints.

    Configs define physical clocks/noise and named fault channels. Adapters preserve
    their native scheduling semantics: packet scanners prepare a bounded sequence,
    clocked instruments capture each attempt, derived instruments observe safe
    delivered records. Unsupported capture fails; unused entrypoints return empty.
    """

    def __init__(self, config: ConfigModel, context: SensorContext) -> None:
        self.config = config

    @property
    def clocks(self) -> tuple[SensorClock, ...]:
        """Fixed acquisition clocks; packet/derived instruments have no periodic captures."""
        return ()

    def capture(self, event: AcquisitionAttempt, state: TrajectorySample) -> SensorEmission:
        """Synthesize one physical attempt; unavailable output is an empty tuple."""
        raise PluginError("This sensor plugin has no clocked capture entrypoint")

    def observe(self, observation: Observation) -> SensorEmission:
        """Consume an inference-safe delivered record, never a trajectory state."""
        return SensorEmission()

    def prepare(
        self,
        duration_s: float,
        state: Callable[[float], TrajectorySample],
        max_attempts: int,
    ) -> SensorEmission:
        """Prepare bounded native packet streams without changing their clocks/draws."""
        return SensorEmission()


class VectorPlugin(SensorPlugin):
    """Native three-axis instrument adapter; physical equations and draws are unchanged."""

    def __init__(self, config: ConfigModel, context: SensorContext) -> None:
        super().__init__(config, context)
        if not isinstance(config, VectorInstrumentConfig):
            raise PluginError("Vector plugin requires VectorInstrumentConfig")
        self.runtime = VectorInstrument(config, context.rules, context.streams)
        self.context = context

    @property
    def clocks(self) -> tuple[SensorClock, ...]:
        """The saved native vector clock, including disabled-clock validation."""
        return (self.runtime.config.clock,)

    def capture(self, event: AcquisitionAttempt, state: TrajectorySample) -> SensorEmission:
        """Return native vector and exactly the historical synthesis-audit fields."""
        device = state.device
        force: tuple[float, float, float] | None = None
        if event.sensor_id == "accelerometer":
            ideal = specific_force(
                device.rotation_device_to_enu,
                device.body.acceleration_enu_mps2,
                self.context.gravity.value,
            )
        elif event.sensor_id == "gyroscope":
            ideal = device.angular_velocity_device_radps
            if self.runtime.g_matrix is not None:
                force = specific_force(
                    device.rotation_device_to_enu,
                    device.body.acceleration_enu_mps2,
                    self.context.gravity.value,
                )
        else:
            field = self.context.magnetic.at(
                np.array([device.body.position_enu_m]),
                event.acquisition_time_s,
                np.array([float(state.building_id is not None)]),
            )[0]
            ideal = rotate_to_device(
                device.rotation_device_to_enu, (float(field[0]), float(field[1]), float(field[2]))
            )
        observation, audit = self.runtime.sample(event, ideal, frozenset(state.zone_ids), force)
        return SensorEmission(
            (observation,) if observation is not None else (),
            (
                dict(
                    sensor=event.sensor_id,
                    index=event.index,
                    acquisition_time_s=event.acquisition_time_s,
                    ideal_device_value=ideal,
                    instrument_bias=self.runtime.total_bias.tolist(),
                    unit=SENSOR_UNITS[event.sensor_id],
                    active_fault_ids=audit.active_rule_ids,
                    noise_sigma_scale=audit.sigma_scale,
                    dropped=observation is None,
                ),
            ),
        )


class GnssPlugin(SensorPlugin):
    """Declared native receiver adapter, including no-fix reports and private lock audit."""

    def __init__(self, config: ConfigModel, context: SensorContext) -> None:
        super().__init__(config, context)
        if not isinstance(config, GnssConfig):
            raise PluginError("GNSS plugin requires GnssConfig")
        self.runtime = GnssReceiver(context.world, config, context.rules, context.streams)
        self.clock = config.clock

    @property
    def clocks(self) -> tuple[SensorClock, ...]:
        """Saved receiver acquisition clock."""
        return (self.clock,)

    def capture(self, event: AcquisitionAttempt, state: TrajectorySample) -> SensorEmission:
        """Keep estimated fixes separate from true position, bias, regime and lock."""
        position = state.device.body.position_enu_m
        fix, audit, environment = self.runtime.sample(event, position, frozenset(state.zone_ids))
        return SensorEmission(
            (fix,) if fix is not None else (),
            (
                dict(
                    sensor="gnss",
                    index=event.index,
                    acquisition_time_s=event.acquisition_time_s,
                    ideal_device_value=position,
                    instrument_bias=self.runtime.bias.tolist(),
                    unit="m",
                    active_fault_ids=audit.active_rule_ids,
                    noise_sigma_scale=audit.sigma_scale,
                    dropped=fix is None,
                    gnss_regime=environment.regime,
                    gnss_locked=self.runtime.locked,
                    gnss_quality_zone_ids=environment.zone_ids,
                ),
            ),
        )


class WifiPlugin(SensorPlugin):
    """Packet preparation using the existing passive Wi-Fi dwell scanner."""

    def __init__(self, config: ConfigModel, context: SensorContext) -> None:
        super().__init__(config, context)
        if not isinstance(config, RadioSensorConfig) or config != context.radio_config:
            raise PluginError("Radio adapter config must match the run's shared radio config")
        self.runtime = context.radio()

    def prepare(
        self, duration_s: float, state: Callable[[float], TrajectorySample], max_attempts: int
    ) -> SensorEmission:
        """Preserve scan receipt grouping and packet-audit ordering."""
        observations, rows = self.runtime.wifi(duration_s, state, max_attempts)
        return SensorEmission(tuple(observations), tuple(rows), "radio")


class BlePlugin(WifiPlugin):
    """Native advertisement-driven BLE scanner with per-link report-rate cap."""

    def prepare(
        self, duration_s: float, state: Callable[[float], TrajectorySample], max_attempts: int
    ) -> SensorEmission:
        """Preserve advertising, scanner duty cycle and packet-loss stream semantics."""
        observations, rows = self.runtime.ble(duration_s, state, max_attempts)
        return SensorEmission(tuple(observations), tuple(rows), "radio")


class StepPlugin(SensorPlugin):
    """Causal detector adapter; its update receives only measured acceleration."""

    def __init__(self, config: ConfigModel, context: SensorContext) -> None:
        super().__init__(config, context)
        if not isinstance(config, StepDetectorConfig):
            raise PluginError("Step plugin requires StepDetectorConfig")
        self.runtime = StepDetector(config)

    def observe(self, observation: Observation) -> SensorEmission:
        """Ignore unrelated channels without touching detector state."""
        step = (
            self.runtime.sample(observation)
            if isinstance(observation, VectorObservation) and observation.sensor == "accelerometer"
            else None
        )
        return SensorEmission((step,) if step is not None else ())


class PdrPlugin(SensorPlugin):
    """Measured-vector/step-only adapter; no truth state reaches the native odometer."""

    def __init__(self, config: ConfigModel, context: SensorContext) -> None:
        super().__init__(config, context)
        if not isinstance(config, PdrConfig):
            raise PluginError("PDR plugin requires PdrConfig")
        self.runtime = PdrOdometry(config)

    def observe(self, observation: Observation) -> SensorEmission:
        """Forward only ordered acceleration, gyro and detected-step records."""
        output = None
        if isinstance(observation, StepObservation) or (
            isinstance(observation, VectorObservation)
            and observation.sensor in ("accelerometer", "gyroscope")
        ):
            output = self.runtime.sample(observation)
        return SensorEmission((output,) if output is not None else ())


class OptionalPlugin(SensorPlugin):
    """Shared native optional engine; subclasses select one independent clock."""

    kind = "barometer"

    def __init__(self, config: ConfigModel, context: SensorContext) -> None:
        super().__init__(config, context)
        if not isinstance(config, OptionalSensorsConfig) or config != context.optional_config:
            raise PluginError("Optional adapter config must match the run's shared optional config")
        self.runtime = context.optional()

    @property
    def clocks(self) -> tuple[SensorClock, ...]:
        """Only this adapter's enabled native clock."""
        return tuple(c for c in self.runtime.clocks if c.id == self.kind)

    def capture(self, event: AcquisitionAttempt, state: TrajectorySample) -> SensorEmission:
        """Separate scalar/relative-pose observations from their hidden audit."""
        if event.sensor_id != self.kind:
            raise PluginError("Optional plugin capture ID mismatch")
        observations, rows = self.runtime.sample(
            event,
            state.device.body.position_enu_m,
            state.device.attitude_enu_rpy_rad[2],
            state.building_id is not None,
            frozenset(state.zone_ids),
        )
        return SensorEmission(tuple(observations), tuple(rows), "optional")


class VioPlugin(OptionalPlugin):
    """Relative-pose optional adapter."""

    kind = "vio"


class UwbPlugin(OptionalPlugin):
    """Anchor-ranging optional adapter."""

    kind = "uwb"


class ContextPlugin(OptionalPlugin):
    """Exposure-proxy optional adapter."""

    kind = "context"


class ClockedSensorPlugin(SensorPlugin):
    """Extension base: implement ideal(); shared code owns clocks, noise, faults and ADC.

    An omitted ideal channel is unavailable, yet its noise and fault streams still
    advance. Every channel dimension/unit is declared before generation. Custom
    synthesis can use truth; emitted records expose only the fixed measurement
    contract. Third-party authors remain responsible for semantic correctness.
    """

    def __init__(self, config: ConfigModel, context: SensorContext) -> None:
        super().__init__(config, context)
        if not isinstance(config, PluginSensorConfig):
            raise PluginError("Clocked extension config must extend PluginSensorConfig")
        self.settings = config
        self.channels = {
            c.id: _Channel(
                config.clock.id, c.id, c.instrument, c.dimension, context.rules, context.streams
            )
            for c in sorted(config.channels, key=lambda c: c.id)
        }
        self.previous: AcquisitionAttempt | None = None

    @property
    def clocks(self) -> tuple[SensorClock, ...]:
        """The explicit saved extension clock, including rate/offset/latency/jitter/dropout."""
        return (self.settings.clock,)

    def ideal(
        self, event: AcquisitionAttempt, state: TrajectorySample
    ) -> dict[str, tuple[float, ...]]:
        """Implement nominal physical channel values; omit a channel when unavailable."""
        raise PluginError("Custom clocked sensor must implement ideal(event, state)")

    def validate_budget(self, duration_s: float, max_attempts: int) -> int:
        """Bound expanded channel attempts and return their count for combined checks."""
        count = _count(self.settings.clock, duration_s) * len(self.channels)
        if count > max_attempts:
            raise ConfigError("Plugin expanded channel attempts exceed max_attempts")
        return count

    def capture(self, event: AcquisitionAttempt, state: TrajectorySample) -> SensorEmission:
        """Advance all declared channels on every attempt and emit only strict safe values."""
        previous = self.previous
        if (
            event.sensor_id != self.settings.clock.id
            or not self.settings.clock.enabled
            or event.index != (previous.index + 1 if previous else 0)
            or not math.isfinite(event.acquisition_time_s)
            or event.acquisition_time_s < 0
            or (previous is not None and event.acquisition_time_s <= previous.acquisition_time_s)
        ):
            raise ConfigError("Plugin requires every consecutive enabled acquisition attempt")
        values = self.ideal(event, state)
        if not isinstance(values, dict) or set(values) - set(self.channels):
            raise PluginError("Plugin ideal output must map declared channel IDs to vectors")
        observations: list[Observation] = []
        rows = []
        for name, channel in self.channels.items():
            zeros = (0.0,) * channel.dimension
            ideal = values.get(name, zeros)
            if (
                not isinstance(ideal, tuple)
                or len(ideal) != channel.dimension
                or not all(type(v) in (int, float) and math.isfinite(v) for v in ideal)
            ):
                raise PluginError("Plugin ideal values must be finite tuples of declared dimension")
            value, clipped, row = channel.sample(
                event,
                ideal,
                zeros,
                state.building_id is not None,
                frozenset(state.zone_ids),
                name in values,
            )
            if name not in values:
                row["ideal"] = None
            rows.append(row)
            if value is not None:
                observations.append(
                    PluginObservation(
                        sensor=event.sensor_id,
                        channel_id=name,
                        index=event.index,
                        timestamp_s=event.timestamp_s,
                        report_time_s=event.report_time_s,
                        value=value,
                        unit=channel.config.sigma.unit,
                        clipped=clipped,
                    )
                )
        self.previous = event
        return SensorEmission(tuple(observations), tuple(rows), "plugin")


def sensor_registry() -> Registry[SensorPlugin]:
    """Build a fresh decorator-based catalog containing every native sensor adapter."""
    registry: Registry[SensorPlugin] = Registry()
    for name in ("accelerometer", "gyroscope", "magnetometer"):
        registry.register(
            name,
            config_model=VectorInstrumentConfig,
            inputs=("synthesis_state",),
            outputs=(name,),
            documentation="reference/sensors.md",
        )(VectorPlugin)
    for name, model, implementation, inputs, page in (
        ("gnss", GnssConfig, GnssPlugin, ("synthesis_state",), "gnss"),
        ("wifi", RadioSensorConfig, WifiPlugin, ("synthesis_trajectory",), "scanners"),
        ("ble", RadioSensorConfig, BlePlugin, ("synthesis_trajectory",), "scanners"),
        ("step_detector", StepDetectorConfig, StepPlugin, ("accelerometer",), "steps"),
        ("pdr", PdrConfig, PdrPlugin, ("accelerometer", "gyroscope", "step_detector"), "pdr"),
        (
            "barometer",
            OptionalSensorsConfig,
            OptionalPlugin,
            ("synthesis_state",),
            "optional_sensors",
        ),
        ("vio", OptionalSensorsConfig, VioPlugin, ("synthesis_state",), "optional_sensors"),
        ("uwb", OptionalSensorsConfig, UwbPlugin, ("synthesis_state",), "optional_sensors"),
        ("context", OptionalSensorsConfig, ContextPlugin, ("synthesis_state",), "optional_sensors"),
    ):
        registry.register(
            name,
            config_model=model,
            inputs=inputs,
            outputs=(name,),
            documentation=f"reference/{page}.md",
        )(implementation)
    return registry


def build_sensor(
    registry: Registry[SensorPlugin],
    name: str,
    config: ConfigModel,
    context: SensorContext,
) -> SensorPlugin:
    """Validate the declared config/class contract before constructing one run-local adapter."""
    spec = registry.get(name)
    if not isinstance(config, spec.config_model) or not issubclass(
        spec.implementation, SensorPlugin
    ):
        raise PluginError("Sensor registration config or implementation does not match contract")
    if isinstance(config, VectorInstrumentConfig) and config.kind != name:
        raise PluginError("Vector registration name must match its configured kind")
    return spec.implementation(config, context)


def build_extension(
    registry: Registry[SensorPlugin],
    selection: PluginSelection,
    context: SensorContext,
) -> ClockedSensorPlugin:
    """Resolve explicitly supplied registrations; never import executable names from config."""
    spec = registry.get(selection.plugin)
    config = spec.config_model.model_validate_json(json.dumps(selection.config))
    if not isinstance(config, PluginSensorConfig) or config.clock.id != selection.sensor_id:
        raise PluginError("Extension config must declare the selected sensor clock ID")
    if not issubclass(spec.implementation, ClockedSensorPlugin):
        raise PluginError("Extension implementation must extend ClockedSensorPlugin")
    if spec.implementation.capture is not ClockedSensorPlugin.capture:
        raise PluginError("Clocked extensions implement ideal(), not the shared capture contract")
    return spec.implementation(config, context)


def extension_sources(plugin: ClockedSensorPlugin, repository: Path) -> tuple[Path, ...]:
    """Hash repository-local implementation/config classes, including local inherited code."""
    sources = set()
    for model in (type(plugin), type(plugin.settings)):
        for cls in model.__mro__:
            if cls in (object, ConfigModel) or cls.__module__.startswith("pydantic."):
                continue
            try:
                source = Path(inspect.getfile(cls)).resolve()
            except (TypeError, OSError) as exc:
                raise PluginError(
                    "Extension classes require readable local Python source files"
                ) from exc
            if (
                not source.is_file()
                or source.suffix != ".py"
                or not source.is_relative_to(repository.resolve())
            ):
                raise PluginError("Extension source must be a repository-local Python file")
            sources.add(source)
    return tuple(sorted(sources))
