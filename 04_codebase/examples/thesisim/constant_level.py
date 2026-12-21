"""Runnable E0 sensor-plugin example; no measured instrument or scientific claim.

Run from the repository root with its virtual environment. Generated bundles
remain under ignored data/thesisim/plugin_example and never overwrite a run.
"""

from pathlib import Path
from typing import Self

from pydantic import model_validator

from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.registry import Registry
from thesisim.sensors.clock import AcquisitionAttempt, SensorClock
from thesisim.sensors.generate import write_inertial
from thesisim.sensors.optional_config import ChannelConfig
from thesisim.sensors.plugin_config import PluginChannelConfig, PluginSelection, PluginSensorConfig
from thesisim.sensors.plugins import ClockedSensorPlugin, SensorPlugin, sensor_registry
from thesisim.sensors.project import InertialProject, load_inertial_project
from thesisim.truth.trajectory import TrajectorySample


class LevelConfig(PluginSensorConfig):
    """Constant declared level; units and output dimensions checked explicitly."""

    level: PhysicalParameter

    @model_validator(mode="after")
    def valid_level(self) -> Self:
        """One meter channel; do not silently interpret an incompatible quantity."""
        if self.level.unit != "m" or len(self.channels) != 1:
            raise ValueError("Example requires a level in meters and one channel")
        c = self.channels[0]
        if c.id != "level" or c.dimension != 1 or c.instrument.sigma.unit != "m":
            raise ValueError("Example requires one scalar level channel in meters")
        return self


class LevelSensor(ClockedSensorPlugin):
    """Only ideal synthesis is custom; the base supplies noise, faults and ADC."""

    def ideal(
        self, event: AcquisitionAttempt, state: TrajectorySample
    ) -> dict[str, tuple[float, ...]]:
        """Return a declared constant, ignoring truth for this deliberately simple example."""
        assert isinstance(self.config, LevelConfig)
        return {"level": (self.config.level.value,)}


def registry() -> Registry[SensorPlugin]:
    """Create an isolated catalog and register the custom class through its decorator."""
    result = sensor_registry()
    result.register(
        "constant_level",
        config_model=LevelConfig,
        inputs=("synthesis_state",),
        outputs=("level",),
        documentation="reference/sensor_plugins.md",
    )(LevelSensor)
    return result


def quantity(value: float, unit: str) -> PhysicalParameter:
    """Every numerical physical example default is a declared assumption."""
    return PhysicalParameter(
        value=value,
        unit=unit,
        provenance=Provenance(
            kind="declared_assumption",
            note="Uncalibrated constant-level plugin tutorial fixture",
        ),
    )


def selection() -> PluginSelection:
    """One 1-Hz noisy level channel, with all timing and ADC settings explicit."""
    config = LevelConfig(
        level=quantity(2.0, "m"),
        clock=SensorClock(
            id="tutorial_level",
            rate=quantity(1.0, "Hz"),
            offset=quantity(0.0, "s"),
            latency=quantity(0.02, "s"),
            timestamp_jitter=quantity(0.001, "s"),
            dropout_probability=quantity(0.0, "1"),
        ),
        channels=(
            PluginChannelConfig(
                id="level",
                dimension=1,
                instrument=ChannelConfig(
                    sigma=quantity(0.05, "m"),
                    quantum=quantity(0.001, "m"),
                    minimum=quantity(-10.0, "m"),
                    maximum=quantity(10.0, "m"),
                ),
            ),
        ),
    )
    return PluginSelection(
        plugin="constant_level", sensor_id=config.clock.id, config=config.model_dump(mode="json")
    )


if __name__ == "__main__":
    project = load_inertial_project()
    project = InertialProject(**(project.model_dump() | {"plugin_sensors": (selection(),)}))
    print(
        write_inertial(
            project, registry=registry(), output_root=Path("data/thesisim/plugin_example")
        )
    )
