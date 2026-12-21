"""Explicit partial S3 project for IMU and magnetic synthesis over saved pedestrian truth."""

import json
from importlib.resources import files
from pathlib import Path
from typing import Self

import yaml
from pydantic import Field, model_validator

from thesisim.core.config import load_config
from thesisim.core.provenance import PhysicalParameter
from thesisim.gnss.receiver import GnssConfig
from thesisim.magnetic.field import MagneticConfig, default_magnetic
from thesisim.pedestrian.project import PedestrianProject, load_pedestrian_project
from thesisim.sensors.faults import FaultRule
from thesisim.sensors.optional_config import OptionalSensorsConfig
from thesisim.sensors.plugin_config import PluginSelection
from thesisim.sensors.radio import RadioSensorConfig
from thesisim.sensors.pdr import PdrConfig
from thesisim.sensors.steps import StepDetectorConfig
from thesisim.sensors.vector import Parameter3, VectorInstrumentConfig
from thesisim.world.materials import quantity


class InertialProject(PedestrianProject):
    """Three default vector instruments; this is not the full M4 sensor suite."""

    instruments: tuple[VectorInstrumentConfig, ...] = Field(min_length=1)
    faults: tuple[FaultRule, ...] = ()
    magnetic: MagneticConfig
    gravity: PhysicalParameter
    device_lever_arm: Parameter3
    acquisition_duration: PhysicalParameter | None = None
    gnss: GnssConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    radio: RadioSensorConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    steps: StepDetectorConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    pdr: PdrConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    optional_sensors: OptionalSensorsConfig | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    plugin_sensors: tuple[PluginSelection, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None, max_length=32
    )

    @model_validator(mode="after")
    def valid_instruments(self) -> Self:
        """Reject unsupported geometry and mistyped fault targets rather than ignore them."""
        quantity(self.gravity, "m/s2", positive=True)
        if self.acquisition_duration is not None:
            quantity(self.acquisition_duration, "s", positive=True)
        if any(v.unit != "m" or v.value != 0 for v in self.device_lever_arm):
            raise ValueError("Only an explicit zero device lever arm is currently supported")
        kinds = {i.kind for i in self.instruments}
        if len(kinds) != len(self.instruments):
            raise ValueError("Instrument kinds must be unique")
        if (
            self.steps is not None
            and self.steps.enabled
            and not any(i.kind == "accelerometer" and i.clock.enabled for i in self.instruments)
        ):
            raise ValueError("Step detector requires an enabled accelerometer")
        if (
            self.pdr is not None
            and self.pdr.enabled
            and (
                self.steps is None
                or not self.steps.enabled
                or not any(i.kind == "gyroscope" and i.clock.enabled for i in self.instruments)
            )
        ):
            raise ValueError("PDR requires enabled step detector and gyroscope")
        if len({r.id for r in self.faults}) != len(self.faults):
            raise ValueError("Fault IDs must be unique")
        extension_ids = {p.sensor_id for p in self.plugin_sensors or ()}
        if len(extension_ids) != len(self.plugin_sensors or ()):
            raise ValueError("Extension sensor IDs must be unique")
        for rule in self.faults:
            if (
                rule.sensor_id == "step_detector"
                and self.steps is not None
                and self.steps.output is not None
                and rule.channel_id in (None, "prominence")
            ):
                continue
            if (
                rule.sensor_id == "pdr"
                and self.pdr is not None
                and self.pdr.output is not None
                and rule.channel_id in (None, "displacement")
            ):
                continue
            if rule.sensor_id in extension_ids:
                continue  # Channels/units resolve against the supplied registry before writing.
            if self.optional_sensors is not None:
                channels = self.optional_sensors.channels(rule.sensor_id)
                if channels and rule.channel_id in (None, *channels):
                    continue
            if (
                rule.sensor_id == "gnss"
                and self.gnss is not None
                and rule.channel_id in (None, "position")
            ):
                continue
            if rule.sensor_id in ("wifi", "ble") and self.radio is not None:
                # Transmitter IDs resolve with the world; RadioScanners checks channels.
                if rule.mode == "degrade" and (
                    self.radio.receiver_white_sigma is None
                    or self.radio.receiver_white_sigma.value == 0
                ):
                    raise ValueError(
                        "Radio degrade requires nonzero separable receiver readout noise"
                    )
                continue
            if rule.sensor_id not in kinds or rule.channel_id not in (None, "vector"):
                raise ValueError("Fault target is not a configured vector instrument/channel")
        return self


def load_inertial_project(path: Path | None = None) -> InertialProject:
    """Load saved config or compose provenance-bearing E0 presets; no training/calibration."""
    if path is not None:
        return load_config(path, InertialProject)
    raw = yaml.safe_load(files("thesisim.presets").joinpath("inertial.yaml").read_text("utf-8"))
    raw.update(load_pedestrian_project().model_dump(mode="json"))
    raw["magnetic"] = default_magnetic().model_dump(mode="json")
    return InertialProject.model_validate_json(json.dumps(raw))
