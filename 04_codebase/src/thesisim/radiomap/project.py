"""Explicit S2 static radio-map collection settings, separate from S1 RF design."""

from pathlib import Path
from typing import Self

from pydantic import Field, model_validator

from thesisim.core.config import ConfigModel, load_config
from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter
from thesisim.gnss.receiver import GnssConfig
from thesisim.magnetic.field import MagneticConfig, default_magnetic
from thesisim.pedestrian.device import DeviceConfig, default_device
from thesisim.pedestrian.motion import MotionConfig, default_motion
from thesisim.pedestrian.route import RouteConfig
from thesisim.pedestrian.smoothing import SmoothingConfig, default_smoothing
from thesisim.radiomap.design import SplitConfig, SurveyDesign
from thesisim.radiomap.variants import FurnitureChange, RadioReplacement
from thesisim.rf.config import Transmitter, signed_quantity
from thesisim.rf.project import RFProject, load_rf_project
from thesisim.rf.stochastic import ReceiverProfile
from thesisim.truth.device import CarryingMode
from thesisim.world.geometry import Identifier
from thesisim.world.materials import quantity


class SurveyDevice(ConfigModel):
    """Declared receiver response; no claim of matching a measured phone model."""

    id: Identifier
    receiver: ReceiverProfile


class SurveySession(ConfigModel):
    """Independent baseline variant with explicit RF ageing and furniture geometry."""

    id: Identifier
    start_time: PhysicalParameter
    power_offsets: dict[str, PhysicalParameter] = Field(default_factory=dict)
    failed_transmitters: tuple[Identifier, ...] = ()
    power_drift_rates: dict[str, PhysicalParameter] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    replacements: tuple[RadioReplacement, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    furniture_changes: tuple[FurnitureChange, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def validate_parameters(self) -> Self:
        """Time is synthetic elapsed seconds, offsets are signed dB."""
        quantity(self.start_time, "s")
        for value in self.power_offsets.values():
            signed_quantity(value, "dB")
        for value in self.power_drift_rates.values():
            signed_quantity(value, "dB/s")
        if len(set(self.failed_transmitters)) != len(self.failed_transmitters):
            raise ValueError("Duplicate failed-transmitter ID")
        return self


class CollectionConfig(ConfigModel):
    """Repeated stationary captures; time resets per point/device/mode/heading burst."""

    samples_per_point: int = Field(default=30, ge=1, le=10000)
    interval: PhysicalParameter
    headings: tuple[PhysicalParameter, ...] = Field(min_length=1, max_length=360)
    carrying_modes: tuple[CarryingMode, ...] = ("handheld_texting",)
    devices: tuple[SurveyDevice, ...] = Field(min_length=1, max_length=100)
    sessions: tuple[SurveySession, ...] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def validate_parameters(self) -> Self:
        """Validate distinct axes and explicit physical units before expansion."""
        quantity(self.interval, "s", positive=True)
        for angle in self.headings:
            signed_quantity(angle, "rad")
            if not 0 <= angle.value < 6.283185307179586:
                raise ValueError("Heading must be in [0, 2*pi) radians")
        if len({a.value for a in self.headings}) != len(self.headings):
            raise ValueError("Duplicate headings")
        if not self.carrying_modes or len(set(self.carrying_modes)) != len(self.carrying_modes):
            raise ValueError("Carrying modes must be nonempty and unique")
        for axis in (self.devices, self.sessions):
            if len({entry.id for entry in axis}) != len(axis):
                raise ValueError("Device/session IDs must be unique")
        return self


class WalkConfig(ConfigModel):
    """Bounded centerline walk; explicit route or seeded random waypoint planning."""

    route: RouteConfig | None = None
    waypoint_count: int = Field(default=4, ge=2, le=30)
    max_attempts: int = Field(default=8, ge=1, le=30)
    motion: MotionConfig
    smoothing: SmoothingConfig


class RadioMapProject(RFProject):
    """S2 config containing the S1 snapshot and its independent survey seed.

    Two optional fields are omitted from the saved YAML and the computation hash while they
    hold their defaults, so every default survey, bundle and hash is unchanged (M12):

    * ``gnss_quality``: when set, ``write_radiomap`` adds deterministic GNSS
      availability/quality proxy columns (REQ-RMP-019) evaluated with
      ``GnssReceiver.environment`` at every capture position; ``None`` (default) adds none.
    * ``disabled_transmitters``: radios switched off in the Radio Map Studio's transmitter
      editor (REQ-RMP-004). They are kept in the survey document so that enabling them
      again restores them unchanged; they are never placed, sampled or exported.
    """

    magnetic: MagneticConfig
    device_attitudes: DeviceConfig
    survey: SurveyDesign
    collection: CollectionConfig
    split: SplitConfig
    walking: WalkConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    gnss_quality: GnssConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    disabled_transmitters: tuple[Transmitter, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def validate_disabled(self) -> Self:
        """Disabled radios keep unique IDs, so that enabling one cannot alias another."""
        ids = [tx.id for tx in self.disabled_transmitters]
        if len(set(ids)) != len(ids):
            raise ValueError("Disabled transmitter IDs must be unique")
        return self

    @model_validator(mode="after")
    def validate_walking(self) -> Self:
        """Walking uses trajectory headings/time, never stationary repetition axes."""
        if (self.survey.method == "walk_survey") != (self.walking is not None):
            raise ValueError("Provide walking settings if and only if method is walk_survey")
        if self.walking is not None:
            if (
                self.collection.samples_per_point != 1
                or len(self.collection.headings) != 1
                or self.collection.headings[0].value != 0
            ):
                raise ValueError("Walking requires samples_per_point=1 and one zero heading offset")
            if self.split.method == "reference_point":
                raise ValueError(
                    "Walking requires spatial-block, device or session splits; repeated locations cannot use per-tick holdout"
                )
        return self


def as_walk_project(project: RadioMapProject) -> RadioMapProject:
    """Explicitly select default walking, removing the static repetition/heading axes."""
    if project.walking is not None:
        return project
    if project.split.method == "reference_point":
        raise ConfigError(
            "Select spatial_block, device or session splitting before enabling a walk"
        )
    zero = PhysicalParameter(**(project.collection.headings[0].model_dump() | {"value": 0.0}))
    return RadioMapProject(
        **(
            project.model_dump()
            | {
                "survey": SurveyDesign(
                    **(project.survey.model_dump() | {"method": "walk_survey", "custom": ()})
                ),
                "walking": WalkConfig(motion=default_motion(), smoothing=default_smoothing()),
                "collection": CollectionConfig(
                    **(
                        project.collection.model_dump()
                        | {"samples_per_point": 1, "headings": (zero,)}
                    )
                ),
            }
        )
    )


def load_radiomap_project(path: Path | None = None) -> RadioMapProject:
    """Load a complete YAML or combine shipped, provenance-bearing E0 defaults."""
    if path is not None:
        return load_config(path, RadioMapProject)
    import json
    from importlib.resources import files

    import yaml

    raw = yaml.safe_load(files("thesisim.presets").joinpath("survey.yaml").read_text("utf-8"))
    rf = load_rf_project()
    raw["collection"]["devices"] = [
        {"id": "declared_phone", "receiver": rf.receiver.model_dump(mode="json")}
    ]
    return RadioMapProject.model_validate_json(
        json.dumps(
            {
                **rf.model_dump(mode="json"),
                **raw,
                "magnetic": default_magnetic().model_dump(mode="json"),
                "device_attitudes": default_device().model_dump(mode="json"),
            }
        )
    )
