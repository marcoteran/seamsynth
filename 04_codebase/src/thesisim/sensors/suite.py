"""Explicit master-prompt section 7 default sensor suite over the saved inertial project."""

from thesisim.gnss.receiver import default_gnss
from thesisim.sensors.pdr import default_pdr
from thesisim.sensors.project import InertialProject, load_inertial_project
from thesisim.sensors.radio import default_radio_sensors
from thesisim.sensors.steps import default_steps

DEFAULT_SUITE_SENSORS: tuple[str, ...] = (
    "accelerometer",
    "gyroscope",
    "magnetometer",
    "step_detector",
    "pdr",
    "wifi",
    "ble",
    "gnss",
)
"""Enabled kinds of the section 7 default project; barometer/VIO/UWB/context stay off."""


def default_sensor_suite(base: InertialProject | None = None) -> InertialProject:
    """Add the declared GNSS, Wi-Fi/BLE, step and PDR presets that ``base`` lacks.

    ``load_inertial_project()`` keeps its historical three-instrument default, so
    its saved hash and schema-1 bytes are unchanged; this composition is opt-in.
    Optional sensors are not added, which leaves them disabled. Blocks already
    present in ``base`` are kept as saved. Every preset is an uncalibrated E0
    declared assumption.

    Args:
        base: Saved inertial project; the shipped preset when omitted.

    Returns:
        A validated project whose enabled sensors are ``DEFAULT_SUITE_SENSORS``
        when ``base`` holds the shipped instruments.
    """
    project = base or load_inertial_project()
    raw = project.model_dump()
    for name, preset in (
        ("gnss", default_gnss),
        ("radio", default_radio_sensors),
        ("steps", default_steps),
        ("pdr", default_pdr),
    ):
        if raw.get(name) is None:
            raw[name] = preset()
    return InertialProject(**raw)
