"""Inference-safe vector observations: no truth coordinates or arbitrary metadata."""

from typing import Literal, Self

from pydantic import Field, model_validator

from thesisim.core.config import ConfigModel

SensorKind = Literal["accelerometer", "gyroscope", "magnetometer"]
SENSOR_UNITS: dict[str, str] = {"accelerometer": "m/s2", "gyroscope": "rad/s", "magnetometer": "uT"}


class VectorObservation(ConfigModel):
    """Device axes; observed clock seconds and application receipt seconds.

    A missing acquisition has no observation. Index gaps are allowed. Timestamp
    may be negative/nonmonotone; report_time is causal. Clipped flags describe
    instrument saturation, never injected faults or hidden uncertainty.
    """

    sensor: SensorKind
    index: int = Field(ge=0)
    timestamp_s: float
    report_time_s: float = Field(ge=0)
    value: tuple[float, float, float]
    unit: str
    clipped: tuple[bool, bool, bool]

    @model_validator(mode="after")
    def valid_unit(self) -> Self:
        """Require an exact physical-unit contract for each sensor kind."""
        if self.unit != SENSOR_UNITS[self.sensor]:
            raise ValueError("Observation unit does not match sensor")
        return self


class GnssQuality(ConfigModel):
    """Receiver-reported quality, not hidden position error or environmental truth."""

    valid: bool
    fix_type: Literal["none", "3d"]
    latitude_deg: float | None = Field(default=None, ge=-90, le=90)
    longitude_deg: float | None = Field(default=None, ge=-180, le=180)
    altitude_m: float | None = None
    horizontal_sigma_m: float | None = Field(default=None, gt=0)
    satellites_in_view: int = Field(ge=0)
    satellites_in_use: int = Field(ge=0)
    mean_cn0_dbhz: float | None = None

    @model_validator(mode="after")
    def consistent_fix(self) -> Self:
        """No-fix reports cannot expose stale coordinates or pretend to use satellites."""
        fields = (self.latitude_deg, self.longitude_deg, self.altitude_m, self.horizontal_sigma_m)
        if self.satellites_in_use > self.satellites_in_view:
            raise ValueError("Satellites in use cannot exceed satellites in view")
        if self.valid:
            if (
                self.fix_type != "3d"
                or any(v is None for v in fields)
                or self.satellites_in_use < 4
                or self.mean_cn0_dbhz is None
            ):
                raise ValueError("Valid GNSS fix needs coordinates, accuracy and >=4 satellites")
        elif (
            self.fix_type != "none" or any(v is not None for v in fields) or self.satellites_in_use
        ):
            raise ValueError("Invalid GNSS fix must omit position/accuracy and use zero satellites")
        return self


class GnssObservation(ConfigModel):
    """Estimated ENU coordinates and reported quality; no hidden regime or lock state."""

    sensor: Literal["gnss"] = "gnss"
    index: int = Field(ge=0)
    timestamp_s: float
    report_time_s: float = Field(ge=0)
    value: tuple[float, float, float] | None
    unit: Literal["m"] = "m"
    gnss: GnssQuality

    @model_validator(mode="after")
    def consistent_position(self) -> Self:
        """Position presence and reported validity must agree."""
        if (self.value is not None) != self.gnss.valid:
            raise ValueError("GNSS position presence must match validity")
        return self


class RadioIdentity(ConfigModel):
    """Over-the-air identity a phone can observe; never transmitter position or range.

    Wi-Fi carries SSID/BSSID; BLE carries UUID/major/minor and advertised power.
    Frequency is the centre frequency of the received channel in MHz.
    """

    technology: Literal["wifi", "ble"]
    transmitter_id: str = Field(min_length=1)
    channel: int = Field(ge=1)
    frequency_mhz: float = Field(gt=0)
    bssid: str | None = None
    ssid: str | None = None
    uuid: str | None = None
    major: int | None = Field(default=None, ge=0, le=65535)
    minor: int | None = Field(default=None, ge=0, le=65535)
    tx_power_dbm: float | None = None

    @model_validator(mode="after")
    def consistent_identity(self) -> Self:
        """Wi-Fi and BLE identity fields are mutually exclusive."""
        wifi = (self.bssid, self.ssid)
        ble = (self.uuid, self.major, self.minor, self.tx_power_dbm)
        if self.technology == "wifi":
            if None in wifi or any(v is not None for v in ble):
                raise ValueError("Wi-Fi identity needs BSSID/SSID and no BLE fields")
        elif None in ble or any(v is not None for v in wifi):
            raise ValueError("BLE identity needs UUID/major/minor/power and no Wi-Fi fields")
        return self


class RadioObservation(ConfigModel):
    """One received Wi-Fi scan result or BLE advertisement report, RSSI in dBm.

    Wi-Fi rows of one scan share the scan index and report time; timestamp is the
    observed time the access point was last heard. BLE index counts reports.
    Undetected transmitters produce no row; RSSI is never a sentinel.
    """

    sensor: Literal["wifi", "ble"]
    index: int = Field(ge=0)
    timestamp_s: float
    report_time_s: float = Field(ge=0)
    value: tuple[float]
    unit: Literal["dBm"] = "dBm"
    radio: RadioIdentity

    @model_validator(mode="after")
    def consistent_technology(self) -> Self:
        """The reporting scanner must match the identity's technology."""
        if self.sensor != self.radio.technology:
            raise ValueError("Radio observation sensor must match identity technology")
        return self


class StepQuality(ConfigModel):
    """Measured peak prominence in m/s² and cumulative detected event count."""

    count: int = Field(ge=1)
    prominence_mps2: float = Field(gt=0)


class StepObservation(ConfigModel):
    """Detected step, never an ideal foot strike; value is one count increment.

    timestamp_s is the accelerometer peak's observed timestamp. report_time_s
    includes the following sample needed to confirm that peak and output latency.
    """

    sensor: Literal["step_detector"] = "step_detector"
    index: int = Field(ge=0)
    timestamp_s: float
    report_time_s: float = Field(ge=0)
    value: tuple[float] = (1.0,)
    unit: Literal["count"] = "count"
    step: StepQuality

    @model_validator(mode="after")
    def consistent_count(self) -> Self:
        """Each event increments once; index and cumulative counter agree."""
        if self.value != (1.0,) or self.step.count != self.index + 1:
            raise ValueError("Step increment must be one and count must equal index + 1")
        return self


class OdometryQuality(ConfigModel):
    """Estimated walking heading (ENU radians), length (m) and source count."""

    heading_rad: float
    step_length_m: float = Field(gt=0)
    step_count: int = Field(ge=1)


class PdrObservation(ConfigModel):
    """One estimated horizontal displacement in ENU meters; no absolute position."""

    sensor: Literal["pdr"] = "pdr"
    index: int = Field(ge=0)
    timestamp_s: float
    report_time_s: float = Field(ge=0)
    value: tuple[float, float]
    unit: Literal["m"] = "m"
    odometry: OdometryQuality


class ScalarObservation(ConfigModel):
    """Pressure, range or context report; channel identity carries no hidden state."""

    sensor: Literal["barometer", "uwb", "context"]
    channel_id: str = Field(min_length=1)
    index: int = Field(ge=0)
    timestamp_s: float
    report_time_s: float = Field(ge=0)
    value: tuple[float]
    unit: str
    clipped: tuple[bool]

    @model_validator(mode="after")
    def valid_channel(self) -> Self:
        """Only defined channels/units; ranges/counts cannot be negative."""
        contexts = {
            "ambient_light": "lux",
            "satellites_visible": "count",
            "mean_cn0": "dB-Hz",
            "cellular_rsrp": "dBm",
        }
        expected = (
            "m"
            if self.sensor == "uwb"
            else "Pa"
            if self.sensor == "barometer" and self.channel_id == "pressure"
            else contexts.get(self.channel_id)
            if self.sensor == "context"
            else None
        )
        if expected is None or self.unit != expected:
            raise ValueError("Scalar observation channel/unit mismatch")
        if self.unit != "dBm" and self.value[0] < 0:
            raise ValueError("Scalar magnitude must be nonnegative")
        if self.unit == "count" and not self.value[0].is_integer():
            raise ValueError("Satellite count must be integer")
        return self


class RelativePoseInterval(ConfigModel):
    """Previous capture's observed clock/index, without exact physical acquisition time."""

    start_timestamp_s: float
    start_index: int = Field(ge=0)


class VioObservation(ConfigModel):
    """Noisy relative ENU displacement and yaw; never an absolute true pose."""

    sensor: Literal["vio"] = "vio"
    index: int = Field(ge=1)
    timestamp_s: float
    report_time_s: float = Field(ge=0)
    value: tuple[float, float, float]
    unit: Literal["m,m,rad"] = "m,m,rad"
    clipped: tuple[bool, bool, bool]
    relative_pose: RelativePoseInterval

    @model_validator(mode="after")
    def valid_interval(self) -> Self:
        """Every increment covers exactly one capture interval, including lost reports."""
        if self.relative_pose.start_index != self.index - 1:
            raise ValueError("VIO requires consecutive capture indices")
        return self


class PluginObservation(ConfigModel):
    """Generic physical sensor report with fixed fields; no arbitrary truth metadata.

    Runtime additionally checks identity, dimension and units against the selected
    plugin's declared channel config. Such a structural contract cannot certify
    the scientific meaning of arbitrary third-party Python implementations.
    """

    sensor: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    channel_id: str = Field(min_length=1)
    index: int = Field(ge=0)
    timestamp_s: float
    report_time_s: float = Field(ge=0)
    value: tuple[float, ...] = Field(min_length=1, max_length=3)
    unit: str = Field(min_length=1)
    clipped: tuple[bool, ...] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def valid_dimension(self) -> Self:
        """One clipping flag per observed component."""
        if len(self.value) != len(self.clipped):
            raise ValueError("Plugin observation clipping dimension must match values")
        return self
