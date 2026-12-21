"""IGRF-14 reference plus explicitly synthetic magnetic sources in local ENU."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from importlib.metadata import version
from importlib.resources import as_file, files
from typing import Self

import numpy as np
import ppigrf  # type: ignore[import-untyped]
import yaml
from pydantic import Field, model_validator

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter, Provenance
from thesisim.core.rng import RandomStreams
from thesisim.rf.propagation import FloatArray, receiver_points
from thesisim.world.composition import World
from thesisim.world.geodesy import GeodeticPosition
from thesisim.world.geometry import Identifier
from thesisim.world.materials import quantity

Vector3 = tuple[float, float, float]


class ReferenceField(ConfigModel):
    """Earth main field in microtesla; inclination positive down, declination east."""

    enu_ut: Vector3
    ned_ut: Vector3
    declination_rad: float
    inclination_rad: float
    intensity_ut: float
    simulation_date: str
    coefficient_sha256: str
    package_version: str
    generation: str = "IGRF-14"


def reference_field(anchor: GeodeticPosition, simulation_date: str) -> ReferenceField:
    """Evaluate pinned IGRF-14 at a WGS84 ellipsoidal anchor, converting nT to uT.

    Dates must lie in the coefficient file's supported 1900-2030 interval.
    The adapter is tested software; the main-field model is not an indoor
    measurement and does not calibrate the generated building anomalies.
    """
    try:
        date = datetime.fromisoformat(simulation_date)
    except ValueError as exc:
        raise ConfigError("Magnetic simulation_date must be ISO 8601") from exc
    if date.tzinfo is not None or not datetime(1900, 1, 1) <= date <= datetime(2030, 1, 1):
        raise ConfigError("IGRF-14 date must be timezone-free within 1900-01-01 to 2030-01-01")
    coefficients = files("ppigrf").joinpath("IGRF14.shc")
    with as_file(coefficients) as path:
        values = ppigrf.igrf(
            math.degrees(anchor.longitude_rad),
            math.degrees(anchor.latitude_rad),
            anchor.height_m / 1000,
            date,
            coeff_fn=str(path),
        )
    enu = tuple(float(np.asarray(v).item()) / 1000 for v in values)
    if len(enu) != 3 or not np.isfinite(enu).all():
        raise ConfigError("IGRF returned invalid field")
    e, n, u = enu
    return ReferenceField(
        enu_ut=(e, n, u),
        ned_ut=(n, e, -u),
        declination_rad=math.atan2(e, n),
        inclination_rad=math.atan2(-u, math.hypot(e, n)),
        intensity_ut=math.sqrt(e * e + n * n + u * u),
        simulation_date=simulation_date,
        coefficient_sha256=hashlib.sha256(coefficients.read_bytes()).hexdigest(),
        package_version=version("ppigrf"),
    )


class DipoleSource(ConfigModel):
    """Softened ENU magnetic dipole with optional constant-velocity translation.

    Moment vector is A m2, velocity m/s and source position meters, all sharing
    explicit design provenance. Softening describes an extended synthetic source.
    """

    id: Identifier
    position_enu_m: Vector3
    moment_enu_am2: Vector3
    velocity_enu_mps: Vector3 = (0.0, 0.0, 0.0)
    core_radius: PhysicalParameter
    provenance: Provenance
    modulation_fraction: PhysicalParameter
    modulation_period: PhysicalParameter

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Require a finite positive core and period, and modulation fraction <= 1."""
        quantity(self.core_radius, "m", positive=True)
        quantity(self.modulation_period, "s", positive=True)
        if quantity(self.modulation_fraction, "1") > 1:
            raise ValueError("Dipole modulation_fraction must lie in [0,1]")
        return self


class MagneticConfig(ConfigModel):
    """Uncalibrated anomaly defaults; IGRF reference uses the world's WGS84 anchor."""

    simulation_date: str
    object_dipoles_enabled: bool
    perturbations_enabled: bool
    source_height: PhysicalParameter
    core_radius: PhysicalParameter
    dipole_coefficient: PhysicalParameter
    moment_direction_enu: Vector3
    indoor_sigma: PhysicalParameter
    outdoor_sigma: PhysicalParameter
    length_scale: PhysicalParameter
    comparison_spacing: PhysicalParameter
    comparison_height: PhysicalParameter
    spectral_features: int = Field(ge=1, le=4096)
    modulation_fraction: PhysicalParameter
    modulation_period: PhysicalParameter
    additional_sources: tuple[DipoleSource, ...] = ()

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Validate units and direction without running a field evaluation."""
        quantity(self.source_height, "m")
        quantity(self.core_radius, "m", positive=True)
        quantity(self.dipole_coefficient, "uT m/A", positive=True)
        quantity(self.indoor_sigma, "uT")
        quantity(self.outdoor_sigma, "uT")
        quantity(self.length_scale, "m", positive=True)
        quantity(self.comparison_spacing, "m", positive=True)
        quantity(self.comparison_height, "m", positive=True)
        quantity(self.modulation_period, "s", positive=True)
        if quantity(self.modulation_fraction, "1") > 1:
            raise ValueError("Modulation fraction exceeds one")
        if not math.isclose(math.hypot(*self.moment_direction_enu), 1.0, abs_tol=1e-10):
            raise ValueError("moment_direction_enu must be a unit vector")
        try:
            date = datetime.fromisoformat(self.simulation_date)
        except ValueError as exc:
            raise ValueError("simulation_date must be ISO 8601") from exc
        if date.tzinfo is not None or not datetime(1900, 1, 1) <= date <= datetime(2030, 1, 1):
            raise ValueError("IGRF-14 date outside 1900-2030 or includes timezone")
        ids = [source.id for source in self.additional_sources]
        if len(ids) != len(set(ids)):
            raise ValueError("Magnetic source IDs must be unique")
        return self


def default_magnetic() -> MagneticConfig:
    """Read the fixed-date, provenance-bearing engineering preset."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("magnetic.yaml").read_text("utf-8"))
    return MagneticConfig.model_validate_json(json.dumps(raw))


def dipole_field(
    source: DipoleSource, points: FloatArray, time_s: float, coefficient_ut_m_per_a: float
) -> FloatArray:
    """Evaluate curl of c*(m cross r)/(r²+a²)^(3/2), microtesla.

    This regularized dipole is finite at the source and tends to the point-dipole
    expression far from its declared core. Translation/modulation are synthetic
    scenario controls, not a dynamic electromagnetic solution.
    """
    points = receiver_points(points)
    if (
        not math.isfinite(time_s)
        or time_s < 0
        or not math.isfinite(coefficient_ut_m_per_a)
        or coefficient_ut_m_per_a <= 0
    ):
        raise ConfigError("Magnetic time/coefficient must be finite and nonnegative/positive")
    r = points - np.asarray(source.position_enu_m) - time_s * np.asarray(source.velocity_enu_mps)
    a2 = source.core_radius.value**2
    r2 = np.sum(r * r, axis=1)
    m = np.asarray(source.moment_enu_am2) * (
        1
        + source.modulation_fraction.value
        * math.sin(2 * math.pi * time_s / source.modulation_period.value)
    )
    field = (
        coefficient_ut_m_per_a
        * (3 * r * (r @ m)[:, None] + (2 * a2 - r2)[:, None] * m)
        / (r2 + a2)[:, None] ** 2.5
    )
    if not np.isfinite(field).all():
        raise ConfigError("Magnetic dipole calculation exceeds numerical range")
    return np.asarray(field, dtype=np.float64)


class SpectralPerturbation:
    """Static vector Gaussian field with finite-feature approximate RBF covariance.

    Conditional on frequencies, sine/cosine Gaussian coefficients give zero mean
    and unit component variance in the ensemble, not zero sample-spatial mean.
    Cross-component coefficients are independent. No divergence-free constraint
    is imposed on this phenomenological perturbation.
    """

    def __init__(self, length_m: float, features: int, rng: np.random.Generator) -> None:
        if (
            not math.isfinite(length_m)
            or length_m <= 0
            or type(features) is not int
            or not 1 <= features <= 4096
        ):
            raise ConfigError("Spectral field requires positive length and 1..4096 features")
        self.frequency = rng.normal(size=(features, 3)) / length_m
        self.cosine = rng.normal(size=(features, 3)) / math.sqrt(features)
        self.sine = rng.normal(size=(features, 3)) / math.sqrt(features)
        for values in (self.frequency, self.cosine, self.sine):
            values.setflags(write=False)

    def at(self, points: FloatArray) -> FloatArray:
        """Evaluate ENU positions in bounded chunks, independent of query order."""
        points = receiver_points(points)
        output = np.empty_like(points)
        for start in range(0, len(points), 512):
            phase = points[start : start + 512] @ self.frequency.T
            output[start : start + 512] = np.cos(phase) @ self.cosine + np.sin(phase) @ self.sine
        return output


class MagneticField:
    """World main field, object-attached dipoles and smooth seeded perturbation."""

    def __init__(self, world: World, config: MagneticConfig, streams: RandomStreams) -> None:
        self.reference = reference_field(
            world.config.geodesy.anchor.position(), config.simulation_date
        )
        self.config = config
        sources = list(config.additional_sources)
        if config.object_dipoles_enabled:
            for building in world.buildings:
                for obj in building.solids:
                    if (
                        obj.magnetic_moment.value <= 0
                        or not world.config.materials.get(obj.material).magnetic_relevant
                    ):
                        continue
                    center = obj.footprint.shape().centroid
                    moment = tuple(
                        v * obj.magnetic_moment.value for v in config.moment_direction_enu
                    )
                    sources.append(
                        DipoleSource(
                            id=f"{building.id}_{obj.id}",
                            position_enu_m=(center.x, center.y, config.source_height.value),
                            moment_enu_am2=(moment[0], moment[1], moment[2]),
                            core_radius=config.core_radius,
                            provenance=obj.magnetic_moment.provenance,
                            modulation_fraction=config.modulation_fraction,
                            modulation_period=config.modulation_period,
                        )
                    )
        if len({source.id for source in sources}) != len(sources):
            raise ConfigError("Additional magnetic source collides with generated object ID")
        self.sources = tuple(sources)
        self.perturbation = SpectralPerturbation(
            config.length_scale.value,
            config.spectral_features,
            streams.generator("magnetic/perturbation"),
        )

    def at(self, points: FloatArray, time_s: float, indoor_weight: FloatArray) -> FloatArray:
        """Return N x 3 ENU microtesla; indoor weights [0,1] allow smooth boundaries."""
        points = receiver_points(points)
        weight = np.asarray(indoor_weight, dtype=np.float64)
        if (
            not math.isfinite(time_s)
            or time_s < 0
            or weight.shape != (len(points),)
            or not np.isfinite(weight).all()
            or np.any((weight < 0) | (weight > 1))
        ):
            raise ConfigError(
                "Magnetic time must be nonnegative; indoor weights need N values in [0,1]"
            )
        result = np.tile(np.asarray(self.reference.enu_ut), (len(points), 1))
        for source in self.sources:
            result += dipole_field(source, points, time_s, self.config.dipole_coefficient.value)
        if self.config.perturbations_enabled:
            sigma = self.config.outdoor_sigma.value + weight * (
                self.config.indoor_sigma.value - self.config.outdoor_sigma.value
            )
            result += sigma[:, None] * self.perturbation.at(points)
        return np.asarray(result, dtype=np.float64)
