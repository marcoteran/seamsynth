"""Configurable dummy position models that emulate a validated ML model (REQ-MDL-023..044).

A dummy's output is ``truth(t) + e_t``. The truth comes only through the labelled
oracle-error-model channel. The error ``e_t`` follows the metrics an author would report
for a validated indoor positioning model.

**Error model.** A standardised planar vector, roughly ``N(0, I2)`` at every output,
mixes two parts:

- a spatial part ``u_s(x)``: a stationary Gaussian-process field with squared-exponential
  covariance of length ``spatial_length``. It is approximated by ``rff_features`` random
  Fourier features, so errors are locally consistent like real fingerprinting;
- a temporal part ``u_t``: a unit-variance AR(1) process with coefficient
  ``ar1_coefficient``.

They combine as ``z = sqrt(f) u_s + sqrt(1 - f) u_t``, with ``f = spatial_fraction``. The
standardised vector is then scaled by the fitted family:

- ``gaussian``: ``e = sigma z``;
- ``student_t``: ``e = s z / sqrt(W/nu)``, with ``W ~ chi2_nu`` drawn per output;
- ``gaussian_outlier``: ``e = sigma z``, multiplied by ``outlier_scale`` with probability
  ``outlier_probability``.

The bias-plus-covariance mode instead uses ``e = b + L z`` with ``L L^T = Sigma``.

**Zone scaling** multiplies the error by the largest configured factor among the zones
that contain the true position. The target statistics describe the unscaled model.

**Fitting.** Every family is a one-parameter scale family once ``nu``, the outlier
probability and the outlier scale are fixed. Each horizontal-error statistic is therefore
``c_i * sigma``, with ``c_i`` analytic, and the least-squares fit in log space is exact in
closed form. The validation table compares, per target, the analytic value with a
fixed-seed Monte Carlo estimate.

**Determinism.** Every random draw comes from named streams of the sensor run's master
seed and is indexed by the output tick. Unavailable windows still advance the streams, so
availability never shifts later errors.

**Labels.** Outputs, model cards, manifests and data cards say ``DUMMY
(oracle-error-model)``. A dummy is not an ML model and supports no accuracy claim.
"""

from __future__ import annotations

import json
import math
from functools import cached_property
from importlib.resources import files
from pathlib import Path
from typing import Literal, Self

import numpy as np
import yaml
from pydantic import Field, model_validator
from scipy import optimize, special, stats  # type: ignore[import-untyped]

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter
from thesisim.core.rng import RandomStreams
from thesisim.models.card import ExpectedError, ModelCard
from thesisim.models.interface import (
    ClassProbabilities,
    Features,
    FloatArray,
    InputSpec,
    Modality,
    ModelOutput,
    PositionModel,
    SensorWindow,
)
from thesisim.oracle.channel import LABEL, OracleErrorModelChannel, declared_dummy

DummyType = Literal[
    "dummy_ble",
    "dummy_wifi",
    "dummy_ble_wifi",
    "dummy_magnetic",
    "dummy_ble_wifi_magnetic",
    "dummy_custom",
]
TYPE_MODALITIES: dict[str, tuple[Modality, ...]] = {
    "dummy_ble": ("ble",),
    "dummy_wifi": ("wifi",),
    "dummy_ble_wifi": ("ble", "wifi"),
    "dummy_magnetic": ("magnetic",),
    "dummy_ble_wifi_magnetic": ("ble", "wifi", "magnetic"),
}
STATISTICS = ("mean", "median", "rmse", "p75", "p90", "p95")
_QUANTILES = {"median": 0.5, "p75": 0.75, "p90": 0.9, "p95": 0.95}
VALIDATION_SAMPLES = 200_000
_VALIDATION_SEED = 20261025


def _metres(value: PhysicalParameter | None, name: str) -> float | None:
    if value is None:
        return None
    if value.unit != "m" or value.value <= 0:
        raise ValueError(f"{name} must be a positive length in m")
    return value.value


class TargetStatistics(ConfigModel):
    """Horizontal error statistics the dummy should reproduce (metres); at least one."""

    mean: PhysicalParameter | None = None
    median: PhysicalParameter | None = None
    rmse: PhysicalParameter | None = None
    p75: PhysicalParameter | None = None
    p90: PhysicalParameter | None = None
    p95: PhysicalParameter | None = None

    @model_validator(mode="after")
    def some(self) -> Self:
        """At least one statistic, each a positive length."""
        values = self.values()
        if not values:
            raise ValueError("Give at least one target statistic")
        return self

    def values(self) -> dict[str, float]:
        """Statistic name to metres, for the given statistics only."""
        out: dict[str, float] = {}
        for name in STATISTICS:
            value = _metres(getattr(self, name), name)
            if value is not None:
                out[name] = value
        return out


class BiasCovariance(ConfigModel):
    """Direct error law: ENU bias (m) and row-major 2 x 2 covariance (m2)."""

    bias_m: tuple[float, float] = (0.0, 0.0)
    covariance_m2: tuple[float, float, float, float]

    @model_validator(mode="after")
    def positive_definite(self) -> Self:
        """Symmetric positive definite covariance."""
        xx, xy, yx, yy = self.covariance_m2
        if xy != yx or xx <= 0 or xx * yy - xy * yx <= 0:
            raise ValueError("covariance_m2 must be symmetric positive definite")
        return self


class ErrorDistribution(ConfigModel):
    """Family of the error radius; extra parameters are fixed, not fitted."""

    family: Literal["gaussian", "student_t", "gaussian_outlier"] = "gaussian"
    dof: float | None = Field(default=None, gt=2, le=1000)
    outlier_probability: float = Field(default=0.0, ge=0, lt=0.5)
    outlier_scale: float = Field(default=1.0, ge=1, le=100)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        """Student-t needs dof; the outlier mixture needs both of its parameters."""
        if (self.family == "student_t") != (self.dof is not None):
            raise ValueError("Student-t needs dof (> 2), and only it")
        mixture = self.outlier_probability > 0 or self.outlier_scale > 1
        if (self.family == "gaussian_outlier") != mixture:
            raise ValueError("Outlier parameters belong to the gaussian_outlier family")
        if self.family == "gaussian_outlier" and not (
            self.outlier_probability > 0 and self.outlier_scale > 1
        ):
            raise ValueError("gaussian_outlier needs probability > 0 and scale > 1")
        return self


class AvailabilityRule(ConfigModel):
    """Valid only if the window holds enough measurements of one modality.

    Radio rules count distinct transmitters heard; the magnetic rule counts
    magnetometer reports. Rules read the sensor window only, never truth.
    """

    modality: Literal["ble", "wifi", "magnetic"]
    min_count: int = Field(ge=1, le=10_000)


class ZoneScale(ConfigModel):
    """Error multiplier while the true position lies in one world zone."""

    zone_id: str = Field(min_length=1)
    scale: float = Field(gt=0, le=100)


class ClassConfusion(ConfigModel):
    """Symmetric confusion for one level: correct with ``accuracy``, else uniform."""

    level: Literal["building", "room"]
    labels: tuple[str, ...] = Field(min_length=2)
    accuracy: float = Field(gt=0, le=1)
    none_label: str = "none"

    @model_validator(mode="after")
    def unique(self) -> Self:
        """Labels are unique."""
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("Class labels must be unique")
        return self


class DummyConfig(ConfigModel):
    """One dummy model; either target statistics or a bias + covariance law."""

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    type: DummyType
    modalities: tuple[Literal["ble", "wifi", "magnetic"], ...] = ()
    target: TargetStatistics | None = None
    bias_covariance: BiasCovariance | None = None
    distribution: ErrorDistribution = Field(default_factory=ErrorDistribution)
    spatial_length: PhysicalParameter | None = None
    spatial_fraction: float = Field(default=0.0, ge=0, le=1)
    ar1_coefficient: float = Field(default=0.0, ge=0, lt=1)
    zone_scales: tuple[ZoneScale, ...] = ()
    availability: tuple[AvailabilityRule, ...] = ()
    window_s: float = Field(default=2.0, gt=0, le=600)
    rate_hz: float = Field(default=1.0, gt=0, le=100)
    latency_s: float = Field(default=0.0, ge=0, le=60)
    reported_sigma_factor: float = Field(default=1.0, gt=0, le=100)
    classes: tuple[ClassConfusion, ...] = ()
    rff_features: int = Field(default=512, ge=16, le=4096)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        """Exactly one error law; modalities follow the type; a spatial part needs a length."""
        if (self.target is None) == (self.bias_covariance is None):
            raise ValueError("Give exactly one of target statistics or bias_covariance")
        if self.bias_covariance is not None and self.distribution.family != "gaussian":
            raise ValueError("bias_covariance is a Gaussian law")
        if self.type == "dummy_custom":
            if not self.modalities or len(set(self.modalities)) != len(self.modalities):
                raise ValueError("dummy_custom needs a unique, non-empty modality subset")
        elif self.modalities and self.modalities != TYPE_MODALITIES[self.type]:
            raise ValueError(f"{self.type} has fixed modalities {TYPE_MODALITIES[self.type]}")
        if self.spatial_fraction > 0:
            _metres(self.spatial_length, "spatial_length")
            if self.spatial_length is None:
                raise ValueError("A spatial error part needs spatial_length")
        used = set(self.declared_modalities())
        if any(rule.modality not in used for rule in self.availability):
            raise ValueError("Availability rules must use the dummy's own modalities")
        if len({z.zone_id for z in self.zone_scales}) != len(self.zone_scales):
            raise ValueError("Zone scales must name each zone once")
        if len({c.level for c in self.classes}) != len(self.classes):
            raise ValueError("Each class level may be configured once")
        return self

    def declared_modalities(self) -> tuple[Modality, ...]:
        """The sensor modalities this dummy stands for."""
        return self.modalities if self.type == "dummy_custom" else TYPE_MODALITIES[self.type]


def _radius_cdf(r: float, family: ErrorDistribution, scale: float) -> float:
    if family.family == "gaussian":
        return 1.0 - math.exp(-(r**2) / (2 * scale**2))
    if family.family == "student_t":
        assert family.dof is not None
        return float(stats.f.cdf(r**2 / (2 * scale**2), 2, family.dof))
    p, k = family.outlier_probability, family.outlier_scale
    return (1 - p) * (1 - math.exp(-(r**2) / (2 * scale**2))) + p * (
        1 - math.exp(-(r**2) / (2 * (k * scale) ** 2))
    )


def unit_statistic(name: str, family: ErrorDistribution) -> float:
    """Value of a horizontal-error statistic for unit scale (it is linear in scale)."""
    if name == "mean":
        if family.family == "gaussian":
            return math.sqrt(math.pi / 2)
        if family.family == "student_t":
            nu = family.dof
            assert nu is not None
            return (
                math.sqrt(math.pi * nu)
                / 2
                * math.exp(special.gammaln((nu - 1) / 2) - special.gammaln(nu / 2))
            )
        p, k = family.outlier_probability, family.outlier_scale
        return math.sqrt(math.pi / 2) * ((1 - p) + p * k)
    if name == "rmse":
        if family.family == "gaussian":
            return math.sqrt(2.0)
        if family.family == "student_t":
            nu = family.dof
            assert nu is not None
            return math.sqrt(2 * nu / (nu - 2))
        p, k = family.outlier_probability, family.outlier_scale
        return math.sqrt(2 * ((1 - p) + p * k**2))
    q = _QUANTILES[name]
    if family.family == "gaussian":
        return math.sqrt(-2 * math.log(1 - q))
    if family.family == "student_t":
        assert family.dof is not None
        return math.sqrt(2 * float(stats.f.ppf(q, 2, family.dof)))
    upper = 10.0 * family.outlier_scale
    return float(optimize.brentq(lambda r: _radius_cdf(r, family, 1.0) - q, 0.0, upper, xtol=1e-14))


def per_axis_variance(family: ErrorDistribution, scale: float) -> float:
    """Variance of one ENU error component for the fitted scale (m2)."""
    if family.family == "gaussian":
        return scale**2
    if family.family == "student_t":
        nu = family.dof
        assert nu is not None
        return scale**2 * nu / (nu - 2)
    p, k = family.outlier_probability, family.outlier_scale
    return scale**2 * ((1 - p) + p * k**2)


class ValidationRow(ConfigModel):
    """One target statistic: requested, analytic and Monte Carlo achieved values (m)."""

    statistic: str
    target_m: float | None
    analytic_m: float | None
    monte_carlo_m: float
    relative_error: float | None


class FittedErrorModel(ConfigModel):
    """Fitted scale and its validation table."""

    family: str
    scale_m: float | None
    per_axis_sigma_m: float
    rows: tuple[ValidationRow, ...]


def _radii_sample(config: DummyConfig, scale: float, rng: np.random.Generator) -> FloatArray:
    z = rng.normal(size=(VALIDATION_SAMPLES, 2))
    family = config.distribution
    if config.bias_covariance is not None:
        law = config.bias_covariance
        chol = np.linalg.cholesky(np.array(law.covariance_m2).reshape(2, 2))
        errors = np.asarray(law.bias_m) + z @ chol.T
    elif family.family == "gaussian":
        errors = scale * z
    elif family.family == "student_t":
        assert family.dof is not None
        w = rng.chisquare(family.dof, size=VALIDATION_SAMPLES)
        errors = scale * z / np.sqrt(w / family.dof)[:, None]
    else:
        outlier = rng.random(VALIDATION_SAMPLES) < family.outlier_probability
        errors = scale * z * np.where(outlier, family.outlier_scale, 1.0)[:, None]
    radii: FloatArray = np.linalg.norm(errors, axis=1)
    return radii


def _sample_statistic(name: str, radii: FloatArray) -> float:
    if name == "mean":
        return float(radii.mean())
    if name == "rmse":
        return float(np.sqrt((radii**2).mean()))
    return float(np.quantile(radii, _QUANTILES[name]))


def fit_error_model(config: DummyConfig) -> FittedErrorModel:
    """Closed-form scale fit plus the analytic/Monte Carlo validation table."""
    rng = np.random.default_rng(_VALIDATION_SEED)
    family = config.distribution
    if config.target is None:
        assert config.bias_covariance is not None
        radii = _radii_sample(config, 1.0, rng)
        cov = np.array(config.bias_covariance.covariance_m2).reshape(2, 2)
        return FittedErrorModel(
            family="bias_covariance",
            scale_m=None,
            per_axis_sigma_m=float(math.sqrt(np.trace(cov) / 2)),
            rows=tuple(
                ValidationRow(
                    statistic=name,
                    target_m=None,
                    analytic_m=None,
                    monte_carlo_m=_sample_statistic(name, radii),
                    relative_error=None,
                )
                for name in STATISTICS
            ),
        )
    targets = config.target.values()
    unit = {name: unit_statistic(name, family) for name in STATISTICS}
    scale = math.exp(
        sum(math.log(v) - math.log(unit[name]) for name, v in targets.items()) / len(targets)
    )
    radii = _radii_sample(config, scale, rng)
    rows = tuple(
        ValidationRow(
            statistic=name,
            target_m=targets.get(name),
            analytic_m=unit[name] * scale,
            monte_carlo_m=_sample_statistic(name, radii),
            relative_error=(unit[name] * scale - targets[name]) / targets[name]
            if name in targets
            else None,
        )
        for name in STATISTICS
    )
    return FittedErrorModel(
        family=family.family,
        scale_m=scale,
        per_axis_sigma_m=math.sqrt(per_axis_variance(family, scale)),
        rows=rows,
    )


@declared_dummy
class DummyModel(PositionModel):
    """Dummy position model; reads truth only through the oracle-error-model channel."""

    label = LABEL

    def __init__(self, config: DummyConfig, sensor_bundle: Path, run_seed: int) -> None:
        self.config, self.name = config, config.name
        self.channel = OracleErrorModelChannel(sensor_bundle, self)
        self.fitted = fit_error_model(config)
        streams = RandomStreams(run_seed)
        prefix = f"models/dummy_{config.name}"
        self._temporal_rng = streams.generator(f"{prefix}/temporal")
        self._mixing_rng = streams.generator(f"{prefix}/mixing")
        self._class_rng = streams.generator(f"{prefix}/classes")
        rff = streams.generator(f"{prefix}/spatial")
        length = config.spatial_length.value if config.spatial_length else 1.0
        m = config.rff_features
        self._omega = rff.normal(scale=1.0 / length, size=(2, m, 2))
        self._phase = rff.uniform(0, 2 * math.pi, size=(2, m))
        self._draws: list[tuple[FloatArray, float, float, FloatArray]] = []
        self._ar: FloatArray = np.zeros(2)
        self.zone_scale = {z.zone_id: z.scale for z in config.zone_scales}

    @cached_property
    def _spec(self) -> InputSpec:
        c = self.config
        modalities = c.declared_modalities()
        if "magnetic" in modalities:
            modalities = (*modalities, "accelerometer")
        return InputSpec(
            modalities=modalities, window_s=c.window_s, rate_hz=c.rate_hz, latency_s=c.latency_s
        )

    def input_spec(self) -> InputSpec:
        return self._spec

    def model_card(self) -> ModelCard:
        target = self.config.target.values() if self.config.target else {}
        return ModelCard(
            name=self.name,
            version="1",
            framework="dummy",
            input=self._spec,
            expected_error=ExpectedError(
                **{f"{k}_m": v for k, v in target.items()},
                source="declared dummy target (oracle-error-model), not a validated model",
            )
            if target
            else None,
            description=f"{LABEL}: {self.config.type}, {self.fitted.family} error law",
        )

    def preprocess(self, window: SensorWindow) -> Features:
        counts: list[float] = []
        reason = None
        for rule in self.config.availability:
            count = (
                len(window.magnetometer)
                if rule.modality == "magnetic"
                else len(window.detected(rule.modality))
            )
            counts.append(float(count))
            if count < rule.min_count and reason is None:
                reason = f"availability: {count} {rule.modality} < {rule.min_count}"
        vector = np.asarray(counts, dtype=np.float32)
        return Features(window.time_s, vector, reason is None, reason, ())

    def _draw(self, tick: int) -> tuple[FloatArray, float, float, FloatArray]:
        """Per-tick variates, generated in order so unavailable ticks still advance."""
        rho = self.config.ar1_coefficient
        while len(self._draws) < tick:
            eps = self._temporal_rng.normal(size=2)
            self._ar = eps if not self._draws else rho * self._ar + math.sqrt(1 - rho**2) * eps
            family = self.config.distribution
            chi = (
                float(self._mixing_rng.chisquare(family.dof))
                if family.family == "student_t" and family.dof is not None
                else 1.0
            )
            outlier = float(self._mixing_rng.random())
            self._draws.append((self._ar.copy(), chi, outlier, self._class_rng.random(2)))
        return self._draws[tick - 1]

    def _spatial(self, xy: tuple[float, float]) -> FloatArray:
        point = np.asarray(xy)
        m = self.config.rff_features
        values = [
            math.sqrt(2.0 / m) * float(np.cos(self._omega[c] @ point + self._phase[c]).sum())
            for c in range(2)
        ]
        return np.asarray(values)

    def predict(self, features: Features) -> ModelOutput:
        c = self.config
        tick = int(round(features.time_s * c.rate_hz))
        temporal, chi, outlier, class_draws = self._draw(tick)
        if not features.valid:
            return self.invalid(features, features.reason or "unavailable")
        if not self.channel.covers(features.time_s):
            return self.invalid(features, "no truth sample at this epoch")
        truth = self.channel.position(features.time_s)
        building, room, zones = self.channel.membership(features.time_s)
        f = c.spatial_fraction
        z = math.sqrt(f) * self._spatial(truth) + math.sqrt(1 - f) * temporal if f else temporal
        family = c.distribution
        zone = max((self.zone_scale.get(zone, 1.0) for zone in zones), default=1.0)
        if c.bias_covariance is not None:
            law = c.bias_covariance
            cov = np.array(law.covariance_m2).reshape(2, 2)
            error = np.asarray(law.bias_m) + np.linalg.cholesky(cov) @ z
            reported = cov
        else:
            scale = self.fitted.scale_m
            assert scale is not None
            if family.family == "student_t":
                assert family.dof is not None
                error = scale * z / math.sqrt(chi / family.dof)
            elif family.family == "gaussian_outlier":
                error = (
                    scale
                    * z
                    * (family.outlier_scale if outlier < family.outlier_probability else 1.0)
                )
            else:
                error = scale * z
            reported = np.eye(2) * per_axis_variance(family, scale)
        error = error * zone
        reported = reported * (zone * c.reported_sigma_factor) ** 2
        position = np.asarray(truth) + error
        probabilities = tuple(
            self._classes(level, building, room, draw)
            for level, draw in zip(c.classes, class_draws, strict=False)
        )
        return ModelOutput(
            model=self.name,
            label=LABEL,
            time_s=features.time_s,
            report_time_s=features.time_s + c.latency_s,
            valid=True,
            position_enu_m=(float(position[0]), float(position[1])),
            covariance_m2=(
                float(reported[0, 0]),
                float(reported[0, 1]),
                float(reported[1, 0]),
                float(reported[1, 1]),
            ),
            class_probabilities=probabilities,
        )

    def _classes(
        self, level: ClassConfusion, building: str | None, room: str | None, draw: float
    ) -> ClassProbabilities:
        truth = (building if level.level == "building" else room) or level.none_label
        if truth not in level.labels:
            raise ConfigError(f"{self.name}: true {level.level} {truth!r} is not a listed label")
        others = [label for label in level.labels if label != truth]
        if draw < level.accuracy:
            predicted = truth
        else:
            predicted = others[
                min(
                    int((draw - level.accuracy) / (1 - level.accuracy) * len(others)),
                    len(others) - 1,
                )
            ]
        rest = (1 - level.accuracy) / len(others)
        return ClassProbabilities(
            level=level.level,
            labels=level.labels,
            probabilities=tuple(
                level.accuracy if label == predicted else rest for label in level.labels
            ),
        )


def _preset() -> dict[str, object]:
    raw = yaml.safe_load(files("thesisim.presets").joinpath("models.yaml").read_text("utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError("presets/models.yaml must be a mapping")
    return raw


def default_dummies() -> tuple[DummyConfig, ...]:
    """The section 7 default dummies with moderate declared error levels."""
    raw = _preset()["dummies"]
    if not isinstance(raw, list):
        raise ConfigError("presets/models.yaml dummies must be a list")
    return tuple(DummyConfig.model_validate_json(json.dumps(item)) for item in raw)


def preset_block(name: str) -> object:
    """Another named block of ``presets/models.yaml`` (encodings, multilateration)."""
    return _preset()[name]
