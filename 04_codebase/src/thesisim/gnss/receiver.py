"""Declared GNSS acquisition, error and quality proxies; not a satellite RF solver."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from importlib.resources import files
from typing import Literal, Self

import numpy as np
import yaml
from pydantic import model_validator
from shapely import Point
from shapely.ops import nearest_points

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.measurements import GnssObservation, GnssQuality
from thesisim.core.provenance import PhysicalParameter
from thesisim.core.rng import RandomStreams
from thesisim.sensors.clock import AcquisitionAttempt, SensorClock
from thesisim.sensors.faults import FaultLink, FaultReport, FaultRule
from thesisim.world.composition import World
from thesisim.world.geodesy import LocalFrame
from thesisim.world.geometry import aperture_line
from thesisim.world.materials import quantity
from thesisim.world.outdoor import QualityZone


class GnssConfig(ConfigModel):
    """All physics/proxy defaults are provenance-bearing E0 assumptions."""

    clock: SensorClock
    horizontal_sigma: PhysicalParameter
    vertical_sigma: PhysicalParameter
    correlated_fraction: PhysicalParameter
    tau: PhysicalParameter
    penetration: PhysicalParameter
    transition_sigma_scale: PhysicalParameter
    transition_availability: PhysicalParameter
    warm_min: PhysicalParameter
    warm_max: PhysicalParameter
    hot_min: PhysicalParameter
    hot_max: PhysicalParameter
    hot_memory: PhysicalParameter
    loss_min: PhysicalParameter
    loss_max: PhysicalParameter
    reporting_factor: PhysicalParameter
    outlier_scale: PhysicalParameter
    tail_df: PhysicalParameter
    satellites_view: PhysicalParameter
    satellites_use: PhysicalParameter
    cn0: PhysicalParameter
    quality_zones: tuple[QualityZone, ...] = ()

    @model_validator(mode="after")
    def valid_parameters(self) -> Self:
        """Validate units, distribution domains and proxy counts before simulation."""
        if self.clock.id != "gnss":
            raise ValueError("GNSS clock ID must be gnss")
        for name in ("horizontal_sigma", "vertical_sigma", "penetration", "outlier_scale"):
            quantity(getattr(self, name), "m", positive=True)
        for name in ("tau", "hot_memory"):
            quantity(getattr(self, name), "s", positive=True)
        for prefix in ("warm", "hot", "loss"):
            low, high = getattr(self, prefix + "_min"), getattr(self, prefix + "_max")
            if quantity(low, "s") > quantity(high, "s"):
                raise ValueError("GNSS dwell bounds must be ordered")
        for name in ("correlated_fraction", "transition_availability"):
            if quantity(getattr(self, name), "1") > 1:
                raise ValueError("GNSS fractions/probabilities must lie in [0,1]")
        for name in ("transition_sigma_scale", "reporting_factor", "tail_df"):
            quantity(getattr(self, name), "1", positive=True)
        if self.transition_sigma_scale.value < 1 or self.tail_df.value <= 2:
            raise ValueError("Transition scale must be >=1 and Student-t df >2")
        view, use = (
            quantity(getattr(self, name), "1") for name in ("satellites_view", "satellites_use")
        )
        if not (4 <= use <= view) or any(v != int(v) for v in (use, view)):
            raise ValueError("Satellite proxies require integer view >= use >= 4")
        quantity(self.cn0, "dB-Hz", positive=True)
        if len({z.zone.id for z in self.quality_zones}) != len(self.quality_zones):
            raise ValueError("Duplicate custom GNSS zone ID")
        return self


def default_gnss() -> GnssConfig:
    """Load declared receiver assumptions; no package/network calibration lookup."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("gnss.yaml").read_text("utf-8"))
    return GnssConfig.model_validate_json(json.dumps(raw))


@dataclass(frozen=True)
class GnssEnvironment:
    """Hidden synthesis-only context, computed from immutable map geometry."""

    regime: Literal["outdoor", "transition", "deep_indoor"]
    sigma_scale: float
    availability: float
    tau_s: float
    bias_m: float
    outlier_probability: float
    zone_ids: tuple[str, ...]
    bias_direction: tuple[float, float]


class GnssReceiver:
    """Tick-observed acquisition/loss dwell, stationary AR error and explicit null fixes."""

    def __init__(
        self, world: World, config: GnssConfig, rules: tuple[FaultRule, ...], streams: RandomStreams
    ) -> None:
        self.config, self.world = config, world
        self.frame = LocalFrame(
            anchor=world.config.geodesy.anchor.position(),
            ellipsoid=world.config.geodesy.ellipsoid,
            anchor_provenance=world.config.geodesy.anchor.latitude.provenance,
        )
        self.buildings = tuple((b, b.footprint.shape()) for b in world.buildings)
        self.apertures = {
            b.id: tuple(
                aperture_line(a, next(w for w in b.walls if w.id == a.wall_id))
                for a in b.apertures
                if shape.boundary.distance(Point(a.center)) < 1e-6
            )
            for b, shape in self.buildings
        }
        self.zones = (*world.outdoor.quality_zones, *config.quality_zones)
        if len({z.zone.id for z in self.zones}) != len(self.zones):
            raise ConfigError("Custom GNSS zone collides with a world quality-zone ID")
        self.zone_shapes = tuple((z, z.zone.footprint.shape()) for z in self.zones)
        self.facades = tuple((b.id, shape) for b, shape in self.buildings) + tuple(
            (n.id, n.footprint.shape()) for n in world.outdoor.neighbors
        )
        self.rng = {
            name: streams.generator(f"gnss/{name}")
            for name in ("correlated", "white", "availability", "dwell", "bias", "outlier")
        }
        self.faults = FaultLink("gnss", "position", 3, "m", rules, streams)
        self.correlated = self.rng["correlated"].normal(size=3)
        self.bias = np.zeros(3)
        self.locked = False
        self.ready_at: float | None = None
        self.loss_at: float | None = None
        self.last_lock: float | None = None
        self.last_time: float | None = None
        self.last_index = -1

    def environment(self, position: tuple[float, float, float]) -> GnssEnvironment:
        """Outer apertures alone admit indoor penetration; overlapping zones aggregate."""
        if len(position) != 3 or not all(math.isfinite(v) for v in position):
            raise ConfigError("GNSS position must be a finite ENU three-vector")
        point = Point(position[:2])
        c = self.config
        building = next((b for b, shape in self.buildings if shape.covers(point)), None)
        transition = any(z.footprint.shape().covers(point) for z in self.world.transition_zones)
        if building is not None:
            transition = any(
                line.distance(point) <= c.penetration.value for line in self.apertures[building.id]
            )
        regime: Literal["outdoor", "transition", "deep_indoor"] = (
            "transition" if transition else "deep_indoor" if building is not None else "outdoor"
        )
        selected = tuple(z for z, shape in self.zone_shapes if shape.covers(point))
        scale = max(
            [
                c.transition_sigma_scale.value if regime != "outdoor" else 1.0,
                *[z.sigma_scale.value for z in selected],
            ]
        )
        availability = min(
            [
                c.transition_availability.value if regime != "outdoor" else 1.0,
                *[z.availability_probability.value for z in selected],
            ]
        )
        tau = max([c.tau.value, *[z.tau_s.value for z in selected]])
        bias = max([0.0, *[z.bias_m.value for z in selected]])
        probability = max([0.0, *[z.outlier_probability.value for z in selected]])
        direction = np.zeros(2)
        if bias:
            _, shape = min(self.facades, key=lambda entry: (point.distance(entry[1]), entry[0]))
            edge = nearest_points(shape.boundary, point)[0]
            direction = np.array(position[:2]) - np.array(edge.coords[0])
            if np.linalg.norm(direction) < 1e-12:
                direction = np.array(position[:2]) - np.array(shape.centroid.coords[0])
            norm = float(np.linalg.norm(direction))
            if norm:
                direction /= norm
        return GnssEnvironment(
            regime,
            scale,
            availability,
            tau,
            bias,
            probability,
            tuple(sorted(z.zone.id for z in selected)),
            (float(direction[0]), float(direction[1])),
        )

    def _dwell(self, prefix: str) -> float:
        return float(
            self.rng["dwell"].uniform(
                getattr(self.config, prefix + "_min").value,
                getattr(self.config, prefix + "_max").value,
            )
        )

    def sample(
        self,
        event: AcquisitionAttempt,
        position: tuple[float, float, float],
        zones: frozenset[str] = frozenset(),
    ) -> tuple[GnssObservation | None, FaultReport, GnssEnvironment]:
        """Advance state on every attempt; report invalid fixes without stale coordinates."""
        t = event.acquisition_time_s
        c = self.config
        if (
            event.sensor_id != "gnss"
            or event.index != self.last_index + 1
            or not math.isfinite(t)
            or t < 0
            or (self.last_time is not None and t <= self.last_time)
        ):
            raise ConfigError("GNSS requires consecutive attempts at increasing acquisition times")
        env = self.environment(position)
        dt = t - self.last_time if self.last_time is not None else 0.0
        rho = math.exp(-dt / env.tau_s)
        self.correlated = rho * self.correlated + math.sqrt(
            -math.expm1(-2 * dt / env.tau_s)
        ) * self.rng["correlated"].normal(size=3)
        sigma = (
            np.array([c.horizontal_sigma.value, c.horizontal_sigma.value, c.vertical_sigma.value])
            * env.sigma_scale
        )
        noise = sigma * (
            c.correlated_fraction.value * self.correlated
            + math.sqrt(1 - c.correlated_fraction.value**2) * self.rng["white"].normal(size=3)
        )
        self.bias = (
            np.array([*env.bias_direction, 0.0])
            * env.bias_m
            * (1 + abs(float(self.rng["bias"].standard_t(c.tail_df.value))))
        )
        outlier = self.rng["outlier"].standard_t(c.tail_df.value, size=3) * c.outlier_scale.value
        if self.rng["outlier"].random() < env.outlier_probability:
            noise += outlier
        if env.regime == "deep_indoor":
            self.ready_at = None
            if self.locked and self.loss_at is None:
                self.loss_at = t + self._dwell("loss")
            if self.loss_at is not None and t >= self.loss_at:
                self.locked = False
        else:
            self.loss_at = None
            if not self.locked:
                if self.ready_at is None:
                    prefix = (
                        "hot"
                        if self.last_lock is not None and t - self.last_lock <= c.hot_memory.value
                        else "warm"
                    )
                    self.ready_at = t + self._dwell(prefix)
                if t >= self.ready_at:
                    self.locked = True
                    self.ready_at = None
        if any(
            deadline is not None and not math.isfinite(deadline)
            for deadline in (self.ready_at, self.loss_at)
        ):
            raise ConfigError("GNSS acquisition/loss deadline overflowed")
        if self.locked:
            self.last_lock = t
        reception_draw = self.rng["availability"].random()
        available = self.locked and reception_draw < env.availability
        audit = self.faults.sample(
            t,
            tuple(np.asarray(position) + self.bias),
            tuple(noise),
            zones=zones | frozenset(env.zone_ids),
            available=available and not event.dropped,
        )
        self.last_time, self.last_index = t, event.index
        if event.dropped:
            return None, audit, env
        valid = audit.value is not None
        view = max(4, round(c.satellites_view.value / env.sigma_scale))
        cn0: float | None = c.cn0.value - 10 * math.log10(env.sigma_scale)
        if env.regime == "deep_indoor" and not self.locked:
            view = 0
            cn0 = None
        used = min(view, max(4, round(c.satellites_use.value / env.sigma_scale))) if valid else 0
        value = (
            (float(audit.value[0]), float(audit.value[1]), float(audit.value[2]))
            if audit.value is not None
            else None
        )
        geo = self.frame.to_geodetic(value) if value is not None else None
        quality = GnssQuality(
            valid=valid,
            fix_type="3d" if valid else "none",
            latitude_deg=math.degrees(geo.latitude_rad) if geo else None,
            longitude_deg=math.degrees(geo.longitude_rad) if geo else None,
            altitude_m=geo.height_m if geo else None,
            horizontal_sigma_m=c.horizontal_sigma.value * env.sigma_scale * c.reporting_factor.value
            if valid
            else None,
            satellites_in_view=view,
            satellites_in_use=used,
            mean_cn0_dbhz=cn0,
        )
        return (
            GnssObservation(
                index=event.index,
                timestamp_s=event.timestamp_s,
                report_time_s=event.report_time_s,
                value=value,
                gnss=quality,
            ),
            audit,
            env,
        )
