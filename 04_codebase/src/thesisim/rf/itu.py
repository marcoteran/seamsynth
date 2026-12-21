"""Verified P.1238-13 section 3.1 deterministic mean, with explicit domain guards."""

from __future__ import annotations

import json
import math
from importlib.resources import files
from typing import Literal, Self

import numpy as np
import yaml
from pydantic import model_validator
from shapely import Point

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter
from thesisim.rf.config import Band, PropagationConfig, Transmitter
from thesisim.rf.propagation import FloatArray, NativePropagation, receiver_points
from thesisim.world.composition import World
from thesisim.world.materials import quantity


class ITUCoefficients(ConfigModel):
    """One verified Table 2 row, including its applicability and published sigma."""

    environment: Literal["office", "corridor", "industrial", "conference"]
    los: bool
    alpha: PhysicalParameter
    beta: PhysicalParameter
    gamma: PhysicalParameter
    sigma: PhysicalParameter
    minimum_frequency: PhysicalParameter
    maximum_frequency: PhysicalParameter
    minimum_distance: PhysicalParameter
    maximum_distance: PhysicalParameter

    @model_validator(mode="after")
    def validate_units(self) -> Self:
        """Require explicit GHz/meters/dB, ordered ranges and positive coefficients."""
        for parameter in (self.alpha, self.gamma):
            quantity(parameter, "1", positive=True)
        for parameter in (self.beta, self.sigma):
            quantity(parameter, "dB", positive=True)
        for parameter in (self.minimum_frequency, self.maximum_frequency):
            quantity(parameter, "GHz", positive=True)
        for parameter in (self.minimum_distance, self.maximum_distance):
            quantity(parameter, "m", positive=True)
        if (
            self.minimum_frequency.value > self.maximum_frequency.value
            or self.minimum_distance.value > self.maximum_distance.value
        ):
            raise ValueError("ITU applicability bounds must be ordered")
        return self


def coefficient_table() -> tuple[ITUCoefficients, ...]:
    """Read all eight visually verified P.1238-13 Table 2 rows with source provenance."""
    raw = yaml.safe_load(files("thesisim.presets").joinpath("itu_p1238_13.yaml").read_text("utf-8"))
    return tuple(ITUCoefficients.model_validate_json(json.dumps(row)) for row in raw["rows"])


class ITUIndoorMean:
    """Isotropic, same-building/same-floor median-loss adapter, no silent extrapolation.

    RSS = transmit_power - (10 alpha log10(d_m) + beta + 10 gamma log10(f_GHz)).
    d is slant range; f is the nominal 2.4/5 GHz band frequency. The calibrated
    RSS-at-reference intercept is deliberately unused. Geometry classifies LoS
    but supplies no extra wall loss. Separate stochastic RF is not the ITU NLoS
    Monte Carlo procedure and must not be represented as standard compliance.
    """

    def __init__(self, config: PropagationConfig) -> None:
        if config.model != "itu_p1238_style":
            raise ConfigError("ITU adapter requires itu_p1238_style model")
        self.config = config
        self.rows = {
            row.los: row for row in coefficient_table() if row.environment == config.itu_environment
        }
        native = PropagationConfig(**{**config.model_dump(), "model": "multi_wall"})
        self.native = NativePropagation(native)

    def predict_with_regime(
        self, tx: Transmitter, rx_points: FloatArray, world: World, band: Band
    ) -> tuple[FloatArray, tuple[str, ...]]:
        """Return dBm plus per-row itu_los/itu_nlos/native_fallback provenance."""
        points = receiver_points(rx_points)
        if band != tx.band:
            raise ConfigError("Requested band differs from transmitter band")
        if tx.antenna != "isotropic":
            raise ConfigError("ITU Table 2 adapter requires an isotropic antenna")
        building = next((b for b in world.buildings if b.id == tx.building_id), None)
        footprint = building.footprint.shape() if building is not None else None
        inside = footprint is not None and footprint.covers(Point(tx.position_enu_m[:2]))
        frequency = 2.4 if band == "2.4GHz" else 5.0
        result = np.empty(len(points))
        regimes = []
        for i, point in enumerate(points):
            distance = math.dist(tx.position_enu_m, point)
            los = not self.native.obstructions(tx, tuple(point), world, band)
            row = self.rows[los]
            valid = bool(inside and footprint is not None and footprint.covers(Point(point[:2])))
            valid = valid and row.minimum_distance.value <= distance <= row.maximum_distance.value
            valid = (
                valid and row.minimum_frequency.value <= frequency <= row.maximum_frequency.value
            )
            if not valid:
                if self.config.itu_out_of_domain == "error":
                    raise ConfigError(
                        f"Receiver {i} outside P.1238-13 {self.config.itu_environment} {'LoS' if los else 'NLoS'} domain; select explicit native_fallback for mixed indoor/outdoor use"
                    )
                result[i] = self.native.mean_rss_dbm(tx, points[i : i + 1], world, band)[0]
                regimes.append("native_fallback")
            else:
                loss = (
                    10 * row.alpha.value * math.log10(distance)
                    + row.beta.value
                    + 10 * row.gamma.value * math.log10(frequency)
                )
                result[i] = tx.transmit_power.value - loss
                regimes.append("itu_los" if los else "itu_nlos")
        return result, tuple(regimes)

    def mean_rss_dbm(
        self, tx: Transmitter, rx_points: FloatArray, world: World, band: Band
    ) -> FloatArray:
        """Return deterministic means; use predict_with_regime to inspect fallback rows."""
        return self.predict_with_regime(tx, rx_points, world, band)[0]

    def describe(self) -> dict[str, object]:
        """Expose verified coefficient provenance and the exact limited adapter scope."""
        return {
            "backend": "itu_p1238_style",
            "recommendation": "ITU-R P.1238-13 (09/2025)",
            "section": "3.1, equation (1), Table 2; printed page 6",
            "formula": "RSS_dBm = transmit_power_dBm - 10*alpha*log10(d_m) - beta - 10*gamma*log10(f_GHz)",
            "frequency": "Nominal configured band, 2.4 or 5 GHz; not individual channel center",
            "config": self.config.model_dump(mode="json"),
            "coefficients": [self.rows[los].model_dump(mode="json") for los in (True, False)],
            "scope": "Deterministic same-floor mean only; not the NLoS Monte Carlo procedure",
            "outside_domain": self.config.itu_out_of_domain,
            "evidence_label": "E0",
            "calibrated": False,
        }
