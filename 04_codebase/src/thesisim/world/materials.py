"""Provenance-bearing, immutable material catalog; no propagation is performed."""

from __future__ import annotations

from importlib.resources import files
from typing import Self

import yaml
from pydantic import Field, model_validator

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ConfigError
from thesisim.core.provenance import PhysicalParameter


def quantity(parameter: PhysicalParameter, unit: str, *, positive: bool = False) -> float:
    """Validate a scalar unit and sign; return the value without implicit conversion.

    Args:
        parameter: Provenance-bearing finite scalar.
        unit: Exact SI/display-boundary unit token expected by the caller.
        positive: Require strictly positive rather than nonnegative values.
    """
    if parameter.unit != unit:
        raise ValueError(f"Expected unit {unit!r}, got {parameter.unit!r}; convert explicitly")
    if parameter.value < 0 or (positive and parameter.value == 0):
        raise ValueError(f"Expected {'positive' if positive else 'nonnegative'} {unit} value")
    return parameter.value


class Material(ConfigModel):
    """Empirical penetration losses in dB at 2.4/5 GHz and reflection magnitude.

    Reflection is a dimensionless amplitude magnitude, not a power coefficient.
    Magnetic relevance is descriptive; actual source moments belong to objects.
    """

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    loss_24: PhysicalParameter
    loss_5: PhysicalParameter
    reflection_magnitude: PhysicalParameter
    magnetic_relevant: bool

    @model_validator(mode="after")
    def validate_parameters(self) -> Self:
        """Reject wrong units, negative loss and reflection magnitudes above one."""
        quantity(self.loss_24, "dB")
        quantity(self.loss_5, "dB")
        if quantity(self.reflection_magnitude, "1") > 1:
            raise ValueError("reflection_magnitude must lie in [0, 1]")
        return self


class MaterialCatalog(ConfigModel):
    """Immutable named material sequence; serialized order is preserved."""

    materials: tuple[Material, ...]

    @model_validator(mode="after")
    def unique_names(self) -> Self:
        """Reject empty catalogs and ambiguous duplicate names."""
        names = [material.name for material in self.materials]
        if not names or len(set(names)) != len(names):
            raise ValueError("Material names must be unique and the catalog nonempty")
        return self

    def get(self, name: str) -> Material:
        """Find a material or raise an actionable config error naming valid choices."""
        for material in self.materials:
            if material.name == name:
                return material
        raise ConfigError(f"Unknown material {name!r}; choose {[m.name for m in self.materials]}")


def default_materials() -> MaterialCatalog:
    """Load the shipped assumption-only catalog, without a global mutable cache."""
    # YAML lists become immutable tuples only through pydantic's JSON boundary.
    import json

    raw = yaml.safe_load(files("thesisim.presets").joinpath("materials.yaml").read_text("utf-8"))
    return MaterialCatalog.model_validate_json(json.dumps(raw))
