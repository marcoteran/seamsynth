"""Physical parameter provenance; recording a source does not verify its science."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from thesisim.core.config import ConfigModel


class Provenance(ConfigModel):
    """Source identity and verification flag, independent of units and frame."""

    kind: Literal[
        "dataset_derived", "literature", "thesis_corpus", "standard", "declared_assumption"
    ]
    reference: str | None = Field(default=None, min_length=1)
    note: str = Field(min_length=1)
    verified: bool = False

    @model_validator(mode="after")
    def check_verification(self) -> Self:
        """Reject verified assumptions and verification flags without a reference."""
        if self.verified and (self.kind == "declared_assumption" or self.reference is None):
            raise ValueError("verified requires a reference and a non-assumption provenance kind")
        return self


class PhysicalParameter(ConfigModel):
    """One finite scalar, its explicit unit, and provenance; frame belongs in its model."""

    value: float
    unit: str = Field(min_length=1)
    provenance: Provenance
