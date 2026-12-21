"""Named random-stream factories; no global RNG or creation-order dependence."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from thesisloc.utils.random import derive_child_seed

from thesisim.core.errors import ConfigError


@dataclass(frozen=True, slots=True)
class RandomStreams:
    """Factory for independently owned PCG64 streams from a dimensionless master seed."""

    master_seed: int

    def __post_init__(self) -> None:
        if type(self.master_seed) is not int or not 0 <= self.master_seed < 2**63:
            raise ConfigError("master_seed must be an integer in [0, 2**63).")

    def seed(self, name: str) -> int:
        """Return the unchanged thesisloc child-seed derivation for component/name."""
        if not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)+", name):
            raise ConfigError("Stream name must have component/name form, e.g. sensors/ble.")
        return int(derive_child_seed(self.master_seed, name))

    def generator(self, name: str) -> np.random.Generator:
        """Create a fresh stream; repeated names restart, so retain it in the component."""
        return np.random.Generator(np.random.PCG64(self.seed(name)))
