"""Deterministic seed tree (simulation_architecture.md section 5).

One master seed per run spawns named child streams (trajectory noise,
per-sensor noise, dropout Bernoulli draws, PF resampling, detector stochastic
parts). Children are derived by hashing ``master_seed || stream_name`` so that
adding a new stream never perturbs existing streams across code versions.
"""

from __future__ import annotations

import hashlib
import random

_SEED_BITS = 63  # keep child seeds in a portable positive-int range


def derive_child_seed(master_seed: int, stream_name: str) -> int:
    """Derive a stable child seed for a named stream from the master seed.

    Deterministic across platforms and Python versions (sha256-based, not
    ``hash()``). Same (master_seed, stream_name) always yields the same child.
    """
    if not stream_name:
        raise ValueError("stream_name must be non-empty")
    payload = f"{master_seed}::{stream_name}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % (1 << _SEED_BITS)


def make_stream_rng(master_seed: int, stream_name: str) -> random.Random:
    """Return a stdlib RNG seeded from the named child stream."""
    return random.Random(derive_child_seed(master_seed, stream_name))
