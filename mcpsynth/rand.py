"""Deterministic randomness shared bit-for-bit with the Rust engine (rust/core/src/engine.rs `hash_uniform`).

numpy's generators can't be reproduced in real time, so modulation randomness (note_random, sample & hold and
smooth random LFOs) comes from a splitmix64 hash of (seed, tag, a, b) instead.
"""
from __future__ import annotations

import numpy as np

M64 = (1 << 64) - 1
GLOBAL = M64  # `a` for things shared by all notes (free-running LFOs)
TAG_NOTE_RANDOM = 1
TAG_LFO = 16  # + LFO index


def _mix(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def hash_uniform(seed: int, tag: int, a: int, b) -> np.ndarray:
    """Uniform in [-1, 1). `b` may be an integer array (vectorized)."""
    h = _mix(np.array([seed & M64], dtype=np.uint64))
    h = _mix(h ^ np.uint64(tag & M64))
    h = _mix(h ^ np.uint64(a & M64))
    h = _mix(h ^ (np.asarray(b, dtype=np.int64).astype(np.uint64)))
    return (h >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53)) * 2.0 - 1.0
