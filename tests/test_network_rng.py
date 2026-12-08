"""Exact parity tests for Phase 3 mulberry32 PRNG against Node.js vectors."""

from __future__ import annotations

import json
from pathlib import Path

from energynet.network.rng import mulberry32

VECTORS_PATH = Path(__file__).resolve().parent / "data" / "oracle" / "network_rng_vectors.json"


def test_mulberry32_exact_against_node() -> None:
    data = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
    vectors = data["vectors"]
    assert len(vectors) >= 6
    for seed_str, expected in vectors.items():
        rnd = mulberry32(int(seed_str))
        actual = [rnd() for _ in range(len(expected))]
        assert actual == expected, f"mulberry32 mismatch for seed={seed_str}"
