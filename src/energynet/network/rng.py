"""Bit-exact mulberry32 PRNG and JS rounding helpers for Phase 3 network parity."""

from __future__ import annotations

import math
from typing import Callable


def mulberry32(seed: int) -> Callable[[], float]:
    """Return a PRNG callable matching the JS mulberry32 implementation bit-for-bit.

    JS source:
      function mul(s){let a=s>>>0;return()=>{a|=0;a=(a+0x6d2b79f5)|0;
        let t=Math.imul(a^(a>>>15),1|a);
        t=(t+Math.imul(t^(t>>>7),61|t))^t;
        return((t^(t>>>14))>>>0)/4294967296;};}
    """
    a = seed & 0xFFFFFFFF

    def _next() -> float:
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (1 | a)) & 0xFFFFFFFF
        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return _next


def js_round(x: float) -> int:
    """JavaScript Math.round(x) semantics (round half toward +infinity)."""
    return int(math.floor(x + 0.5))


def js_round2(x: float) -> float:
    """JavaScript Math.round(x * 100) / 100."""
    return math.floor(x * 100.0 + 0.5) / 100.0


def js_round3(x: float) -> float:
    """JavaScript Math.round(x * 1000) / 1000."""
    return math.floor(x * 1000.0 + 0.5) / 1000.0
