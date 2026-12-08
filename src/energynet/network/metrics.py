"""Network-level energy-state distribution metrics (Eqs. 24-29)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Sequence

import numpy as np

from .physics import V_CAP_MAX, V_CAP_MIN

ENERGY_BINS: tuple[str, ...] = ("Critical", "Low", "Operational", "Healthy", "Energy-rich")
BIN_LABELS_PAPER: tuple[str, ...] = (
    "Critical",
    "Constrained",
    "Operational",
    "Healthy",
    "Energy-rich",
)
BIN_CENTERS: np.ndarray = np.array([0.1, 0.3, 0.5, 0.7, 0.9], dtype=np.float64)
W1_MAX: float = 0.8


def js_fixed(x: float, digits: int) -> str:
    """JavaScript Number.prototype.toFixed semantics (round-half-up on exact double)."""
    if math.isnan(x):
        return "NaN"
    q = Decimal(1).scaleb(-digits)
    return str(Decimal(x).quantize(q, rounding=ROUND_HALF_UP))


def en_of(v_mean: float, v_std: float, v_min: float = V_CAP_MIN, v_max: float = V_CAP_MAX) -> float:
    """Time-averaged normalized energy e_n from (v_std^2 + v_mean^2) (runner enOf)."""
    if not (v_max > v_min):
        return 0.0
    m2 = v_std * v_std + v_mean * v_mean
    val = (m2 - v_min * v_min) / (v_max * v_max - v_min * v_min)
    return 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)


def bin_index(en: float) -> int:
    """Map e_n in [0, 1] to bin 0..4: min(4, floor(e_n / 0.2))."""
    return min(4, int(math.floor(en / 0.2)))


def bin_counts(en_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Count nodes in each of the 5 energy-state bins."""
    counts = np.zeros(5, dtype=np.int64)
    for en in en_values:
        counts[min(4, int(math.floor(float(en) / 0.2)))] += 1
    return counts


def wasserstein_1d(p0_pct: Sequence[float] | np.ndarray, p1_pct: Sequence[float] | np.ndarray) -> float:
    """1D Wasserstein-1 distance W1 between two 5-bin percentage distributions."""
    p0 = np.asarray(p0_pct, dtype=np.float64) / 100.0
    p1 = np.asarray(p1_pct, dtype=np.float64) / 100.0
    f0 = np.cumsum(p0)
    f1 = np.cumsum(p1)
    return float(np.sum(np.abs(f0[:-1] - f1[:-1]) * np.diff(BIN_CENTERS)))


@dataclass(frozen=True)
class DistributionMetrics:
    """Paper Section 5.2 metrics (Eqs. 24-29) in both exact-count and rounded-CSV variants."""

    # Exact from integer bin counts
    p_crit_noetx_pct: float
    p_crit_etx_pct: float
    r_or_pct: float  # NaN when p_crit_noetx_pct == 0
    r_or_display_pct: float  # 0.0 when NaN (matching MATLAB/Python plotting script)
    p_nc_noetx_pct: float  # exact 100 - P_C
    p_nc_etx_pct: float  # exact 100 - P_C
    i_nc_pct: float  # exact relative non-critical increase
    w1_raw: float
    w1_pct: float

    # Computed from one-decimal rounded bin percentages (matching network_level_energy.py)
    r_or_script_pct: float
    p_nc_noetx_script_pct: float
    p_nc_etx_script_pct: float
    i_nc_script_pct: float
    w1_script_raw: float
    w1_script_pct: float


def compute_distribution_metrics(
    counts_noetx: Sequence[int] | np.ndarray,
    counts_etx: Sequence[int] | np.ndarray,
) -> DistributionMetrics:
    """Compute R_OR, P_NC, I_NC, W1, W1% from 5-bin counts (exact + 1-dp script variant)."""
    c0 = np.asarray(counts_noetx, dtype=np.float64)
    c1 = np.asarray(counts_etx, dtype=np.float64)
    total = float(np.sum(c0))
    if total <= 0.0 or float(np.sum(c1)) != total:
        raise ValueError(f"Invalid bin counts: {c0} vs {c1}")

    p0 = 100.0 * c0 / total
    p1 = 100.0 * c1 / total

    r_or = 100.0 * (p0[0] - p1[0]) / p0[0] if p0[0] > 0.0 else float("nan")
    r_or_disp = 0.0 if math.isnan(r_or) else r_or
    nc0 = 100.0 - float(p0[0])
    nc1 = 100.0 - float(p1[0])
    i_nc = 100.0 * (nc1 - nc0) / nc0 if nc0 > 0.0 else float("nan")
    w1 = wasserstein_1d(p0, p1)
    w1_pct = 100.0 * w1 / W1_MAX

    # One-decimal rounded percentages matching wide_csv / network_level_energy.py
    p0_r = np.array([float(f"{x:.1f}") for x in p0], dtype=np.float64)
    p1_r = np.array([float(f"{x:.1f}") for x in p1], dtype=np.float64)
    r_or_s = 100.0 * (p0_r[0] - p1_r[0]) / p0_r[0] if p0_r[0] > 0.0 else float("nan")
    nc0_s = float(np.sum(p0_r[1:5]))
    nc1_s = float(np.sum(p1_r[1:5]))
    i_nc_s = 100.0 * (nc1_s - nc0_s) / nc0_s if nc0_s > 0.0 else float("nan")
    w1_s = wasserstein_1d(p0_r, p1_r)
    w1_s_pct = 100.0 * w1_s / W1_MAX

    return DistributionMetrics(
        p_crit_noetx_pct=float(p0[0]),
        p_crit_etx_pct=float(p1[0]),
        r_or_pct=float(r_or),
        r_or_display_pct=float(r_or_disp),
        p_nc_noetx_pct=float(nc0),
        p_nc_etx_pct=float(nc1),
        i_nc_pct=float(i_nc),
        w1_raw=float(w1),
        w1_pct=float(w1_pct),
        r_or_script_pct=float(r_or_s),
        p_nc_noetx_script_pct=float(nc0_s),
        p_nc_etx_script_pct=float(nc1_s),
        i_nc_script_pct=float(i_nc_s),
        w1_script_raw=float(w1_s),
        w1_script_pct=float(w1_s_pct),
    )
