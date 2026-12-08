"""Cumulative simulation metrics, energy gain, ETX utilization, and settled-state test."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import ETX_USED_FLOOR_J, GAIN_BASELINE_FLOOR_FRAC


@dataclass(frozen=True)
class NodeSummary:
    """Cumulative per-node metrics matching metrics.js:MetricsRecorder.summaryFor."""

    duration: float
    e_harvested: float
    e_local: float
    e_etx_sent: float
    e_etx_received: float
    e_wasted: float
    e_utilized: float
    e_accumulated: float
    outage_count: int
    outage_time: float
    outage_pct: float
    first_outage_t: float | None
    data_slots: int
    data_missed: int
    etx_bursts: int
    v_mean: float
    v_std: float
    v_lo: float
    v_hi: float
    avg_illum: float
    avg_illum_eff: float
    illum_gain_pct: float

    @property
    def data_succeeded(self) -> int:
        return self.data_slots - self.data_missed


@dataclass(frozen=True)
class ScalarRunResult:
    """Result returned by the scalar reference engine."""

    ssn: NodeSummary
    donors: tuple[NodeSummary, ...]
    series_t: np.ndarray
    series_v_ssn: np.ndarray
    series_v_donors: np.ndarray  # shape (K, n_samples)
    ern: NodeSummary | None = None
    series_v_ern: np.ndarray | None = None


@dataclass(frozen=True)
class RunSummary:
    """Vectorized per-lane summary arrays returned by the batch engine."""

    duration: np.ndarray
    # SSN metrics (shape: (n_lanes,))
    e_harvested: np.ndarray
    e_local: np.ndarray
    e_etx_received: np.ndarray
    e_wasted: np.ndarray
    e_utilized: np.ndarray
    e_accumulated: np.ndarray
    outage_count: np.ndarray
    outage_time: np.ndarray
    outage_pct: np.ndarray
    first_outage_t: np.ndarray  # NaN when no outage occurred
    data_slots: np.ndarray
    data_missed: np.ndarray
    v_mean: np.ndarray
    v_std: np.ndarray
    v_lo: np.ndarray
    v_hi: np.ndarray
    avg_illum: np.ndarray
    avg_illum_eff: np.ndarray
    illum_gain_pct: np.ndarray
    # Donor totals (shape: (n_lanes, K))
    donor_e_etx_sent: np.ndarray
    donor_e_harvested: np.ndarray
    donor_e_wasted: np.ndarray
    donor_outage_time: np.ndarray
    donor_etx_bursts: np.ndarray
    # Optional downsampled SSN voltage series: t shape (n_samples,), v shape (n_lanes, n_samples)
    series_t: np.ndarray | None = None
    series_v_ssn: np.ndarray | None = None
    # Optional ERN totals for two-hop chains (shape: (n_lanes,))
    ern_e_etx_sent: np.ndarray | None = None
    ern_e_etx_received: np.ndarray | None = None
    ern_e_harvested: np.ndarray | None = None
    ern_e_wasted: np.ndarray | None = None
    ern_outage_time: np.ndarray | None = None
    ern_avg_illum: np.ndarray | None = None

    @property
    def data_succeeded(self) -> np.ndarray:
        return self.data_slots - self.data_missed


def e_acc(e_harvested: float | np.ndarray, e_wasted: float | np.ndarray, e_etx_received: float | np.ndarray) -> float | np.ndarray:
    """E_acc = max(0, E_harv - E_wasted) + E_ETX,rx."""
    if isinstance(e_harvested, np.ndarray) or isinstance(e_wasted, np.ndarray) or isinstance(e_etx_received, np.ndarray):
        return np.maximum(0.0, np.asarray(e_harvested) - np.asarray(e_wasted)) + np.asarray(e_etx_received)
    return max(0.0, float(e_harvested) - float(e_wasted)) + float(e_etx_received)


def energy_gain(
    e_acc_etx: float | np.ndarray,
    e_acc_base: float | np.ndarray,
) -> float | np.ndarray:
    """Energy gain G_E = E_acc(ETX) / E_acc(no ETX); NaN where baseline <= 0."""
    if isinstance(e_acc_etx, np.ndarray) or isinstance(e_acc_base, np.ndarray):
        a = np.asarray(e_acc_etx, dtype=np.float64)
        b = np.asarray(e_acc_base, dtype=np.float64)
        return np.where(b > 0.0, a / np.where(b > 0.0, b, 1.0), np.nan)
    bf = float(e_acc_base)
    return float(e_acc_etx) / bf if bf > 0.0 else float("nan")


def gain_meaningful_mask(
    e_acc_base: np.ndarray,
    floor_frac: float = GAIN_BASELINE_FLOOR_FRAC,
) -> np.ndarray:
    """Mask indicating where baseline E_acc >= floor_frac * max(baseline) (sweepSingleHopL)."""
    arr = np.asarray(e_acc_base, dtype=np.float64)
    base_max = float(np.nanmax(arr)) if arr.size > 0 else 0.0
    base_max = max(0.0, base_max)
    return (arr >= floor_frac * base_max) & (arr > 0.0)


def etx_used_pct(
    e_acc_etx: float | np.ndarray,
    e_acc_base: float | np.ndarray,
    e_etx_received: float | np.ndarray,
    floor_j: float = ETX_USED_FLOOR_J,
) -> float | np.ndarray:
    """Percentage of delivered ETX energy actually banked: 100 * (E_acc^ETX - E_acc^noETX) / E_etx."""
    if (
        isinstance(e_acc_etx, np.ndarray)
        or isinstance(e_acc_base, np.ndarray)
        or isinstance(e_etx_received, np.ndarray)
    ):
        a = np.asarray(e_acc_etx, dtype=np.float64)
        b = np.asarray(e_acc_base, dtype=np.float64)
        r = np.asarray(e_etx_received, dtype=np.float64)
        valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(r) & (r >= floor_j)
        return np.where(valid, 100.0 * (a - b) / np.where(valid, r, 1.0), np.nan)
    rf = float(e_etx_received)
    if not (np.isfinite(e_acc_etx) and np.isfinite(e_acc_base) and np.isfinite(rf)) or rf < floor_j:
        return float("nan")
    return 100.0 * (float(e_acc_etx) - float(e_acc_base)) / rf


def is_settled(series_v: np.ndarray, settle_eps_v: float = 0.005) -> bool | np.ndarray:
    """Steady-state settled test matching etxPolicySim.js:findMaxSurvivableD.

    Splits the back half of the recorded voltage series into two equal windows
    and checks mean(late) >= mean(early) - settle_eps_v.
    Accepts 1D (n_samples,) or 2D (n_lanes, n_samples).
    """
    arr = np.asarray(series_v, dtype=np.float64)
    n = arr.shape[-1]
    if n < 8:
        if arr.ndim == 1:
            return True
        return np.ones(arr.shape[0], dtype=bool)
    half = n // 2
    quarter = (n - half) // 2
    early = np.mean(arr[..., half : half + quarter], axis=-1)
    late = np.mean(arr[..., half + quarter : n], axis=-1)
    res = late >= early - settle_eps_v
    return bool(res) if arr.ndim == 1 else res
