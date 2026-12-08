"""Derived burst timing, admission policies A/B/C, and PoC closed-form equations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .params import (
    REC_MAX_S,
    REC_MIN_S,
    T_BURST_MIN_S,
    T_DATA_NET_REC_S,
    T_DATA_NET_S,
    T_ENERGY_NET_REC_S,
    T_ENERGY_NET_S,
    T_INT_S,
)
from .storage import energy_soc, usable_energy_window, voltage_at_energy_state


@dataclass(frozen=True)
class AdmissionResult:
    """Result of an admission check for a candidate ETX burst."""

    admit: bool
    aggressive: bool
    starved: bool


def clamp_n(n: float) -> int:
    """Clamp ETX repetition count N to [0, 12] (cycle.js:clampN)."""
    return max(0, min(12, int(math.floor(n + 0.5))))


def reserve_voltage(
    policy: str,
    theta_res: float,
    theta_crit: float,
    receiver_en: float,
    *,
    v_min: float = 3.2,
    v_max: float = 4.5,
) -> float:
    """Reserve voltage floor demanded by sharing policy A, B, or C."""
    if policy == "A":
        return v_min
    if policy == "B":
        return float(voltage_at_energy_state(theta_res, v_min=v_min, v_max=v_max))
    # Policy C: criticality-aware
    if receiver_en <= theta_crit:
        return v_min
    return float(voltage_at_energy_state(theta_res, v_min=v_min, v_max=v_max))


def net_burst_drain_w(
    ambient_harvest_w: float,
    standby_w: float,
    static_loss_w: float,
    p_etx_w: float,
) -> float:
    """Net capacitor drain power (W) while transmitting an ETX burst."""
    p_own = standby_w + static_loss_w
    return max(0.0, p_etx_w + p_own - ambient_harvest_w)


def idle_surplus_w(
    ambient_harvest_w: float,
    deep_sleep_w: float,
    static_loss_w: float,
    rx_in_w: float = 0.0,
) -> float:
    """Surplus power (W) accumulated while idle between bursts."""
    return ambient_harvest_w - deep_sleep_w - static_loss_w + rx_in_w


def derived_burst_s(
    vcap: float,
    v_reserve: float,
    net_drain_w: float,
    *,
    c_f: float = 0.4,
    t_max: float = math.inf,
    t_int: float = T_INT_S,
    t_burst_min: float = T_BURST_MIN_S,
) -> float:
    """Duration (s) a donor can transmit before hitting v_reserve (0 if < t_burst_min)."""
    de = float(usable_energy_window(vcap, v_reserve, c_f=c_f))
    t = de / net_drain_w if net_drain_w > 1e-9 else math.inf
    ceiling = min(t_max, t_int)
    if not math.isfinite(t):
        return ceiling
    return 0.0 if t < t_burst_min else min(t, ceiling)


def retry_burst_s(
    net_drain_w: float,
    *,
    v_max: float = 4.5,
    v_min: float = 3.2,
    c_f: float = 0.4,
    t_max: float = math.inf,
    t_int: float = T_INT_S,
    t_burst_min: float = T_BURST_MIN_S,
) -> float:
    """Reference burst duration (s) from Vmax to Vmin, floored at t_burst_min."""
    b = derived_burst_s(
        v_max,
        v_min,
        net_drain_w,
        c_f=c_f,
        t_max=t_max,
        t_int=t_int,
        t_burst_min=t_burst_min,
    )
    return max(t_burst_min, b)


def derived_recovery_s(
    net_drain_w: float,
    burst_s: float,
    idle_surplus_val_w: float,
    *,
    rec_min: float = REC_MIN_S,
    rec_max: float = REC_MAX_S,
) -> float:
    """Recovery time (s) needed to replenish the net energy spent by a burst."""
    spent_j = net_drain_w * burst_s
    t = spent_j / idle_surplus_val_w if idle_surplus_val_w > 1e-9 else math.inf
    if not math.isfinite(t):
        return rec_max
    return max(rec_min, min(rec_max, t))


def funded_burst_allowance(
    net_drain_w: float,
    retry_burst_val_s: float,
    idle_surplus_val_w: float,
    *,
    t_int: float = T_INT_S,
) -> float:
    """Fractional per-interval burst allowance funded by idle surplus."""
    if idle_surplus_val_w <= 0.0:
        return 0.0
    e_burst = net_drain_w * retry_burst_val_s
    return (idle_surplus_val_w * t_int) / e_burst if e_burst > 0.0 else 0.0


def admission_decision(
    vcap: float,
    locked: bool,
    ambient_harvest_w: float,
    standby_w: float,
    static_loss_w: float,
    p_etx_w: float,
    receiver_en: float,
    policy: str,
    theta_res: float,
    theta_crit: float,
    hop_dur_s: float,
    *,
    c_f: float = 0.4,
    v_min: float = 3.2,
    v_max: float = 4.5,
) -> AdmissionResult:
    """Evaluate admission policy A, B, or C for a probe burst of duration hop_dur_s."""
    if locked or vcap <= v_min:
        return AdmissionResult(admit=False, aggressive=False, starved=True)

    p_local = standby_w + static_loss_w
    p_net = ambient_harvest_w - p_local - p_etx_w
    e_now = 0.5 * c_f * vcap * vcap
    e_max = 0.5 * c_f * v_max * v_max
    e_post = max(0.0, min(e_max, e_now + p_net * hop_dur_s))
    v_post = math.sqrt((2.0 * e_post) / c_f)
    en_post = float(energy_soc(v_post, v_min=v_min, v_max=v_max))

    if policy == "A":
        return AdmissionResult(admit=(en_post >= 0.0), aggressive=False, starved=False)
    if policy == "B":
        return AdmissionResult(admit=(en_post >= theta_res), aggressive=False, starved=False)
    # Policy C
    if en_post >= theta_res:
        return AdmissionResult(admit=True, aggressive=False, starved=False)
    if receiver_en <= theta_crit:
        return AdmissionResult(admit=(en_post >= 0.0), aggressive=True, starved=False)
    return AdmissionResult(admit=False, aggressive=False, starved=False)


# ---------------------------------------------------------------------------
# PoC paper closed-form equations (Perera et al. 2026)
# ---------------------------------------------------------------------------


def duty_cycle(
    n_etx: float,
    t_int: float = T_INT_S,
    t_energy_net: float = T_ENERGY_NET_S,
    t_energy_net_rec: float = T_ENERGY_NET_REC_S,
    *,
    overhead: Literal["data_net_rec", "sense"] = "data_net_rec",
    t_data_net_rec: float = T_DATA_NET_REC_S,
    t_sense: float = T_DATA_NET_S,
) -> float:
    """PoC duty cycle r(N), clamped to [0, 1].

    Two variants exist because the PoC paper's printed Eq. 5 and plotted Fig. 9c disagree:
    - overhead="data_net_rec" (literal Eq. 5, store.js:dutyCycle): subtracts t_DataNetRec = 40 s.
    - overhead="sense" (Fig. 9c curve): subtracts t_Sense = 9.53 s.
    """
    if overhead == "data_net_rec":
        t_head = t_data_net_rec
    elif overhead == "sense":
        t_head = t_sense
    else:
        raise ValueError(f"Unknown overhead mode: {overhead!r}")
    r = 1.0 - t_head / t_int - n_etx * ((t_energy_net_rec + t_energy_net) / t_int)
    return max(0.0, min(1.0, r))


def t_energy_net(
    p_etx_w: float,
    standby_w: float,
    harvest_w: float,
    *,
    v_from: float = 4.5,
    v_to: float = 3.2,
    c_f: float = 0.4,
) -> float:
    """PoC Eq. 6: ETX discharge time T_EnergyNet = 0.5*C*(V_from^2 - V_to^2) / (P_EnergyNet - P_harv)."""
    de = float(usable_energy_window(v_from, v_to, c_f=c_f))
    denom = (standby_w + p_etx_w) - harvest_w
    return de / denom if denom > 1e-9 else math.inf


def t_energy_net_rec(
    harvest_w: float,
    p_sleep_w: float,
    *,
    energy_j: float | None = None,
    v_from: float = 4.5,
    v_to: float = 3.2,
    c_f: float = 0.4,
) -> float:
    """PoC Eq. 7: ETX recovery time T_EnergyNetRec = dE / (P_harv - P_sleep)."""
    de = (
        float(usable_energy_window(v_from, v_to, c_f=c_f))
        if energy_j is None
        else max(0.0, float(energy_j))
    )
    denom = harvest_w - p_sleep_w
    return de / denom if denom > 1e-9 else math.inf
