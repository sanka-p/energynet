"""Supercapacitor storage, voltage-dependent leakage, Euler integration, and UVLO."""

from __future__ import annotations

import math

import numpy as np

from .params import DEFAULT_NODE_MODEL, NodeModel


def stored_energy(vcap: float | np.ndarray, c_f: float = 0.4) -> float | np.ndarray:
    """Stored supercapacitor energy 0.5 * C * V^2 (J)."""
    return 0.5 * c_f * vcap * vcap


def usable_energy_window(
    v_from: float | np.ndarray,
    v_to: float | np.ndarray,
    c_f: float = 0.4,
) -> float | np.ndarray:
    """Usable energy 0.5 * C * (v_from^2 - v_to^2) clamped at >= 0 (J)."""
    de = 0.5 * c_f * (v_from * v_from - v_to * v_to)
    if isinstance(de, np.ndarray):
        return np.maximum(0.0, de)
    return max(0.0, float(de))


def energy_soc(
    vcap: float | np.ndarray,
    v_min: float = 3.2,
    v_max: float = 4.5,
) -> float | np.ndarray:
    """Normalized energy state e_n = (V^2 - Vmin^2) / (Vmax^2 - Vmin^2), clamped to [0, 1]."""
    span = v_max * v_max - v_min * v_min
    if span <= 0.0:
        return np.zeros_like(vcap, dtype=np.float64) if isinstance(vcap, np.ndarray) else 0.0
    en = (vcap * vcap - v_min * v_min) / span
    if isinstance(en, np.ndarray):
        return np.clip(en, 0.0, 1.0)
    return max(0.0, min(1.0, float(en)))


def voltage_at_energy_state(
    theta: float | np.ndarray,
    v_min: float = 3.2,
    v_max: float = 4.5,
) -> float | np.ndarray:
    """Inverse of energy_soc: capacitor voltage (V) corresponding to normalized state theta."""
    v2 = v_min * v_min + theta * (v_max * v_max - v_min * v_min)
    if isinstance(v2, np.ndarray):
        return np.sqrt(v2)
    return math.sqrt(float(v2))


def excess_leak_decay(
    age_h: float | np.ndarray | None,
    hold_h: float = 60.0,
    tau_h: float = 74.0,
) -> float | np.ndarray:
    """Pre-settled excess leakage decay factor delta(t): 1 for t <= hold_h, exp(-(t-hold)/tau) after."""
    if age_h is None or not (tau_h > 0.0):
        return 1.0
    if isinstance(age_h, np.ndarray):
        age = np.asarray(age_h, dtype=np.float64)
        return np.where(age <= hold_h, 1.0, np.exp(-(age - hold_h) / tau_h))
    age_f = float(age_h)
    if age_f <= hold_h:
        return 1.0
    return math.exp(-(age_f - hold_h) / tau_h)


def leakage_power(
    vcap: float | np.ndarray,
    age_h: float | np.ndarray | None = None,
    model: NodeModel = DEFAULT_NODE_MODEL,
) -> float | np.ndarray:
    """Static leakage + IC quiescent power (W) at capacitor voltage vcap and age age_h (hours)."""
    decay = excess_leak_decay(age_h, model.cap_excess_hold_h, model.cap_excess_tau_h)
    n = model.cap_leak_exp
    if isinstance(vcap, np.ndarray):
        v = np.asarray(vcap, dtype=np.float64)
        pos = v > 0.0
        v_safe = np.where(pos, v, 0.0)
        i_leak = (
            model.cap_leak_iref_a * np.power(v_safe / model.cap_leak_vref, n)
            + model.cap_excess_leak_a * decay * np.power(v_safe / model.v_cap_max, n)
            + model.ic_quiescent_a
        )
        return np.where(pos, v_safe * i_leak, 0.0)
    v_f = float(vcap)
    if not (v_f > 0.0):
        return 0.0
    i_leak = (
        model.cap_leak_iref_a * ((v_f / model.cap_leak_vref) ** n)
        + model.cap_excess_leak_a * float(decay) * ((v_f / model.v_cap_max) ** n)
        + model.ic_quiescent_a
    )
    return v_f * i_leak


def integrate_capacitor(
    vcap: float | np.ndarray,
    p_in: float | np.ndarray,
    p_local: float | np.ndarray,
    p_etx_tx: float | np.ndarray,
    p_etx_rx: float | np.ndarray,
    p_leak: float | np.ndarray,
    dt: float,
    *,
    c_f: float = 0.4,
    v_max: float = 4.5,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Forward Euler integration in the energy domain, clamped to [0, E_max]."""
    p_net = p_in - p_local - p_etx_tx + p_etx_rx - p_leak
    e_max = 0.5 * c_f * v_max * v_max
    energy = 0.5 * c_f * vcap * vcap + p_net * dt
    if isinstance(energy, np.ndarray):
        e_wasted = np.maximum(0.0, energy - e_max)
        energy_clamped = np.clip(energy, 0.0, e_max)
        v_next = np.sqrt((2.0 * energy_clamped) / c_f)
        return v_next, e_wasted
    e_wasted_f = max(0.0, float(energy) - e_max)
    energy_clamped_f = max(0.0, min(e_max, float(energy)))
    v_next_f = math.sqrt((2.0 * energy_clamped_f) / c_f)
    return v_next_f, e_wasted_f


def update_lockout(
    vcap: float | np.ndarray,
    locked: bool | np.ndarray,
    *,
    v_min: float = 3.2,
    v_max: float = 4.5,
    v_restart_delta_v: float = 0.2,
) -> bool | np.ndarray:
    """Under-voltage lockout latch with hysteresis: lock at V <= Vmin, unlock at V >= Vmin + delta."""
    restart = min(v_max, v_min + v_restart_delta_v)
    if isinstance(vcap, np.ndarray) or isinstance(locked, np.ndarray):
        v = np.asarray(vcap, dtype=np.float64)
        lk = np.asarray(locked, dtype=bool)
        return np.where(v <= v_min, True, np.where(lk & (v >= restart), False, lk))
    v_f = float(vcap)
    lk_b = bool(locked)
    if v_f <= v_min:
        return True
    if lk_b and v_f >= restart:
        return False
    return lk_b
