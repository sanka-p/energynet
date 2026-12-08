"""Nonlinear PV response (Epishine LEH3) and PMIC harvest-path efficiency (AEM10941)."""

from __future__ import annotations

import numpy as np

from .params import DEFAULT_NODE_MODEL, NodeModel


def pv_module_w(
    lux: float | np.ndarray,
    model: NodeModel = DEFAULT_NODE_MODEL,
) -> float | np.ndarray:
    """Single Epishine LEH3 PV module electrical output (W) at face illuminance (lx)."""
    if isinstance(lux, np.ndarray):
        lx = np.asarray(lux, dtype=np.float64)
        pos = lx > 0.0
        safe = np.where(pos, lx, 1.0)
        return np.where(
            pos,
            model.pv_low_light_k * np.power(safe, model.pv_low_light_exp) * 1e-6,
            0.0,
        )
    lx_f = float(lux)
    if not (lx_f > 0.0):
        return 0.0
    return model.pv_low_light_k * (lx_f**model.pv_low_light_exp) * 1e-6


def pv_power_at_lux(
    lux: float | np.ndarray,
    face_factor: float | np.ndarray = 1.0,
    model: NodeModel = DEFAULT_NODE_MODEL,
) -> float | np.ndarray:
    """Whole-node PV output (W) before PMIC conversion."""
    return model.pv_modules * face_factor * model.enclosure_trans * pv_module_w(lux, model)


def eh_efficiency(
    p_pv_w: float | np.ndarray,
    model: NodeModel = DEFAULT_NODE_MODEL,
) -> float | np.ndarray:
    """Power-dependent harvest-path efficiency eta_EH(P_PV)."""
    if isinstance(p_pv_w, np.ndarray):
        uw = np.maximum(0.0, np.asarray(p_pv_w, dtype=np.float64)) * 1e6
        return (model.eh_eta_inf * uw) / (uw + model.eh_half_uw)
    uw = max(0.0, float(p_pv_w)) * 1e6
    return (model.eh_eta_inf * uw) / (uw + model.eh_half_uw)


def harvest_power(
    lux: float | np.ndarray,
    face_factor: float | np.ndarray = 1.0,
    model: NodeModel = DEFAULT_NODE_MODEL,
) -> float | np.ndarray:
    """Electrical power (W) delivered into storage from a given face illuminance (lx)."""
    p_pv = pv_power_at_lux(lux, face_factor, model)
    return eh_efficiency(p_pv, model) * p_pv


def etx_harvest_increment(
    ambient_lux: float | np.ndarray,
    etx_lux: float | np.ndarray,
    face_factor: float | np.ndarray = 1.0,
    model: NodeModel = DEFAULT_NODE_MODEL,
) -> float | np.ndarray:
    """Incremental harvested power (W) attributable to ETX light added onto ambient light."""
    p_amb = harvest_power(ambient_lux, face_factor, model)
    if isinstance(ambient_lux, np.ndarray) or isinstance(etx_lux, np.ndarray):
        etx_arr = np.asarray(etx_lux, dtype=np.float64)
        amb_arr = np.asarray(ambient_lux, dtype=np.float64)
        has_etx = etx_arr > 0.0
        p_tot = harvest_power(amb_arr + np.where(has_etx, etx_arr, 0.0), face_factor, model)
        return np.where(has_etx, p_tot - p_amb, 0.0)
    if float(etx_lux) > 0.0:
        return float(harvest_power(float(ambient_lux) + float(etx_lux), face_factor, model)) - float(p_amb)
    return 0.0
