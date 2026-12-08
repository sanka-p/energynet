"""Network-level physical model (feature/deployment_nrf branch variants).

Reuses Phase 1 formulas where identical and parametrises the branch-specific
differences documented in PLAN.md Section 11.1-11.2:
- OAP calibration: 1000 lx at 2.0 m directly beneath a 12 W, 55 deg OAP;
- Point-form ETX illuminance capped at (coupling_eff * lumen) / rx_aperture_m2
  on the 63.6 cm^2 basis (3 modules x 21.2 cm^2);
- PV low-light K scaled by pv_area_cm2 / 63.6;
- Constant 12 uA supercapacitor excess leakage with capLeakExp = 2 (no 60 h decay);
- Saturating V_PV(illum) role rule (PSN when V_PV > 3.0 V).
"""

from __future__ import annotations

import math

import numpy as np

from ..harvest import eh_efficiency
from ..optics import lambertian_order

TWO_PI: float = 2.0 * math.pi

# Branch physics constants (store.js NODE_HW_DEFAULTS / NODE_LIMITS)
BASE_PV_AREA_CM2: float = 63.6
PV_CELL_AREA_CM2: float = 21.2
PV_MODULES: int = 3
PV_LOW_LIGHT_K0: float = 0.52605
PV_LOW_LIGHT_EXP: float = 1.0744
ENCLOSURE_TRANS: float = 0.9
EH_ETA_INF: float = 0.863
EH_HALF_UW: float = 20.0

CAP_F: float = 0.400  # 400 mF
V_CAP_MIN: float = 3.2
V_CAP_MAX: float = 4.5
V_RESTART_DELTA_V: float = 0.2
CAP_LEAK_IREF_A: float = 1.0e-6
CAP_LEAK_VREF: float = 5.0
CAP_LEAK_EXP: float = 2.0
CAP_EXCESS_LEAK_A: float = 12.0e-6
IC_QUIESCENT_A: float = 0.96e-6

VPV_MAX: float = 4.5
VPV_PSN_THRESHOLD: float = 3.0
DIRECT_LINK_LX: float = 200.0

# ATmega328P MCU profile (store.js NODE_HW_PROFILES.atmega328p)
ATMEGA_STANDBY_W: float = 0.78e-3
ATMEGA_DEEP_SLEEP_W: float = 0.10e-3
ATMEGA_DATA_UPLINK_W: float = 7.77e-3
ATMEGA_INTERNODE_W: float = 7.56e-3

# Timing (store.js MODEL / ETX_CONFIG_DEFAULTS in dynamic mode)
T_INT_S: float = 3600.0
T_DATA_NET_S: float = 9.53
T_DATA_NET_REC_S: float = 40.0
T_ENERGY_NET_MAX_S: float = 160.0
T_ENERGY_NET_REC_S: float = 426.0
N_ETX_DEFAULT: int = 6
ETX_ELEC_POWER_W: float = 17.48e-3
ETX_LED_LUMEN: float = 7.5
ETX_COUPLING_EFF: float = 1.0
ETX_START_V: float = 4.0
ETX_STOP_V: float = 3.3
ETX_NEED_V: float = 4.5
STEP_S: float = 2.0

# OAP calibration constant so 12 W, 55 deg at 2.0 m reads 1000 lx (physics.js CAL)
_M_REF: float = lambertian_order(55.0)
OAP_CAL: float = 1000.0 / ((12.0 * (_M_REF + 1.0)) / TWO_PI / 4.0)


def illuminance_at_3d(
    nx: float,
    ny: float,
    nz: float,
    ox: float,
    oy: float,
    oz: float,
    led_power_w: float,
    beam_angle_deg: float,
) -> float:
    """Lambertian illuminance (lux) at (nx, ny, nz) from downward-facing OAP."""
    dx = nx - ox
    dy = ny - oy
    dz = nz - oz
    d2 = dx * dx + dy * dy + dz * dz
    d = math.sqrt(d2)
    if d < 1e-3:
        return 0.0
    cos_irr = (oy - ny) / d
    if cos_irr <= 0.0:
        return 0.0
    m = lambertian_order(beam_angle_deg)
    return (OAP_CAL * led_power_w * (m + 1.0)) / TWO_PI * (cos_irr**m) * cos_irr / d2


def ambient_illum_3d(
    nx: float,
    ny: float,
    nz: float,
    oaps: list[tuple[float, float, float, float, float]],
) -> float:
    """Sum illuminance from all OAPs (x, y, z, led_power_w, beam_angle_deg)."""
    total = 0.0
    for ox, oy, oz, pw, beam in oaps:
        total += illuminance_at_3d(nx, ny, nz, ox, oy, oz, pw, beam)
    return total


def vpv_from_illum(illum: float) -> float:
    """Saturating PV terminal voltage from illuminance (physics.js vpvFromIllum)."""
    v = (4.2 * illum) / (illum + 92.0)
    return VPV_MAX if v > VPV_MAX else v


def role_from_vpv(vpv: float) -> str:
    """Derive PSN/SSN role from V_PV > 3.0 V."""
    return "psn" if vpv > VPV_PSN_THRESHOLD else "ssn"


def receiver_aperture_m2_net(
    pv_face_factor: float,
    pv_modules: int = PV_MODULES,
    pv_cell_area_cm2: float = PV_CELL_AREA_CM2,
) -> float:
    """Effective receiving aperture in m^2 on the 63.6 cm^2 basis."""
    cm2 = pv_modules * pv_face_factor * pv_cell_area_cm2
    return cm2 / 1e4 if cm2 > 0.0 else 0.0


def etx_lux_at_3d(
    tx_xyz: tuple[float, float, float],
    rx_xyz: tuple[float, float, float],
    *,
    lumen: float = ETX_LED_LUMEN,
    half_angle_deg: float = 5.0,
    coupling_eff: float = ETX_COUPLING_EFF,
    aim_error_deg: float = 0.0,
    rx_aperture_m2: float = 0.0,
) -> float:
    """Point-form Lambertian ETX lux capped at (coupling_eff * lumen) / rx_aperture_m2."""
    dx = rx_xyz[0] - tx_xyz[0]
    dy = rx_xyz[1] - tx_xyz[1]
    dz = rx_xyz[2] - tx_xyz[2]
    d2 = max(0.01, dx * dx + dy * dy + dz * dz)
    m = lambertian_order(half_angle_deg)
    misalign = 1.0
    if aim_error_deg > 0.0:
        cos_err = max(0.0, math.cos(math.radians(aim_error_deg)))
        misalign = (cos_err**m) * cos_err
    lux = (misalign * coupling_eff * lumen * (m + 1.0)) / (TWO_PI * d2)
    if rx_aperture_m2 > 0.0:
        lux_cap = (coupling_eff * lumen) / rx_aperture_m2
        if lux > lux_cap:
            return lux_cap
    return lux


def pv_power_at_lux_net(
    lux: float | np.ndarray,
    pv_face_factor: float | np.ndarray,
    pv_low_light_k: float | np.ndarray,
    *,
    pv_modules: int = PV_MODULES,
    enclosure_trans: float = ENCLOSURE_TRANS,
    pv_low_light_exp: float = PV_LOW_LIGHT_EXP,
) -> float | np.ndarray:
    """Whole-node PV output (W) for the branch model."""
    if isinstance(lux, np.ndarray) or isinstance(pv_face_factor, np.ndarray):
        lx = np.asarray(lux, dtype=np.float64)
        mod_w = np.where(lx > 0.0, pv_low_light_k * np.power(np.maximum(lx, 0.0), pv_low_light_exp) * 1e-6, 0.0)
        return pv_modules * pv_face_factor * enclosure_trans * mod_w
    if not (lux > 0.0):
        return 0.0
    mod_w = float(pv_low_light_k) * (float(lux) ** pv_low_light_exp) * 1e-6
    return pv_modules * float(pv_face_factor) * enclosure_trans * mod_w


def harvest_power_net(
    lux: float | np.ndarray,
    pv_face_factor: float | np.ndarray,
    pv_low_light_k: float | np.ndarray,
) -> float | np.ndarray:
    """Electrical power reaching supercapacitor (W) = eh_efficiency(p_pv) * p_pv."""
    p_pv = pv_power_at_lux_net(lux, pv_face_factor, pv_low_light_k)
    eta = eh_efficiency(p_pv)
    return eta * p_pv


def leakage_power_net(v: float | np.ndarray) -> float | np.ndarray:
    """Constant-excess-leakage static drain (W), capLeakExp = 2, no ageing."""
    if isinstance(v, np.ndarray):
        pos = v > 0.0
        vp = np.where(pos, v, 0.0)
        i = (
            CAP_LEAK_IREF_A * ((vp / CAP_LEAK_VREF) ** CAP_LEAK_EXP)
            + CAP_EXCESS_LEAK_A * ((vp / V_CAP_MAX) ** CAP_LEAK_EXP)
            + IC_QUIESCENT_A
        )
        return np.where(pos, vp * i, 0.0)
    if not (v > 0.0):
        return 0.0
    i = (
        CAP_LEAK_IREF_A * ((v / CAP_LEAK_VREF) ** CAP_LEAK_EXP)
        + CAP_EXCESS_LEAK_A * ((v / V_CAP_MAX) ** CAP_LEAK_EXP)
        + IC_QUIESCENT_A
    )
    return v * i


def normalized_energy(v: float | np.ndarray, v_min: float = V_CAP_MIN, v_max: float = V_CAP_MAX) -> float | np.ndarray:
    """e_n = clamp((V^2 - V_min^2) / (V_max^2 - V_min^2), 0, 1)."""
    den = v_max * v_max - v_min * v_min
    if isinstance(v, np.ndarray):
        if den <= 0.0:
            return np.zeros_like(v, dtype=np.float64)
        return np.clip((v * v - v_min * v_min) / den, 0.0, 1.0)
    if den <= 0.0:
        return 0.0
    en = (v * v - v_min * v_min) / den
    return 0.0 if en < 0.0 else (1.0 if en > 1.0 else en)


def threshold_voltage(theta: float, v_min: float = V_CAP_MIN, v_max: float = V_CAP_MAX) -> float:
    """V_theta = sqrt(V_min^2 + clamp(theta, 0, 1) * (V_max^2 - V_min^2))."""
    th = 0.0 if theta < 0.0 else (1.0 if theta > 1.0 else theta)
    return math.sqrt(v_min * v_min + th * (v_max * v_max - v_min * v_min))
