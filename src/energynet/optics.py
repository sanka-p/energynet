"""Lambertian OAP illumination, PSN placement bisection, and ETX optical link."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .params import NODE_Y_M, OAP_REF_FLUX_LM, OAP_Y_M

TWO_PI: float = 2.0 * math.pi


def lambertian_order(half_angle_deg: float) -> float:
    """Lambertian emission order m = ln(0.5) / ln(cos(phi_half)), clamped to [0.1, 200]."""
    c = math.cos(math.radians(half_angle_deg))
    if c <= 0.0:
        return 0.1
    m = math.log(0.5) / math.log(c)
    return min(200.0, max(0.1, m))


# Calibration constant anchored to 1000 lx at 2.0 m directly under a 12 W, 55 deg OAP.
CAL: float = 1000.0 / ((12.0 * (lambertian_order(55.0) + 1.0)) / TWO_PI / (2.0 * 2.0))


def oap_led_power_w(oap_flux_lm: float) -> float:
    """Effective OAP LED electrical power (W) for a given total luminous flux (lm)."""
    return (12.0 * oap_flux_lm) / OAP_REF_FLUX_LM


def illuminance_at(
    r_m: float | np.ndarray,
    oap_half_angle_deg: float,
    oap_flux_lm: float = 10500.0,
    *,
    oap_y: float = OAP_Y_M,
    node_y: float = NODE_Y_M,
    led_power_w: float | None = None,
) -> float | np.ndarray:
    """OAP illuminance (lx) on an upward-facing node at horizontal offset r_m."""
    p_led = oap_led_power_w(oap_flux_lm) if led_power_w is None else led_power_w
    dy = node_y - oap_y
    m = lambertian_order(oap_half_angle_deg)
    coeff = (CAL * p_led * (m + 1.0)) / TWO_PI

    if isinstance(r_m, np.ndarray):
        r = np.asarray(r_m, dtype=np.float64)
        d2 = r * r + dy * dy
        d = np.sqrt(d2)
        valid = d >= 1e-3
        cos_irr = np.where(valid, (oap_y - node_y) / np.where(valid, d, 1.0), 0.0)
        valid = valid & (cos_irr > 0.0)
        cos_safe = np.where(valid, cos_irr, 1.0)
        d2_safe = np.where(valid, d2, 1.0)
        return np.where(valid, coeff * np.power(cos_safe, m) * cos_safe / d2_safe, 0.0)

    r_f = float(r_m)
    d2 = r_f * r_f + dy * dy
    d = math.sqrt(d2)
    if d < 1e-3:
        return 0.0
    cos_irr = (oap_y - node_y) / d
    if cos_irr <= 0.0:
        return 0.0
    cos_inc = cos_irr
    return coeff * (cos_irr**m) * cos_inc / d2


@dataclass(frozen=True)
class OffsetSolveResult:
    """Result of solving for horizontal OAP offset r_m matching a target illuminance."""

    r: float
    illum: float
    converged: bool
    reason: str | None = None


def solve_offset_for_illum(
    oap_half_angle_deg: float,
    target_lx: float,
    oap_flux_lm: float = 10500.0,
    *,
    lo: float = 0.0,
    hi: float = 20.0,
    tol: float = 1.0,
    max_iter: int = 60,
    oap_y: float = OAP_Y_M,
    node_y: float = NODE_Y_M,
    led_power_w: float | None = None,
) -> OffsetSolveResult:
    """Bisect horizontal offset r in [lo, hi] so OAP illuminance equals target_lx within tol."""

    def f(r_val: float) -> float:
        return float(
            illuminance_at(
                r_val,
                oap_half_angle_deg,
                oap_flux_lm,
                oap_y=oap_y,
                node_y=node_y,
                led_power_w=led_power_w,
            )
        )

    f_lo = f(lo)
    f_hi = f(hi)
    if f_lo < target_lx:
        return OffsetSolveResult(
            r=lo,
            illum=f_lo,
            converged=False,
            reason="target exceeds on-axis illuminance",
        )
    if f_hi > target_lx:
        return OffsetSolveResult(
            r=hi,
            illum=f_hi,
            converged=False,
            reason="target not reached within search range",
        )

    a = lo
    b = hi
    for _ in range(max_iter):
        mid = (a + b) / 2.0
        fm = f(mid)
        if abs(fm - target_lx) < tol:
            return OffsetSolveResult(r=mid, illum=fm, converged=True)
        if fm > target_lx:
            a = mid
        else:
            b = mid

    r_final = (a + b) / 2.0
    return OffsetSolveResult(r=r_final, illum=f(r_final), converged=True)


def receiver_aperture_m2(
    face_factor: float,
    pv_area_cm2: float = 76.0,
    pv_modules: int = 3,
) -> float:
    """Effective ETX receiving aperture (m^2) for the flux-conservation cap."""
    pv_cell_area_cm2 = pv_area_cm2 / pv_modules
    cm2 = pv_modules * face_factor * pv_cell_area_cm2
    return cm2 / 1e4 if cm2 > 0.0 else 0.0


def etx_lux_at(
    distance_m: float | np.ndarray,
    beam_half_angle_deg: float,
    lumen: float = 2.39,
    *,
    coupling_eff: float = 1.0,
    aim_error_deg: float = 0.0,
    rx_aperture_m2: float = 0.0,
) -> float | np.ndarray:
    """ETX illuminance (lx) at distance_m (point form if rx_aperture_m2 <= 0, else aperture-averaged)."""
    m = lambertian_order(beam_half_angle_deg)
    misalign = 1.0
    if aim_error_deg > 0.0:
        cos_err = max(0.0, math.cos(math.radians(aim_error_deg)))
        misalign = (cos_err**m) * cos_err

    if isinstance(distance_m, np.ndarray):
        d = np.asarray(distance_m, dtype=np.float64)
        if not (rx_aperture_m2 > 0.0):
            d2 = np.maximum(0.01, d * d)
            return (misalign * coupling_eff * lumen * (m + 1.0)) / (TWO_PI * d2)
        a = math.sqrt(rx_aperture_m2 / math.pi)
        cos_theta = d / np.sqrt(d * d + a * a)
        captured = misalign * coupling_eff * lumen * (1.0 - np.power(cos_theta, m + 1.0))
        return captured / rx_aperture_m2

    d_f = float(distance_m)
    if not (rx_aperture_m2 > 0.0):
        d2 = max(0.01, d_f * d_f)
        return (misalign * coupling_eff * lumen * (m + 1.0)) / (TWO_PI * d2)
    a = math.sqrt(rx_aperture_m2 / math.pi)
    cos_theta = d_f / math.sqrt(d_f * d_f + a * a)
    captured = misalign * coupling_eff * lumen * (1.0 - (cos_theta ** (m + 1.0)))
    return captured / rx_aperture_m2


NODE_HALF_M: float = 0.0365


def oap_shaded(
    node_x: float,
    node_y: float,
    obstacle_x: float,
    obstacle_height_m: float | None,
    *,
    oap_x: float = 0.0,
    oap_y: float = OAP_Y_M,
    node_plane_y: float = NODE_Y_M,
) -> bool:
    """Return True if a vertical partition at obstacle_x shades the ray from OAP to (node_x, node_y)."""
    if obstacle_height_m is None or node_x <= obstacle_x:
        return False
    top_y = node_plane_y + obstacle_height_m
    if node_y >= top_y:
        return False
    t = (node_x - obstacle_x) / (node_x - oap_x)
    y_at = node_y + t * (oap_y - node_y)
    return y_at < top_y


def resolve_two_hop_lux(
    *,
    oap_half_angle_deg: float,
    beam_half_angle_deg: float,
    d_m: float,
    r_psn_m: float,
    relay_fraction: float,
    oap_flux_lm: float = 10500.0,
    etx_lumen: float = 2.39,
    ern_face: float = 1.0,
    ssn_face: float = 1.0,
    pv_area_cm2: float = 76.0,
    pv_modules: int = 3,
    obstacle_height_m: float | None = None,
    oap_y: float = OAP_Y_M,
    node_y: float = NODE_Y_M,
) -> tuple[float, float, float, float, float]:
    """Resolve (psn_lux, ern_lux, ssn_lux, hop1_etx_lux, hop2_etx_lux) for a two-hop chain.

    Mirrors etxPolicySim.js:buildChain (including obstacle shading and ERN elevation h + 0.0365 m).
    """
    x_psn = r_psn_m
    x_ern = r_psn_m + relay_fraction * d_m
    x_ssn = r_psn_m + d_m
    y_psn = node_y
    y_ssn = node_y
    y_ern = node_y + obstacle_height_m + NODE_HALF_M if obstacle_height_m is not None else node_y

    psn_lux = (
        0.0
        if oap_shaded(x_psn, y_psn, x_ern, obstacle_height_m, oap_y=oap_y, node_plane_y=node_y)
        else float(illuminance_at(x_psn, oap_half_angle_deg, oap_flux_lm, oap_y=oap_y, node_y=y_psn))
    )
    ern_lux = (
        0.0
        if oap_shaded(x_ern, y_ern, x_ern, obstacle_height_m, oap_y=oap_y, node_plane_y=node_y)
        else float(illuminance_at(x_ern, oap_half_angle_deg, oap_flux_lm, oap_y=oap_y, node_y=y_ern))
    )
    ssn_lux = (
        0.0
        if oap_shaded(x_ssn, y_ssn, x_ern, obstacle_height_m, oap_y=oap_y, node_plane_y=node_y)
        else float(illuminance_at(x_ssn, oap_half_angle_deg, oap_flux_lm, oap_y=oap_y, node_y=y_ssn))
    )

    d1 = math.hypot(x_ern - x_psn, y_ern - y_psn)
    d2 = math.hypot(x_ssn - x_ern, y_ssn - y_ern)
    ap_ern = receiver_aperture_m2(ern_face, pv_area_cm2, pv_modules)
    ap_ssn = receiver_aperture_m2(ssn_face, pv_area_cm2, pv_modules)
    hop1_lux = float(etx_lux_at(d1, beam_half_angle_deg, etx_lumen, rx_aperture_m2=ap_ern))
    hop2_lux = float(etx_lux_at(d2, beam_half_angle_deg, etx_lumen, rx_aperture_m2=ap_ssn))
    return psn_lux, ern_lux, ssn_lux, hop1_lux, hop2_lux

