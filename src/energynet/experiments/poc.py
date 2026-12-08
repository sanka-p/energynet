"""PoC paper (Perera et al. 2026) experiment scenarios and diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..engine import BatchLaneSpec, run_batch
from ..harvest import harvest_power
from ..metrics import RunSummary
from ..optics import etx_lux_at
from ..params import ATMEGA328P_PROFILE, DEFAULT_NODE_MODEL, POC_PROTOTYPE, StudyConfig
from ..storage import integrate_capacitor, leakage_power, usable_energy_window

POC_PSN_LUX: float = 1000.0
POC_SSN_LUX: float = 150.0
POC_SSN_FACE: float = 0.394
POC_ETX_DISTANCE_M: float = 0.15
POC_ETX_BEAM_DEG: float = 15.0
POC_ETX_LUMEN: float = 2.39


def poc_etx_lux_per_donor(
    *,
    distance_m: float = POC_ETX_DISTANCE_M,
    beam_deg: float = POC_ETX_BEAM_DEG,
    lumen: float = POC_ETX_LUMEN,
    rx_aperture_m2: float = 0.0,
) -> float:
    """ETX illuminance (lx) per donor at the PoC SSN (default point form at 15 cm, 15 deg, 2.39 lm)."""
    return float(etx_lux_at(distance_m, beam_deg, lumen, rx_aperture_m2=rx_aperture_m2))


def run_poc_scenario(
    *,
    hours: float = 48.0,
    etx_enabled: bool = True,
    n_donors: int = 2,
    psn_lux: float = POC_PSN_LUX,
    ssn_lux: float = POC_SSN_LUX,
    ssn_face: float = POC_SSN_FACE,
    timing_mode: str = "derived",
    n_etx: int = 6,
    etx_distance_m: float = POC_ETX_DISTANCE_M,
    etx_beam_deg: float = POC_ETX_BEAM_DEG,
    rx_aperture_m2: float = 0.0,
    series_dt_override: float | None = None,
    config: StudyConfig = POC_PROTOTYPE,
) -> RunSummary:
    """Run the lux-specified PoC prototype network (K PSNs -> 1 shadowed SSN)."""
    etx_per_donor = poc_etx_lux_per_donor(
        distance_m=etx_distance_m,
        beam_deg=etx_beam_deg,
        lumen=config.etx_lumen,
        rx_aperture_m2=rx_aperture_m2,
    )
    donor_lux = np.full((1, n_donors), psn_lux, dtype=np.float64)
    etx_lux = np.full((1, n_donors), etx_per_donor, dtype=np.float64)
    return run_batch(
        BatchLaneSpec(
            donor_lux=donor_lux,
            ssn_lux=np.array([ssn_lux], dtype=np.float64),
            etx_lux=etx_lux,
            donor_face=1.0,
            ssn_face=ssn_face,
            donors_concurrent=True,
            etx_enabled=etx_enabled,
            policy="A",
            theta_res=0.0,
            theta_crit=config.theta_crit,
            timing_mode=timing_mode,
            n_etx=n_etx,
            t_burst_max_s=config.t_burst_max_s,
            p_etx_w=config.p_etx_w,
            hours=hours,
            step_s=config.step_s,
            series_dt_override=series_dt_override,
            record_series=True,
            profile=config.profile,
            node_model=config.node_model,
            quirks=config.quirks,
        )
    )


def sample_hourly_voltages(summary: RunSummary, hours_list: tuple[int, ...] | list[int]) -> np.ndarray:
    """Extract SSN voltage at integer hours from a RunSummary series (0 h returns initial 4.5 V or nearest)."""
    assert summary.series_t is not None and summary.series_v_ssn is not None
    t_arr = summary.series_t
    v_arr = summary.series_v_ssn[0]
    out = np.empty(len(hours_list), dtype=np.float64)
    for i, h in enumerate(hours_list):
        target_s = float(h) * 3600.0
        idx = int(np.argmin(np.abs(t_arr - target_s)))
        out[i] = float(v_arr[idx])
    return out


def count_transmissions_before_outage(
    *,
    hours: float = 12.0,
    ssn_lux: float = POC_SSN_LUX,
    ssn_face: float = POC_SSN_FACE,
    config: StudyConfig = POC_PROTOTYPE,
) -> tuple[int, float]:
    """Run no-ETX PoC SSN and return (successful phase-A count before first outage, first_outage_h)."""
    res = run_poc_scenario(
        hours=hours,
        etx_enabled=False,
        n_donors=1,
        ssn_lux=ssn_lux,
        ssn_face=ssn_face,
        series_dt_override=60.0,
        config=config,
    )
    first_out_s = float(res.first_outage_t[0])
    if math.isnan(first_out_s):
        return int(res.data_succeeded[0]), math.inf
    # Re-run strictly up to first_outage_t to count unlocked phase-A slots before outage
    res_before = run_poc_scenario(
        hours=first_out_s / 3600.0,
        etx_enabled=False,
        n_donors=1,
        ssn_lux=ssn_lux,
        ssn_face=ssn_face,
        series_dt_override=60.0,
        config=config,
    )
    return int(res_before.data_succeeded[0]), first_out_s / 3600.0


@dataclass(frozen=True)
class RechargeResult:
    """Recharge experiment result over the 3.3 -> 4.0 V (1.022 J) window."""

    ssn_lux: np.ndarray
    window_j: float
    t_vl_only_s: np.ndarray
    t_with_etx_s: np.ndarray
    rate_vl_only_uw: np.ndarray
    rate_with_etx_uw: np.ndarray
    improvement_pct: np.ndarray


def recharge_experiment(
    ssn_lux_values: tuple[float, ...] = (150.0, 250.0, 350.0),
    *,
    v_start: float = 3.3,
    v_target: float = 4.0,
    ssn_face: float = POC_SSN_FACE,
    etx_distance_m: float = 0.20,
    etx_beam_deg: float = POC_ETX_BEAM_DEG,
    etx_duty_frac: float = (6.0 * 40.0) / 3600.0,
    n_donors: int = 1,
    include_sleep_load: bool = True,
    step_s: float = 2.0,
    max_hours: float = 24.0,
) -> RechargeResult:
    """Simulate SSN recharge from v_start to v_target (PoC Fig. 10a/b setup).

    With ETX enabled, the donor delivers fixed-timing bursts (duty fraction = N * 40 s / 3600 s)
    at etx_distance_m. Returns recharge times, net charging rates (window_j / t), and % improvement.
    """
    model = DEFAULT_NODE_MODEL
    c_f = model.capacitance_f
    window_j = float(usable_energy_window(v_target, v_start, c_f=c_f))
    sleep_w = (ATMEGA328P_PROFILE.deep_sleep_mw / 1000.0) if include_sleep_load else 0.0
    etx_lx = n_donors * poc_etx_lux_per_donor(
        distance_m=etx_distance_m,
        beam_deg=etx_beam_deg,
        rx_aperture_m2=0.0,
    )

    def _sim_one(amb_lx: float, with_etx: bool) -> float:
        p_amb = float(harvest_power(amb_lx, ssn_face, model))
        p_etx_avg = (
            etx_duty_frac * (float(harvest_power(amb_lx + etx_lx, ssn_face, model)) - p_amb)
            if with_etx
            else 0.0
        )
        v = v_start
        t = 0.0
        max_s = max_hours * 3600.0
        while v < v_target and t < max_s:
            p_leak = float(leakage_power(v, t / 3600.0, model))
            v, _ = integrate_capacitor(
                v,
                p_amb,
                sleep_w,
                0.0,
                p_etx_avg,
                p_leak,
                step_s,
                c_f=c_f,
                v_max=model.v_cap_max,
            )
            t += step_s
        return t if v >= v_target else math.inf

    lux_arr = np.asarray(ssn_lux_values, dtype=np.float64)
    t_vl = np.array([_sim_one(float(lx), False) for lx in lux_arr], dtype=np.float64)
    t_etx = np.array([_sim_one(float(lx), True) for lx in lux_arr], dtype=np.float64)
    rate_vl_uw = (window_j / t_vl) * 1e6
    rate_etx_uw = (window_j / t_etx) * 1e6
    imp_pct = 100.0 * (rate_etx_uw - rate_vl_uw) / rate_vl_uw

    return RechargeResult(
        ssn_lux=lux_arr,
        window_j=window_j,
        t_vl_only_s=t_vl,
        t_with_etx_s=t_etx,
        rate_vl_only_uw=rate_vl_uw,
        rate_with_etx_uw=rate_etx_uw,
        improvement_pct=imp_pct,
    )


def harvester_curvature_ratio(
    lux_triplet: tuple[float, float, float] = (150.0, 250.0, 350.0),
    face_factor: float = POC_SSN_FACE,
) -> float:
    """Curvature ratio (h(E3) - h(E2)) / (h(E2) - h(E1)) for the LEH3 + AEM10941 model."""
    e1, e2, e3 = lux_triplet
    h1 = float(harvest_power(e1, face_factor))
    h2 = float(harvest_power(e2, face_factor))
    h3 = float(harvest_power(e3, face_factor))
    return (h3 - h2) / (h2 - h1)


def linear_k_psn_extrapolation(
    two_psn_improvement_pct: float,
    k_values: tuple[int, ...] = (1, 2, 3, 4, 5),
) -> np.ndarray:
    """Linear K-PSN scaling from the 2-PSN recharge improvement (PoC Fig. 11)."""
    return np.asarray([(k / 2.0) * two_psn_improvement_pct for k in k_values], dtype=np.float64)
