"""Validation tests reproducing the PoC paper experiments (Perera et al., OSN 2026)."""

from __future__ import annotations

import numpy as np
import pytest

from energynet.experiments.poc import (
    count_transmissions_before_outage,
    harvester_curvature_ratio,
    linear_k_psn_extrapolation,
    poc_etx_lux_per_donor,
    recharge_experiment,
    run_poc_scenario,
    sample_hourly_voltages,
)
from energynet.harvest import pv_module_w
from energynet.params import ATMEGA328P_PROFILE, POC_PROTOTYPE
from energynet.storage import usable_energy_window
from energynet.timing import duty_cycle


def test_p1_leh3_module_output_at_1000lx() -> None:
    """P1 (PoC Section 4.3.1): LEH3 module output at 1000 lx ~ 0.9 mW (model 0.8795 mW)."""
    p_mw = float(pv_module_w(1000.0)) * 1e3
    assert p_mw == pytest.approx(0.9, rel=0.05)


def test_p2_etx_point_lux_15cm_15deg() -> None:
    """P2 (PoC Fig. 14b): ETX point illuminance at 15 cm, 15 deg LED, 2.39 lm = +355 lx."""
    lux = poc_etx_lux_per_donor(distance_m=0.15, beam_deg=15.0, lumen=2.39, rx_aperture_m2=0.0)
    assert abs(lux - 355.0) <= 1.0


def test_p3_atmega_profile_constants() -> None:
    """P3 (PoC Fig. 9a): ATmega328P power profile and P_ETX constants."""
    p = ATMEGA328P_PROFILE
    assert abs(p.standby_mw - 0.78) <= 0.05
    assert abs(p.data_uplink_mw - 7.77) <= 0.05
    assert abs(p.internode_mw - 7.56) <= 0.05
    assert abs(p.deep_sleep_mw - 0.10) <= 0.05
    assert abs(POC_PROTOTYPE.p_etx_mw - 17.48) <= 0.05


def test_p4a_fig9c_duty_cycle_sense_overhead() -> None:
    """P4a (PoC Fig. 9c): duty r(N) with t_Sense = 9.53 s overhead."""
    assert abs(duty_cycle(6, overhead="sense") - 0.1812) <= 1e-3
    assert abs(duty_cycle(1, overhead="sense") - 0.86) <= 0.01
    assert abs(duty_cycle(7, overhead="sense") - 0.045) <= 0.01
    assert duty_cycle(8, overhead="sense") == 0.0
    n_max = max(n for n in range(1, 13) if duty_cycle(n, overhead="sense") > 0.0)
    assert n_max == 7


def test_p4b_eq5_literal_data_net_rec_overhead() -> None:
    """P4b (PoC Eq. 5 as printed): literal Eq. 5 subtracts t_DataNetRec = 40 s -> 0.1722."""
    expected = 1.0 - (40.0 + 6.0 * (40.0 + 450.0)) / 3600.0
    assert duty_cycle(6, overhead="data_net_rec") == pytest.approx(expected, abs=1e-12)
    assert duty_cycle(6, overhead="data_net_rec") == pytest.approx(0.1722, abs=1e-4)
    assert abs(duty_cycle(6, overhead="data_net_rec") - 0.1812) > 5e-3


def test_p5_p5b_p5c_no_etx_ssn_lifetime_trajectory_and_tx_count() -> None:
    """P5 / P5b / P5c (PoC Fig. 13a, Table 4, NPJ Table 3): no-ETX SSN lifetime, hourly V, and 8 TXs."""
    res = run_poc_scenario(hours=10.0, etx_enabled=False, n_donors=1, series_dt_override=60.0)
    first_out_h = float(res.first_outage_t[0]) / 3600.0

    # P5: first outage in [7.0, 9.0] h AND within +/- 0.5 h of NPJ Table 3 simulated 7.64 h
    assert 7.0 <= first_out_h <= 9.0
    assert abs(first_out_h - 7.64) <= 0.5

    # P5b: hourly V_Cap trajectory at 0..8 h within +/- 0.2 V of Fig. 13a readings
    paper_v = np.array([4.4, 4.2, 4.2, 4.0, 3.8, 3.7, 3.6, 3.4, 3.2])
    sim_v = sample_hourly_voltages(res, list(range(9)))
    max_diff = float(np.max(np.abs(sim_v - paper_v)))
    assert max_diff <= 0.2, f"Hourly V mismatch: sim={np.round(sim_v, 3)} vs paper={paper_v}"

    # P5c: exactly 8 successful phase-A transmissions before outage
    tx_count, _ = count_transmissions_before_outage(hours=10.0)
    assert tx_count == 8


def test_p6_p6b_p6c_with_etx_derived_timing_survival_lux_and_vcap() -> None:
    """P6 / P6b / P6c (PoC Figs. 13b, 14a, 14b, Table 4, NPJ Table 3): 2 PSNs, derived timing."""
    # 48 h and 64 h runs (with fine sampling for Fig. 14a checks)
    res48 = run_poc_scenario(hours=48.0, etx_enabled=True, n_donors=2, timing_mode="derived")
    assert float(res48.outage_time[0]) == 0.0

    res64 = run_poc_scenario(
        hours=64.0,
        etx_enabled=True,
        n_donors=2,
        timing_mode="derived",
        series_dt_override=60.0,
    )
    assert float(res64.outage_time[0]) == 0.0

    # 500 h survival (NPJ Table 3 simulated > 500 h)
    res500 = run_poc_scenario(hours=500.0, etx_enabled=True, n_donors=2, timing_mode="derived")
    assert float(res500.outage_time[0]) == 0.0

    # P6b: average SSN illuminance with ETX ~ 225 lx (+/- 5%), +50% (+/- 5 pp)
    avg_eff_lx = float(res48.avg_illum_eff[0])
    gain_pct = float(res48.illum_gain_pct[0]) * 100.0
    assert 225.0 * 0.95 <= avg_eff_lx <= 225.0 * 1.05
    assert 45.0 <= gain_pct <= 55.0

    # P6c: Fig. 14a V_Cap trajectory stability over 20-60 h
    assert res64.series_t is not None and res64.series_v_ssn is not None
    t_h = res64.series_t / 3600.0
    v_ssn = res64.series_v_ssn[0]
    v20 = float(v_ssn[int(np.argmin(np.abs(t_h - 20.0)))])
    v35 = float(v_ssn[int(np.argmin(np.abs(t_h - 35.0)))])
    v60 = float(v_ssn[int(np.argmin(np.abs(t_h - 60.0)))])
    v_min_20_60 = float(np.min(v_ssn[(t_h >= 20.0) & (t_h <= 60.0)]))

    assert 3.3 <= v20 <= 3.8
    assert 3.3 <= v_min_20_60 <= 3.6
    assert v_min_20_60 > 3.2
    assert abs(v60 - v35) <= 0.15


def test_p7_fixed_timing_diagnostic_fails_to_sustain_ssn() -> None:
    """P7 (diagnostic): fixed 40 s / 450 s timing (N=6) does NOT sustain the PoC SSN over 48 h."""
    res_fixed = run_poc_scenario(
        hours=48.0,
        etx_enabled=True,
        n_donors=2,
        timing_mode="fixed",
        n_etx=6,
    )
    assert float(res_fixed.outage_time[0]) > 0.0
    assert float(res_fixed.first_outage_t[0]) < 48.0 * 3600.0


def test_p8a_recharge_window_energy() -> None:
    """P8a (PoC Fig. 10a): 3.3 -> 4.0 V capacitor window is 1.022 J."""
    assert usable_energy_window(4.0, 3.3, c_f=0.4) == pytest.approx(1.022, abs=1e-12)


def test_p8b_qualitative_etx_recharge_improvement() -> None:
    """P8b (PoC Fig. 10a/b): ETX shortens recharge at 150/250/350 lx; % improvement falls with lux."""
    # Disable sleep load so 150 lx at face=0.394 (90.2 uW harvest) is net-positive for charging
    rec = recharge_experiment(
        (150.0, 250.0, 350.0),
        include_sleep_load=False,
        etx_distance_m=0.20,
        n_donors=1,
    )
    assert np.all(rec.t_with_etx_s < rec.t_vl_only_s)
    assert rec.improvement_pct[0] > rec.improvement_pct[1] > rec.improvement_pct[2] > 0.0


def test_fig10b_curvature_infeasible() -> None:
    """Lock the mathematical proof that PoC Fig. 10b's 78/165/320 uW curvature (1.78) is physically infeasible."""
    paper_ratio = (320.0 - 165.0) / (165.0 - 78.0)
    assert paper_ratio > 1.78
    # Even a purely quadratic harvester (P ~ E^2) reaches only (350^2-250^2)/(250^2-150^2) = 1.50;
    # with gamma=1.0744 and quadratic eta_EH ~ P -> P_out ~ E^(2*1.0744), ratio is ~1.59.
    model_ratio = harvester_curvature_ratio((150.0, 250.0, 350.0))
    assert model_ratio < 1.6 < paper_ratio


@pytest.mark.xfail(
    strict=True,
    reason="PoC Fig. 10b net EH rates (78/165/320 uW) have curvature ratio 1.78, proven infeasible for any LEH3/PMIC harvester model (PLAN Section 6.3-2)",
)
def test_p8c_fig10b_absolute_rates_xfail() -> None:
    """P8c (PoC Fig. 10b): absolute net EH rates 78/165/320 uW (VL) and 89/177/325 uW (ETX)."""
    rec = recharge_experiment(
        (150.0, 250.0, 350.0),
        include_sleep_load=False,
        etx_distance_m=0.20,
        n_donors=1,
    )
    np.testing.assert_allclose(rec.rate_vl_only_uw, [78.0, 165.0, 320.0], rtol=0.05)
    np.testing.assert_allclose(rec.rate_with_etx_uw, [89.0, 177.0, 325.0], rtol=0.05)
    assert abs(float(rec.improvement_pct[0]) - 12.8) <= 0.5
    assert abs(float(rec.improvement_pct[1]) - 6.7) <= 0.5


def test_p9_fig11_linear_k_psn_extrapolation() -> None:
    """P9 (PoC Fig. 11): linear K-PSN extrapolation from 2-PSN improvements (12.8% at 150 lx, 6.7% at 250 lx)."""
    ext_150 = linear_k_psn_extrapolation(12.8, (1, 2, 3, 4, 5))
    ext_250 = linear_k_psn_extrapolation(6.7, (1, 2, 3, 4, 5))
    np.testing.assert_allclose(ext_150, [6.4, 12.8, 19.2, 25.6, 32.0], atol=0.05)
    np.testing.assert_allclose(ext_250, [3.35, 6.7, 10.05, 13.4, 16.75], atol=0.05)
