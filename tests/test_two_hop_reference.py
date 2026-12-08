"""Parity tests for Phase 2 two-hop studies against ATmega328P reference CSVs."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from energynet.experiments.two_hop import (
    OBSTACLE_D_FACTORS,
    OBSTACLE_HEIGHTS_M,
    REACH_XI,
    run_all_two_hop,
    run_obstacle_study,
    solve_reach_ratio,
)
from energynet.io import read_twin_csv
from energynet.params import ATMEGA328P_STUDY

REF_DIR = Path(__file__).resolve().parent / "data" / "reference" / "atmega328p"


def test_fast_two_hop_subset_parity() -> None:
    """Fast subset: 5 deg beam, 10 deg OAP, xi in {0.1, 0.5, 0.9}, h = 0.3 m at k = 1."""
    rr_csv = read_twin_csv(REF_DIR / "relay-reach-ratio-5deg.csv")
    obs_csv = read_twin_csv(REF_DIR / "obstacle-0p3m-5deg.csv")
    sum_csv = read_twin_csv(REF_DIR / "obstacle-summary-5deg.csv")

    rr = solve_reach_ratio(
        ATMEGA328P_STUDY,
        beams_deg=(5,),
        oap_angles_deg=(10,),
        xi_values=(0.1, 0.5, 0.9),
        use_cache=False,
    )
    d1_ref = float(rr_csv.bottom_meta["D1_m_10deg"])
    assert abs(float(rr.d1[0, 0]) - d1_ref) <= 0.002

    for xi_i, xi_val in enumerate((0.1, 0.5, 0.9)):
        row_i = int(np.argmin(np.abs(rr_csv.data["xi"] - xi_val)))
        d2_ref = float(rr_csv.data["D2_m_10deg"][row_i])
        rho_ref = float(rr_csv.data["reach_ratio_10deg"][row_i])
        assert abs(float(rr.d2[0, 0, xi_i]) - d2_ref) <= 0.002
        assert abs(float(rr.rho[0, 0, xi_i]) - rho_ref) <= 0.002

    obs = run_obstacle_study(
        ATMEGA328P_STUDY,
        d1_table=rr.d1,
        heights_m=(0.3,),
        beams_deg=(5,),
        oap_angles_deg=(10,),
        d_factors=(1.0,),
        use_cache=False,
    )
    k1_row = int(np.argmin(np.abs(obs_csv.data["D_over_D1"] - 1.0)))
    assert float(obs.xi_star[0, 0, 0, 0]) == pytest.approx(float(obs_csv.data["xi_star_10deg"][k1_row]), abs=1e-9)
    assert abs(float(obs.outage_none_pct[0, 0, 0, 0]) - float(obs_csv.data["outage_none_pct_10deg"][k1_row])) <= 0.5
    assert abs(float(obs.outage_2hop_pct[0, 0, 0, 0]) - float(obs_csv.data["outage_2hop_obstacle_pct_10deg"][k1_row])) <= 0.5
    assert abs(float(obs.outage_1hop_free_pct[0, 0, 0, 0]) - float(obs_csv.data["outage_1hop_free_pct_10deg"][k1_row])) <= 0.5
    assert float(obs.e_acc_none_j[0, 0, 0, 0]) == pytest.approx(float(obs_csv.data["eAcc_none_J_10deg"][k1_row]), rel=5e-3)
    assert float(obs.e_acc_2hop_j[0, 0, 0, 0]) == pytest.approx(float(obs_csv.data["eAcc_2hop_obstacle_J_10deg"][k1_row]), rel=5e-3)
    assert float(obs.e_acc_1hop_free_j[0, 0, 0, 0]) == pytest.approx(float(obs_csv.data["eAcc_1hop_free_J_10deg"][k1_row]), rel=5e-3)

    # Check G_obs against summary CSV (row 0 is h=0.3, oap=10)
    assert abs(float(obs.g_obs_at_d1_pct[0, 0, 0]) - float(sum_csv.data["gain_2hop_vs_none_pct_at_D1"][0])) <= 0.05


@pytest.mark.slow
def test_full_two_hop_grid_parity() -> None:
    """Full Phase 2 ATmega328P parity against all 25 two-hop reference CSVs."""
    res = run_all_two_hop(ATMEGA328P_STUDY, use_cache=True)
    rr = res.reach_ratio
    obs = res.obstacle
    rg = res.relay_gain

    # 1. relay-reach-ratio-{b}deg.csv
    for bi, beam in enumerate(rr.beams_deg):
        csv_rr = read_twin_csv(REF_DIR / f"relay-reach-ratio-{beam}deg.csv")
        for ai, deg in enumerate(rr.oap_angles_deg):
            d1_ref = float(csv_rr.bottom_meta[f"D1_m_{deg}deg"])
            best_rho_ref = float(csv_rr.bottom_meta[f"best_reach_ratio_{deg}deg"])
            assert abs(float(rr.d1[bi, ai]) - d1_ref) <= 0.002, f"D1 {beam}deg {deg}deg"
            assert abs(float(rr.best_rho[bi, ai]) - best_rho_ref) <= 0.002, f"best_rho {beam}deg {deg}deg"
            np.testing.assert_allclose(rr.d2[bi, ai], csv_rr.data[f"D2_m_{deg}deg"], atol=0.002)
            np.testing.assert_allclose(rr.rho[bi, ai], csv_rr.data[f"reach_ratio_{deg}deg"], atol=0.002)

    # 2. obstacle-{0p3,0p6}m-{b}deg.csv and obstacle-summary-{b}deg.csv
    for bi, beam in enumerate(obs.beams_deg):
        for hi, h_val in enumerate(OBSTACLE_HEIGHTS_M):
            h_tag = str(h_val).replace(".", "p")
            csv_o = read_twin_csv(REF_DIR / f"obstacle-{h_tag}m-{beam}deg.csv")
            for ai, deg in enumerate(obs.oap_angles_deg):
                np.testing.assert_allclose(
                    obs.xi_star[hi, bi, ai],
                    csv_o.data[f"xi_star_{deg}deg"],
                    atol=1e-9,
                    err_msg=f"xi_star h={h_val} {beam}deg {deg}deg",
                )
                np.testing.assert_allclose(
                    obs.outage_none_pct[hi, bi, ai],
                    csv_o.data[f"outage_none_pct_{deg}deg"],
                    atol=0.5,
                )
                np.testing.assert_allclose(
                    obs.outage_2hop_pct[hi, bi, ai],
                    csv_o.data[f"outage_2hop_obstacle_pct_{deg}deg"],
                    atol=0.5,
                )
                np.testing.assert_allclose(
                    obs.outage_1hop_free_pct[hi, bi, ai],
                    csv_o.data[f"outage_1hop_free_pct_{deg}deg"],
                    atol=0.5,
                )
                for sim_e, col in (
                    (obs.e_acc_none_j[hi, bi, ai], f"eAcc_none_J_{deg}deg"),
                    (obs.e_acc_2hop_j[hi, bi, ai], f"eAcc_2hop_obstacle_J_{deg}deg"),
                    (obs.e_acc_1hop_free_j[hi, bi, ai], f"eAcc_1hop_free_J_{deg}deg"),
                ):
                    np.testing.assert_allclose(sim_e, csv_o.data[col], rtol=5e-3, atol=1e-3)

        csv_s = read_twin_csv(REF_DIR / f"obstacle-summary-{beam}deg.csv")
        for row_i in range(csv_s.n_rows):
            h_val = float(csv_s.data["obstacle_height_m"][row_i])
            deg = int(round(float(csv_s.data["oap_deg"][row_i])))
            hi = OBSTACLE_HEIGHTS_M.index(h_val)
            ai = obs.oap_angles_deg.index(deg)
            ref_g = float(csv_s.data["gain_2hop_vs_none_pct_at_D1"][row_i])
            sim_g = float(obs.g_obs_at_d1_pct[hi, bi, ai])
            if np.isnan(ref_g):
                assert np.isnan(sim_g), f"Expected NaN G_obs at h={h_val} {beam}deg {deg}deg, got {sim_g}"
            else:
                assert abs(sim_g - ref_g) <= 0.05, f"G_obs h={h_val} {beam}deg {deg}deg: {sim_g} vs {ref_g}"

    # 3. relay-gain-{b}deg.csv
    pin_re = re.compile(r"([0-9]+\.[0-9]+)\s*m")
    for bi, beam in enumerate(rg.beams_deg):
        csv_rg = read_twin_csv(REF_DIR / f"relay-gain-{beam}deg.csv")
        for ai, deg in enumerate(rg.oap_angles_deg):
            m = pin_re.search(csv_rg.bottom_meta[f"pin_{deg}deg"])
            assert m is not None
            pin_ref = float(m.group(1))
            assert abs(float(rg.pin_d_m[bi, ai]) - pin_ref) <= 0.002, f"pin {beam}deg {deg}deg"
            np.testing.assert_allclose(
                rg.g_mh[bi, ai],
                csv_rg.data[f"energy_improvement_{deg}deg"],
                atol=1e-3,
                err_msg=f"G_MH {beam}deg {deg}deg",
            )
