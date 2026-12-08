"""Verification of NPJ paper Sections 5.1.2-5.1.3 two-hop numbers (Figs. 13-14, M1-M8)."""

from __future__ import annotations

import numpy as np
import pytest

from energynet.experiments.two_hop import REACH_XI, run_all_two_hop
from energynet.params import ATMEGA328P_STUDY


@pytest.mark.slow
def test_m1_m2_m3_m4_m8_reach_ratio_paper_numbers() -> None:
    """Verify M1, M2, M3, M4, and M8 from NPJ Fig. 13 and Sec. 5.1.2."""
    res = run_all_two_hop(ATMEGA328P_STUDY, use_cache=True)
    rr = res.reach_ratio
    b_idx = {b: i for i, b in enumerate(rr.beams_deg)}
    a_idx = {a: i for i, a in enumerate(rr.oap_angles_deg)}
    x_idx = {round(float(x), 1): i for i, x in enumerate(REACH_XI)}

    # M1: Fig. 13a, 5 deg ETX, 10 deg OAP, xi 0.1 -> 0.9: 0.978 -> 0.889 (+/- 0.002)
    rho_10_01 = float(rr.rho[b_idx[5], a_idx[10], x_idx[0.1]])
    rho_10_09 = float(rr.rho[b_idx[5], a_idx[10], x_idx[0.9]])
    assert abs(rho_10_01 - 0.978) <= 0.002
    assert abs(rho_10_09 - 0.889) <= 0.002

    # M2: Fig. 13a, 5 deg ETX, 15 deg OAP, xi = 0.9: 0.932 (+/- 0.002)
    rho_15_09 = float(rr.rho[b_idx[5], a_idx[15], x_idx[0.9]])
    assert abs(rho_15_09 - 0.932) <= 0.002

    # Verify M2x underlying code value is 0.9948 (as documented)
    rho_15_01 = float(rr.rho[b_idx[5], a_idx[15], x_idx[0.1]])
    assert abs(rho_15_01 - 0.9948) <= 0.001

    # M3: Fig. 13b, 30 deg ETX, every cell within [0.995, 1.003]
    rho_30 = rr.rho[b_idx[30]]
    assert float(np.min(rho_30)) >= 0.995
    assert float(np.max(rho_30)) <= 1.003

    # M4: Fig. 13c, max over xi of rho across all beams <= 1.004; smallest best_rho = 0.978 at (5, 10)
    assert float(np.max(rr.best_rho)) <= 1.004 + 1e-4
    assert abs(float(np.min(rr.best_rho)) - 0.978) <= 0.001
    assert abs(float(rr.best_rho[b_idx[5], a_idx[10]]) - 0.978) <= 0.001

    # M8: Sec. 5.1.2 conclusion: rho_max - 1 <= 0.004 (1-4 bisection steps)
    assert float(np.max(rr.rho)) - 1.0 <= 0.004 + 1e-4


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="M2x: NPJ Fig. 13a prints 0.993 at (5 deg ETX, 15 deg OAP, xi=0.1), but its own generating code and atmega-paper-numbers.md give 0.9948 / 0.995",
)
def test_m2x_fig13a_15deg_xi01_paper_mismatch() -> None:
    """M2x: paper prints 0.993 for 15 deg OAP at xi=0.1, not reproduced by its generating code (0.9948)."""
    res = run_all_two_hop(ATMEGA328P_STUDY, use_cache=True)
    rr = res.reach_ratio
    b5 = rr.beams_deg.index(5)
    a15 = rr.oap_angles_deg.index(15)
    rho_15_01 = float(rr.rho[b5, a15, 0])
    assert abs(rho_15_01 - 0.993) <= 0.001


@pytest.mark.slow
def test_m5_m6_m7_obstacle_paper_numbers() -> None:
    """Verify M5, M6, and M7 from NPJ Fig. 14 and Sec. 5.1.3."""
    res = run_all_two_hop(ATMEGA328P_STUDY, use_cache=True)
    obs = res.obstacle
    b_idx = {b: i for i, b in enumerate(obs.beams_deg)}
    a_idx = {a: i for i, a in enumerate(obs.oap_angles_deg)}
    h03 = obs.heights_m.index(0.3)
    h06 = obs.heights_m.index(0.6)
    k1 = int(np.argmin(np.abs(obs.d_factors - 1.0)))

    # M5: Fig. 14, G_obs, 5 deg ETX, h = 0.3 m, OAP 10..60 deg (+/- 0.05 pp), max at 15 deg
    expected_m5 = [3.2, 4.45, 4.4, 3.8, 3.15, 2.65, 2.25, 1.97, 1.78, 1.63, 1.55]
    sim_m5 = obs.g_obs_at_d1_pct[h03, b_idx[5]]
    for ai, (sim_v, exp_v) in enumerate(zip(sim_m5, expected_m5)):
        assert abs(float(sim_v) - exp_v) <= 0.05, (
            f"M5 OAP {obs.oap_angles_deg[ai]}deg: sim={sim_v:.3f}% vs paper={exp_v:.2f}%"
        )
    assert obs.oap_angles_deg[int(np.argmax(sim_m5))] == 15

    # M6: Fig. 14, other beams at h = 0.3 m: max G_obs rounded to 1 decimal
    expected_m6 = {10: 1.3, 15: 0.6, 20: 0.4, 30: 0.2}
    for beam, exp_1dp in expected_m6.items():
        sim_max = float(np.nanmax(obs.g_obs_at_d1_pct[h03, b_idx[beam]]))
        assert round(sim_max, 1) == exp_1dp, f"M6 {beam}deg: sim={sim_max:.3f} vs {exp_1dp}"

    # M7: Fig. 14, h = 0.6 m: SSN fully shaded (G_obs NaN, outage ~98%) at 10-20 deg for every beam;
    # elsewhere G_obs <= 1.7%
    for bi, beam in enumerate(obs.beams_deg):
        for deg in (10, 15, 20):
            ai = a_idx[deg]
            assert np.isnan(obs.g_obs_at_d1_pct[h06, bi, ai]), f"M7 expected NaN at {beam}deg {deg}deg"
            assert 97.0 <= float(obs.outage_none_pct[h06, bi, ai, k1]) <= 99.0
            assert 97.0 <= float(obs.outage_2hop_pct[h06, bi, ai, k1]) <= 99.0
        for deg in (25, 30, 35, 40, 45, 50, 55, 60):
            ai = a_idx[deg]
            val = float(obs.g_obs_at_d1_pct[h06, bi, ai])
            assert np.isfinite(val) and val <= 1.7, f"M7 {beam}deg {deg}deg: G_obs={val:.3f}%"
