"""Verification of NPJ paper Section 5.1.1 headline numbers and Figs. 10-12 (ATmega328P)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from energynet.experiments.single_hop import run_all
from energynet.io import read_twin_csv
from energynet.params import ATMEGA328P_STUDY

REF_DIR = Path(__file__).resolve().parent / "data" / "reference" / "atmega328p"

# G_D (%) table from archive/Energy-Net-sivasthigan/atmega328p/atmega-paper-numbers.md
PAPER_GD_TABLE: dict[int, dict[int, float]] = {
    10: {5: 13.7, 10: 7.5, 15: 4.1, 20: 2.5, 30: 1.7},
    15: {5: 8.2, 10: 2.8, 15: 1.4, 20: 0.9, 30: 0.2},
    20: {5: 4.8, 10: 1.4, 15: 0.8, 20: 0.3, 30: 0.2},
    25: {5: 2.8, 10: 0.8, 15: 0.2, 20: 0.1, 30: 0.0},
    30: {5: 2.0, 10: 0.5, 15: 0.2, 20: 0.1, 30: 0.1},
    40: {5: 0.9, 10: 0.2, 15: 0.1, 20: 0.1, 30: 0.0},
    60: {5: 0.4, 10: 0.1, 15: 0.0, 20: 0.0, 30: 0.0},
}

# NPJ Fig. 12 5 deg ETX readouts for intermediate OAP angles
FIG12_5DEG_EXTRA: dict[int, float] = {
    35: 1.3,
    45: 0.7,
    50: 0.6,
    55: 0.5,
}


@pytest.mark.slow
def test_npj_gd_table_and_csv_reach_footers() -> None:
    """Verify G_D table against atmega-paper-numbers.md and CSV-recomputed authoritative values."""
    res = run_all(ATMEGA328P_STUDY, use_cache=True, include_reach=True, include_vcap=True)
    assert res.reaches is not None
    reaches = res.reaches

    oap_idx = {deg: i for i, deg in enumerate(reaches.oap_angles_deg)}
    beam_idx = {deg: i for i, deg in enumerate(reaches.beams_deg)}

    # Check against atmega-paper-numbers.md table (tol +/- 0.3 pp)
    for oap, by_beam in PAPER_GD_TABLE.items():
        for beam, expected_gd in by_beam.items():
            sim_gd = float(reaches.g_d_pct[beam_idx[beam], oap_idx[oap]])
            assert abs(sim_gd - expected_gd) <= 0.3, (
                f"G_D({oap}deg OAP, {beam}deg ETX): sim={sim_gd:.2f}% vs paper={expected_gd:.1f}%"
            )

    # Check extra 5 deg Fig. 12 angles
    for oap, expected_gd in FIG12_5DEG_EXTRA.items():
        sim_gd = float(reaches.g_d_pct[beam_idx[5], oap_idx[oap]])
        assert abs(sim_gd - expected_gd) <= 0.3, (
            f"G_D({oap}deg OAP, 5deg ETX): sim={sim_gd:.2f}% vs Fig.12={expected_gd:.1f}%"
        )

    # Check against authoritative G_D recomputed from reference CSV footers across all 5x11 cells
    for bi, beam in enumerate(reaches.beams_deg):
        csv_obj = read_twin_csv(REF_DIR / f"gain-vs-d-{beam}deg.csv")
        for ai, oap in enumerate(reaches.oap_angles_deg):
            d0_ref = float(csv_obj.top_meta[f"baseline_max_D_m_{oap}deg"])
            d1_ref = max(
                float(csv_obj.top_meta[f"optimal_D_m_policy{pol}_{oap}deg"])
                for pol in ("A", "B", "C")
            )
            gd_ref = 100.0 * (d1_ref - d0_ref) / d0_ref
            sim_gd = float(reaches.g_d_pct[bi, ai])
            assert abs(sim_gd - gd_ref) <= 0.3, (
                f"Authoritative G_D({oap}deg, {beam}deg): sim={sim_gd:.2f}% vs csv={gd_ref:.2f}%"
            )


@pytest.mark.slow
def test_npj_headline_reaches_and_figures_10_11() -> None:
    """Verify D0/D1A headline reaches and Figs. 10 & 11 readouts."""
    res = run_all(ATMEGA328P_STUDY, use_cache=True, include_reach=True, include_vcap=True)
    assert res.reaches is not None
    reaches = res.reaches
    oap_idx = {deg: i for i, deg in enumerate(reaches.oap_angles_deg)}
    b5 = list(reaches.beams_deg).index(5)

    # Headline D0 -> D1A (5 deg ETX)
    expected_reaches = {
        10: (0.241, 0.274),
        30: (1.127, 1.149),
        60: (2.514, 2.524),
    }
    for oap, (exp_d0, exp_d1) in expected_reaches.items():
        ai = oap_idx[oap]
        assert abs(float(reaches.d0[ai]) - exp_d0) <= 0.002
        assert abs(float(reaches.d1a[b5, ai]) - exp_d1) <= 0.002
        assert reaches.format_reach("D0", ai) == f"{exp_d0:.3f}"
        assert reaches.format_reach("A", ai, b5) == f"{exp_d1:.3f}"

    # NPJ Fig. 11 shape: G_E = 1 for D <= ~D0, rising after; 10 deg OAP ~1.35 at 0.249 m
    ai10 = oap_idx[10]
    d_grid = res.d_grid
    g10 = res.energy_gain[b5, ai10]
    # Well inside D0 (D <= 0.15 m): G_E == 1.0 within 1e-3
    assert np.allclose(g10[d_grid <= 0.15], 1.0, atol=1e-3)
    idx_249 = int(np.argmin(np.abs(d_grid - 0.249)))
    assert float(g10[idx_249]) == pytest.approx(1.35, rel=0.05)

    # NPJ Fig. 10 readouts:
    # 5 deg ETX peak near D = 0.05 m is ~9.3 J (+/- 5%)
    etx_peak_5deg = float(np.max(res.etx_j[b5]))
    assert etx_peak_5deg == pytest.approx(9.3, rel=0.05)
    # Gross OAP harvest near D = 0.05 m for wide OAPs (35-60 deg) is 255-271 J
    wide_harv = [float(res.harvest_j[oap_idx[deg], 0]) for deg in (35, 40, 45, 50, 55, 60)]
    for h_val in wide_harv:
        assert 255.0 <= h_val <= 275.0
