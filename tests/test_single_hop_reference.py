"""Parity tests comparing energynet single-hop simulations against ATmega328P reference CSVs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from energynet.experiments.single_hop import (
    compute_geometry,
    run_all,
    sweep_beam,
)
from energynet.io import read_twin_csv
from energynet.params import ATMEGA328P_STUDY
from energynet.reach import find_max_survivable_d

REF_DIR = Path(__file__).resolve().parent / "data" / "reference" / "atmega328p"


def _parse_reach_footer(text: str) -> tuple[str, float | None]:
    s = text.strip()
    if s == "none":
        return "none", None
    if s.startswith(">="):
        return ">=", float(s[2:])
    return "converged", float(s)


def _assert_gain_parity(sim: np.ndarray, ref: np.ndarray, label: str) -> None:
    sim_nan = np.isnan(sim)
    ref_nan = np.isnan(ref)
    # NaN masks must agree except within one grid point of the 1% threshold transition
    mismatch = np.flatnonzero(sim_nan != ref_nan)
    if mismatch.size > 0:
        # Allow at most 1 mismatched point, and only adjacent to a NaN transition
        assert mismatch.size <= 1, f"{label}: {mismatch.size} NaN-mask mismatches at {mismatch}"
        idx = int(mismatch[0])
        neighbors_ref = ref_nan[max(0, idx - 1) : min(len(ref), idx + 2)]
        assert np.any(neighbors_ref) and np.any(~neighbors_ref), (
            f"{label}: NaN mismatch at idx={idx} is not on the 1% boundary"
        )
    both = (~sim_nan) & (~ref_nan)
    if np.any(both):
        max_err = float(np.max(np.abs(sim[both] - ref[both])))
        assert max_err <= 1e-3, f"{label}: max energy_gain abs error {max_err:.6f} > 1e-3"


def _assert_etx_used_parity(sim: np.ndarray, ref: np.ndarray, etx_j: np.ndarray, label: str) -> None:
    sim_nan = np.isnan(sim)
    ref_nan = np.isnan(ref)
    mismatch = np.flatnonzero(sim_nan != ref_nan)
    for idx in mismatch:
        # Only allow NaN mismatch right at the 0.1 J floor boundary
        assert abs(float(etx_j[idx]) - 0.1) < 0.01, (
            f"{label}: etx_used NaN mismatch at idx={idx} with etx_j={etx_j[idx]:.4f}"
        )
    both = (~sim_nan) & (~ref_nan)
    if np.any(both):
        max_err = float(np.max(np.abs(sim[both] - ref[both])))
        assert max_err <= 0.5, f"{label}: max etx_used_pct abs error {max_err:.4f} pp > 0.5 pp"


def test_fast_single_hop_subset_parity() -> None:
    """Fast parity check: 5 deg beam, OAP in {10, 30, 60} deg, 12 D points from the 200-point grid."""
    harv_csv = read_twin_csv(REF_DIR / "harvest-vs-d.csv")
    etx_csv = read_twin_csv(REF_DIR / "etx-vs-d.csv")
    used_csv = read_twin_csv(REF_DIR / "etx-used-vs-d.csv")
    gain_csv = read_twin_csv(REF_DIR / "gain-vs-d-5deg.csv")

    full_d = np.linspace(ATMEGA328P_STUDY.d_min_m, ATMEGA328P_STUDY.d_max_m, ATMEGA328P_STUDY.d_points)
    # 12 grid indices spanning near-field, transition, and far-field (including idx=0 so base_max matches)
    idxs = np.array([0, 4, 7, 8, 9, 12, 20, 40, 45, 80, 100, 150], dtype=int)
    oaps = (10, 30, 60)

    res = sweep_beam(5, ATMEGA328P_STUDY, d_grid=full_d[idxs], oap_angles_deg=oaps)

    for ai, deg in enumerate(oaps):
        ref_h = harv_csv.data[f"harvest_J_{deg}deg"][idxs]
        ref_e = etx_csv.data[f"etx_J_{deg}oap_5beam"][idxs]
        ref_u = used_csv.data[f"etx_used_pct_{deg}oap_5beam"][idxs]
        ref_g = gain_csv.data[f"energy_gain_{deg}deg"][idxs]

        np.testing.assert_allclose(res.harvest_j[ai], ref_h, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(res.etx_j[ai], ref_e, rtol=5e-3, atol=0.01)
        _assert_etx_used_parity(res.etx_used[ai], ref_u, res.etx_j[ai], f"fast {deg}deg")
        _assert_gain_parity(res.gain[ai], ref_g, f"fast {deg}deg")


def test_fast_reach_10deg_5beam() -> None:
    """Fast reach parity check: D0 and D1A for 10 deg OAP, 5 deg ETX beam."""
    geom = compute_geometry(ATMEGA328P_STUDY, (10,))
    r10 = geom[10].r
    res = find_max_survivable_d(
        oap_half_angle_deg=[10, 10],
        beam_half_angle_deg=[5, 5],
        r_psn_m=[r10, r10],
        policy=["A", "A"],
        etx_enabled=[False, True],
        config=ATMEGA328P_STUDY,
        require_settled=True,
    )
    assert res.status == ("converged", "converged")
    assert abs(float(res.d_m[0]) - 0.241) <= 0.002
    assert abs(float(res.d_m[1]) - 0.274) <= 0.002
    assert res.format_csv(0) == "0.241"
    assert res.format_csv(1) == "0.274"


@pytest.mark.slow
def test_full_atmega328p_grid_parity() -> None:
    """Full ATmega328P single-hop parity against all 13 reference CSVs (3 source, 5 gain, 5 vcap)."""
    results = run_all(ATMEGA328P_STUDY, use_cache=True, include_reach=True, include_vcap=True)
    assert results.reaches is not None
    assert results.vcap_v is not None

    # 1. harvest-vs-d.csv
    harv_csv = read_twin_csv(REF_DIR / "harvest-vs-d.csv")
    for ai, deg in enumerate(results.oap_angles_deg):
        ref_h = harv_csv.data[f"harvest_J_{deg}deg"]
        np.testing.assert_allclose(
            results.harvest_j[ai],
            ref_h,
            rtol=1e-4,
            atol=1e-3,
            err_msg=f"harvest_J mismatch at {deg} deg",
        )

    # 2. etx-vs-d.csv and etx-used-vs-d.csv
    etx_csv = read_twin_csv(REF_DIR / "etx-vs-d.csv")
    used_csv = read_twin_csv(REF_DIR / "etx-used-vs-d.csv")
    for bi, beam in enumerate(results.beams_deg):
        for ai, deg in enumerate(results.oap_angles_deg):
            ref_e = etx_csv.data[f"etx_J_{deg}oap_{beam}beam"]
            np.testing.assert_allclose(
                results.etx_j[bi, ai],
                ref_e,
                rtol=5e-3,
                atol=0.01,
                err_msg=f"etx_J mismatch at {deg}oap_{beam}beam",
            )
            ref_u = used_csv.data[f"etx_used_pct_{deg}oap_{beam}beam"]
            _assert_etx_used_parity(
                results.etx_used_pct[bi, ai],
                ref_u,
                results.etx_j[bi, ai],
                f"{deg}oap_{beam}beam",
            )

    # 3. gain-vs-d-{beam}deg.csv + all reach footers
    reaches = results.reaches
    for bi, beam in enumerate(results.beams_deg):
        gain_csv = read_twin_csv(REF_DIR / f"gain-vs-d-{beam}deg.csv")
        for ai, deg in enumerate(results.oap_angles_deg):
            ref_g = gain_csv.data[f"energy_gain_{deg}deg"]
            _assert_gain_parity(results.energy_gain[bi, ai], ref_g, f"gain {deg}oap_{beam}beam")

            # Check reach footers: D0, Policy A, B, C
            checks = [
                ("D0", f"baseline_max_D_m_{deg}deg", reaches.d0_status[ai], float(reaches.d0[ai])),
                ("A", f"optimal_D_m_policyA_{deg}deg", reaches.d1a_status[bi][ai], float(reaches.d1a[bi, ai])),
                ("B", f"optimal_D_m_policyB_{deg}deg", reaches.d1b_status[bi][ai], float(reaches.d1b[bi, ai])),
                ("C", f"optimal_D_m_policyC_{deg}deg", reaches.d1c_status[bi][ai], float(reaches.d1c[bi, ai])),
            ]
            for kind, key, sim_st, sim_val in checks:
                ref_st, ref_val = _parse_reach_footer(gain_csv.top_meta[key])
                assert sim_st == ref_st, f"{beam}deg {key}: status {sim_st} != {ref_st}"
                if ref_val is not None:
                    assert abs(sim_val - ref_val) <= 0.002, (
                        f"{beam}deg {key}: sim={sim_val:.4f} vs ref={ref_val:.3f}"
                    )

    # 4. vcap-4h-{beam}deg.csv
    for bi, beam in enumerate(results.beams_deg):
        vcap_csv = read_twin_csv(REF_DIR / f"vcap-4h-{beam}deg.csv")
        for ai, deg in enumerate(results.oap_angles_deg):
            col_matches = [c for c in vcap_csv.columns if c.startswith(f"vcap_V_{deg}deg_at_")]
            assert len(col_matches) == 1, f"Expected 1 vcap column for {deg}deg in {beam}deg file"
            ref_v = vcap_csv.data[col_matches[0]]
            sim_v = results.vcap_v[bi, ai]
            assert len(sim_v) == len(ref_v)
            diff = np.abs(sim_v - ref_v)
            rms_mv = float(np.sqrt(np.mean(diff * diff)) * 1e3)
            max_mv = float(np.max(diff) * 1e3)
            assert rms_mv <= 5.0, f"vcap {beam}deg {deg}deg: RMS {rms_mv:.3f} mV > 5 mV"
            assert max_mv <= 20.0, f"vcap {beam}deg {deg}deg: max {max_mv:.3f} mV > 20 mV"
