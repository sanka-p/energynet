"""Step-level oracle verification of scalar.py against Node.js etxPolicySim.js goldens."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from energynet.scalar import run_single_hop_scalar, run_two_hop_scalar

ORACLE_DIR = Path(__file__).resolve().parent / "data" / "oracle"


def _load_cases(filename: str) -> list[dict]:
    payload = json.loads((ORACLE_DIR / filename).read_text(encoding="utf-8"))
    return payload["cases"]


SINGLE_HOP_CASES = _load_cases("linklevel_single_hop.json")
TWO_HOP_CASES = _load_cases("linklevel_two_hop.json")


@pytest.mark.parametrize("case", SINGLE_HOP_CASES, ids=[c["id"] for c in SINGLE_HOP_CASES])
def test_single_hop_scalar_matches_js_oracle(case: dict) -> None:
    p = case["params"]
    res = run_single_hop_scalar(
        oap_half_angle_deg=p["oapHalfAngleDeg"],
        beam_half_angle_deg=p["beamHalfAngleDeg"],
        d_m=p["overrideL"],
        r_psn_m=case["resolvedRPsn"],
        oap_flux_lm=case["oapFluxLm"],
        policy=p["policy"],
        theta_res=p["thetaRes"],
        theta_crit=p["thetaCrit"],
        hours=p["hours"],
        etx_enabled=p["etxEnabled"],
        timing_mode=p["timingMode"],
        n_etx=p.get("nEtx", 6),
        p_etx_w=p["elecPowerMw"] / 1000.0,
        series_dt_override=p.get("seriesDtOverride"),
    )

    exp = case["result"]
    exp_ssn = exp["ssn"]
    exp_psn = exp["psn"]

    # Check SSN summary fields to rel 1e-9
    assert res.ssn.duration == pytest.approx(exp_ssn["duration"], rel=1e-9, abs=1e-12)
    assert res.ssn.e_harvested == pytest.approx(exp_ssn["eHarvested"], rel=1e-9, abs=1e-12)
    assert res.ssn.e_local == pytest.approx(exp_ssn["eLocal"], rel=1e-9, abs=1e-12)
    assert res.ssn.e_etx_received == pytest.approx(exp_ssn["eEtxReceived"], rel=1e-9, abs=1e-12)
    assert res.ssn.e_wasted == pytest.approx(exp_ssn["eWasted"], rel=1e-9, abs=1e-12)
    assert res.ssn.e_accumulated == pytest.approx(exp_ssn["eAccumulated"], rel=1e-9, abs=1e-12)
    assert res.ssn.outage_count == exp_ssn["outageCount"]
    assert res.ssn.outage_time == pytest.approx(exp_ssn["outageTime"], rel=1e-9, abs=1e-12)
    if exp_ssn["firstOutageT"] is None:
        assert res.ssn.first_outage_t is None
    else:
        assert res.ssn.first_outage_t == pytest.approx(exp_ssn["firstOutageT"], rel=1e-9, abs=1e-12)
    assert res.ssn.data_slots == exp_ssn["dataSlots"]
    assert res.ssn.data_missed == exp_ssn["dataMissed"]
    assert res.ssn.v_mean == pytest.approx(exp_ssn["vMean"], rel=1e-9, abs=1e-12)
    assert res.ssn.v_lo == pytest.approx(exp_ssn["vLo"], rel=1e-9, abs=1e-12)
    assert res.ssn.v_hi == pytest.approx(exp_ssn["vHi"], rel=1e-9, abs=1e-12)
    assert res.ssn.avg_illum_eff == pytest.approx(exp_ssn["avgIllumEff"], rel=1e-9, abs=1e-12)

    # Check PSN summary fields
    psn = res.donors[0]
    assert psn.e_etx_sent == pytest.approx(exp_psn["eEtxSent"], rel=1e-9, abs=1e-12)
    assert psn.etx_bursts == exp_psn["etxBursts"]
    assert psn.outage_time == pytest.approx(exp_psn["outageTime"], rel=1e-9, abs=1e-12)

    # Check decimated V_Cap series against JS trace
    exp_t = np.asarray(exp["series_t"], dtype=np.float64)
    exp_v_ssn = np.asarray(exp["series_v_ssn"], dtype=np.float64)
    exp_v_psn = np.asarray(exp["series_v_psn"], dtype=np.float64)

    stride = len(res.series_t) // len(exp_t)
    # Match by exact timestamp lookup
    idx = np.searchsorted(res.series_t, exp_t)
    np.testing.assert_allclose(res.series_t[idx], exp_t, atol=1e-12)
    np.testing.assert_allclose(res.series_v_ssn[idx], exp_v_ssn, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(res.series_v_donors[0, idx], exp_v_psn, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("case", TWO_HOP_CASES, ids=[c["id"] for c in TWO_HOP_CASES])
def test_two_hop_scalar_matches_js_oracle(case: dict) -> None:
    p = case["params"]
    obs = p.get("obstacle")
    obs_h = obs["heightM"] if obs else None
    res = run_two_hop_scalar(
        oap_half_angle_deg=p["oapHalfAngleDeg"],
        beam_half_angle_deg=p["beamHalfAngleDeg"],
        d_m=p["overrideL"],
        r_psn_m=case["resolvedRPsn"],
        relay_fraction=p.get("relayFraction", 0.5),
        obstacle_height_m=obs_h,
        oap_flux_lm=case["oapFluxLm"],
        policy=p["policy"],
        theta_res=p["thetaRes"],
        theta_crit=p["thetaCrit"],
        hours=p["hours"],
        etx_enabled=p["etxEnabled"],
        timing_mode=p["timingMode"],
        n_etx=p.get("nEtx", 6),
        p_etx_w=p["elecPowerMw"] / 1000.0,
        series_dt_override=p.get("seriesDtOverride"),
    )

    exp = case["result"]
    for node_res, exp_node, label in (
        (res.ssn, exp["ssn"], "ssn"),
        (res.donors[0], exp["psn"], "psn"),
        (res.ern, exp["ern"], "ern"),
    ):
        assert node_res is not None
        assert node_res.e_harvested == pytest.approx(exp_node["eHarvested"], rel=1e-9, abs=1e-12), label
        assert node_res.e_etx_sent == pytest.approx(exp_node["eEtxSent"], rel=1e-9, abs=1e-12), label
        assert node_res.e_etx_received == pytest.approx(exp_node["eEtxReceived"], rel=1e-9, abs=1e-12), label
        assert node_res.e_accumulated == pytest.approx(exp_node["eAccumulated"], rel=1e-9, abs=1e-12), label
        assert node_res.outage_time == pytest.approx(exp_node["outageTime"], rel=1e-9, abs=1e-12), label
        assert node_res.v_mean == pytest.approx(exp_node["vMean"], rel=1e-9, abs=1e-12), label

    exp_t = np.asarray(exp["series_t"], dtype=np.float64)
    idx = np.searchsorted(res.series_t, exp_t)
    np.testing.assert_allclose(res.series_t[idx], exp_t, atol=1e-12)
    np.testing.assert_allclose(res.series_v_ssn[idx], np.asarray(exp["series_v_ssn"]), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(res.series_v_donors[0, idx], np.asarray(exp["series_v_psn"]), rtol=1e-9, atol=1e-12)
    assert res.series_v_ern is not None
    np.testing.assert_allclose(res.series_v_ern[idx], np.asarray(exp["series_v_ern"]), rtol=1e-9, atol=1e-12)
