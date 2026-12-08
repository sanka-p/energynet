"""Equivalence tests between the vectorized engine and the pure-Python scalar oracle."""

from __future__ import annotations

import numpy as np
import pytest

from energynet.engine import BatchLaneSpec, run_batch
from energynet.optics import (
    etx_lux_at,
    illuminance_at,
    receiver_aperture_m2,
    resolve_two_hop_lux,
    solve_offset_for_illum,
)
from energynet.params import TwinQuirks
from energynet.scalar import ScalarLaneSpec, run_scalar_lane


def _assert_lane_matches_scalar(summary, lane_idx: int, scalar_res, rtol: float = 1e-9) -> None:
    s = scalar_res.ssn
    assert summary.duration[lane_idx] == pytest.approx(s.duration, rel=rtol, abs=1e-12)
    assert summary.e_harvested[lane_idx] == pytest.approx(s.e_harvested, rel=rtol, abs=1e-12)
    assert summary.e_local[lane_idx] == pytest.approx(s.e_local, rel=rtol, abs=1e-12)
    assert summary.e_etx_received[lane_idx] == pytest.approx(s.e_etx_received, rel=rtol, abs=1e-12)
    assert summary.e_wasted[lane_idx] == pytest.approx(s.e_wasted, rel=rtol, abs=1e-12)
    assert summary.e_utilized[lane_idx] == pytest.approx(s.e_utilized, rel=rtol, abs=1e-12)
    assert summary.e_accumulated[lane_idx] == pytest.approx(s.e_accumulated, rel=rtol, abs=1e-12)
    assert int(summary.outage_count[lane_idx]) == s.outage_count
    assert summary.outage_time[lane_idx] == pytest.approx(s.outage_time, rel=rtol, abs=1e-12)
    assert summary.outage_pct[lane_idx] == pytest.approx(s.outage_pct, rel=rtol, abs=1e-12)
    if s.first_outage_t is None:
        assert np.isnan(summary.first_outage_t[lane_idx])
    else:
        assert summary.first_outage_t[lane_idx] == pytest.approx(s.first_outage_t, rel=rtol, abs=1e-12)
    assert int(summary.data_slots[lane_idx]) == s.data_slots
    assert int(summary.data_missed[lane_idx]) == s.data_missed
    assert summary.v_mean[lane_idx] == pytest.approx(s.v_mean, rel=rtol, abs=1e-12)
    assert summary.v_std[lane_idx] == pytest.approx(s.v_std, rel=1e-7, abs=1e-10)
    assert summary.v_lo[lane_idx] == pytest.approx(s.v_lo, rel=rtol, abs=1e-12)
    assert summary.v_hi[lane_idx] == pytest.approx(s.v_hi, rel=rtol, abs=1e-12)
    assert summary.avg_illum[lane_idx] == pytest.approx(s.avg_illum, rel=rtol, abs=1e-12)
    assert summary.avg_illum_eff[lane_idx] == pytest.approx(s.avg_illum_eff, rel=rtol, abs=1e-12)
    assert summary.illum_gain_pct[lane_idx] == pytest.approx(s.illum_gain_pct, rel=rtol, abs=1e-12)

    for k, d_sum in enumerate(scalar_res.donors):
        assert summary.donor_e_etx_sent[lane_idx, k] == pytest.approx(d_sum.e_etx_sent, rel=rtol, abs=1e-12)
        assert summary.donor_e_harvested[lane_idx, k] == pytest.approx(d_sum.e_harvested, rel=rtol, abs=1e-12)
        assert summary.donor_e_wasted[lane_idx, k] == pytest.approx(d_sum.e_wasted, rel=rtol, abs=1e-12)
        assert summary.donor_outage_time[lane_idx, k] == pytest.approx(d_sum.outage_time, rel=rtol, abs=1e-12)
        assert int(summary.donor_etx_bursts[lane_idx, k]) == d_sum.etx_bursts

    assert summary.series_t is not None and summary.series_v_ssn is not None
    np.testing.assert_allclose(summary.series_t, scalar_res.series_t, rtol=rtol, atol=1e-12)
    np.testing.assert_allclose(summary.series_v_ssn[lane_idx], scalar_res.series_v_ssn, rtol=rtol, atol=1e-12)


@pytest.mark.parametrize("timing_mode", ["derived", "fixed"])
@pytest.mark.parametrize(
    "quirks",
    [
        TwinQuirks(burst_carryover=True, bill_locked_donor=True),
        TwinQuirks(burst_carryover=False, bill_locked_donor=False),
    ],
)
def test_single_donor_equivalence_mixed_lanes(timing_mode: str, quirks: TwinQuirks) -> None:
    """Test 12 diverse single-donor lanes across policies A/B/C, ETX on/off, and OAP angles."""
    rng = np.random.default_rng(42)
    oap_angles = [10, 15, 20, 30, 45, 60]
    beams = [5, 10, 15, 20, 30]
    policies = ["A", "B", "C"]
    ap = receiver_aperture_m2(1.0)

    n_lanes = 12
    donor_lux = np.zeros(n_lanes)
    ssn_lux = np.zeros(n_lanes)
    etx_lux = np.zeros(n_lanes)
    ssn_face = np.ones(n_lanes)
    etx_enabled = np.zeros(n_lanes, dtype=bool)
    pols: list[str] = []
    theta_res = np.full(n_lanes, 0.5)
    theta_crit = np.full(n_lanes, 0.2)

    for i in range(n_lanes):
        oap = oap_angles[i % len(oap_angles)]
        beam = beams[int(rng.integers(0, len(beams)))]
        r_psn = solve_offset_for_illum(oap, 800.0, oap_flux_lm=10500.0).r
        d_m = float(rng.uniform(0.1, 1.5))
        donor_lux[i] = illuminance_at(r_psn, oap, oap_flux_lm=10500.0)
        ssn_lux[i] = illuminance_at(r_psn + d_m, oap, oap_flux_lm=10500.0)
        etx_lux[i] = etx_lux_at(d_m, beam, 2.39, rx_aperture_m2=ap)
        etx_enabled[i] = (i % 4) != 0
        pols.append(policies[i % 3])
        if i == 11:
            # Lux-specified PoC-like single-donor lane with shadowed SSN
            donor_lux[i] = 1000.0
            ssn_lux[i] = 150.0
            ssn_face[i] = 0.394
            etx_lux[i] = etx_lux_at(0.15, 15.0, 2.39, rx_aperture_m2=0.0)
            etx_enabled[i] = True

    hours = 12.0
    batch = run_batch(
        BatchLaneSpec(
            donor_lux=donor_lux,
            ssn_lux=ssn_lux,
            etx_lux=etx_lux,
            ssn_face=ssn_face,
            etx_enabled=etx_enabled,
            policy=pols,
            theta_res=theta_res,
            theta_crit=theta_crit,
            timing_mode=timing_mode,
            hours=hours,
            quirks=quirks,
        ),
        backend="vector",
    )

    for i in range(n_lanes):
        sca = run_scalar_lane(
            ScalarLaneSpec(
                donor_lux=(float(donor_lux[i]),),
                donor_face=(1.0,),
                etx_lux_per_donor=(float(etx_lux[i]),),
                ssn_lux=float(ssn_lux[i]),
                ssn_face=float(ssn_face[i]),
                etx_enabled=bool(etx_enabled[i]),
                policy=pols[i],
                theta_res=float(theta_res[i]),
                theta_crit=float(theta_crit[i]),
                timing_mode=timing_mode,
                hours=hours,
                quirks=quirks,
            )
        )
        _assert_lane_matches_scalar(batch, i, sca)


@pytest.mark.parametrize("timing_mode", ["derived", "fixed"])
@pytest.mark.parametrize(
    "quirks",
    [
        TwinQuirks(burst_carryover=True, bill_locked_donor=True),
        TwinQuirks(burst_carryover=False, bill_locked_donor=False),
    ],
)
def test_two_hop_and_obstacle_equivalence(timing_mode: str, quirks: TwinQuirks) -> None:
    """Verify vectorized two-hop (clear + 0.3m/0.6m obstacle) lanes match scalar oracle to rel 1e-9."""
    configs = [
        (10, 5, 0.26, 0.3, None, "A", True),
        (10, 5, 0.26, 0.8, None, "B", True),
        (15, 5, 0.46, 0.3, 0.3, "A", True),
        (15, 5, 0.46, 0.3, 0.6, "A", True),
        (20, 10, 0.65, 0.5, None, "C", True),
        (30, 15, 1.10, 0.7, 0.3, "A", False),
    ]
    n_lanes = len(configs)
    psn_lx = np.empty(n_lanes)
    ern_lx = np.empty(n_lanes)
    ssn_lx = np.empty(n_lanes)
    h1_lx = np.empty(n_lanes)
    h2_lx = np.empty(n_lanes)
    etx_en = np.empty(n_lanes, dtype=bool)
    pols: list[str] = []

    for i, (oap, beam, d_m, xi, obs_h, pol, en) in enumerate(configs):
        r_psn = solve_offset_for_illum(oap, 800.0, oap_flux_lm=10500.0).r
        p_l, e_l, s_l, l1, l2 = resolve_two_hop_lux(
            oap_half_angle_deg=oap,
            beam_half_angle_deg=beam,
            d_m=d_m,
            r_psn_m=r_psn,
            relay_fraction=xi,
            obstacle_height_m=obs_h,
        )
        psn_lx[i], ern_lx[i], ssn_lx[i], h1_lx[i], h2_lx[i] = p_l, e_l, s_l, l1, l2
        etx_en[i] = en
        pols.append(pol)

    hours = 8.0
    batch = run_batch(
        BatchLaneSpec(
            donor_lux=psn_lx,
            ssn_lux=ssn_lx,
            etx_lux=h1_lx,
            topology="two_hop",
            ern_lux=ern_lx,
            hop2_etx_lux=h2_lx,
            etx_enabled=etx_en,
            policy=pols,
            theta_res=0.5,
            theta_crit=0.2,
            timing_mode=timing_mode,
            hours=hours,
            quirks=quirks,
        ),
        backend="vector",
    )

    for i in range(n_lanes):
        sca = run_scalar_lane(
            ScalarLaneSpec(
                donor_lux=(float(psn_lx[i]),),
                donor_face=(1.0,),
                etx_lux_per_donor=(float(h1_lx[i]),),
                ssn_lux=float(ssn_lx[i]),
                ssn_face=1.0,
                topology="two_hop",
                ern_lux=float(ern_lx[i]),
                ern_face=1.0,
                hop2_etx_lux=float(h2_lx[i]),
                etx_enabled=bool(etx_en[i]),
                policy=pols[i],
                theta_res=0.5,
                theta_crit=0.2,
                timing_mode=timing_mode,
                hours=hours,
                quirks=quirks,
            )
        )
        _assert_lane_matches_scalar(batch, i, sca)
        assert sca.ern is not None and batch.ern_e_etx_sent is not None
        assert batch.ern_e_etx_sent[i] == pytest.approx(sca.ern.e_etx_sent, rel=1e-9, abs=1e-12)
        assert batch.ern_e_etx_received[i] == pytest.approx(sca.ern.e_etx_received, rel=1e-9, abs=1e-12)
        assert batch.ern_outage_time[i] == pytest.approx(sca.ern.outage_time, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("concurrent", [True, False])
@pytest.mark.parametrize("timing_mode", ["derived", "fixed"])
def test_two_donor_poc_equivalence(concurrent: bool, timing_mode: str) -> None:
    """Verify K=2 donor PoC lanes (concurrent and serialized) match scalar oracle."""
    etx_pt = float(etx_lux_at(0.15, 15.0, 2.39, rx_aperture_m2=0.0))
    donor_lux = np.array([[1000.0, 1000.0], [1000.0, 800.0], [1000.0, 1000.0]])
    ssn_lux = np.array([150.0, 150.0, 150.0])
    etx_lux = np.array([[etx_pt, etx_pt], [etx_pt, etx_pt * 0.8], [etx_pt, etx_pt]])
    etx_enabled = np.array([True, True, False])
    hours = 12.0

    batch = run_batch(
        BatchLaneSpec(
            donor_lux=donor_lux,
            ssn_lux=ssn_lux,
            etx_lux=etx_lux,
            ssn_face=0.394,
            donors_concurrent=concurrent,
            etx_enabled=etx_enabled,
            policy="A",
            timing_mode=timing_mode,
            hours=hours,
        ),
        backend="vector",
    )
    for i in range(3):
        sca = run_scalar_lane(
            ScalarLaneSpec(
                donor_lux=(float(donor_lux[i, 0]), float(donor_lux[i, 1])),
                donor_face=(1.0, 1.0),
                etx_lux_per_donor=(float(etx_lux[i, 0]), float(etx_lux[i, 1])),
                ssn_lux=float(ssn_lux[i]),
                ssn_face=0.394,
                donors_concurrent=concurrent,
                etx_enabled=bool(etx_enabled[i]),
                policy="A",
                timing_mode=timing_mode,
                hours=hours,
            )
        )
        _assert_lane_matches_scalar(batch, i, sca)


@pytest.mark.parametrize("timing_mode", ["derived", "fixed"])
@pytest.mark.parametrize(
    "quirks",
    [
        TwinQuirks(burst_carryover=True, bill_locked_donor=True),
        TwinQuirks(burst_carryover=False, bill_locked_donor=False),
    ],
)
def test_two_hop_and_obstacle_equivalence(timing_mode: str, quirks: TwinQuirks) -> None:
    """Verify vectorized two-hop (clear + 0.3m/0.6m obstacle) lanes match scalar oracle to rel 1e-9."""
    configs = [
        (10, 5, 0.26, 0.3, None, "A", True),
        (10, 5, 0.26, 0.8, None, "B", True),
        (15, 5, 0.46, 0.3, 0.3, "A", True),
        (15, 5, 0.46, 0.3, 0.6, "A", True),
        (20, 10, 0.65, 0.5, None, "C", True),
        (30, 15, 1.10, 0.7, 0.3, "A", False),
    ]
    n_lanes = len(configs)
    psn_lx = np.empty(n_lanes)
    ern_lx = np.empty(n_lanes)
    ssn_lx = np.empty(n_lanes)
    h1_lx = np.empty(n_lanes)
    h2_lx = np.empty(n_lanes)
    etx_en = np.empty(n_lanes, dtype=bool)
    pols: list[str] = []

    for i, (oap, beam, d_m, xi, obs_h, pol, en) in enumerate(configs):
        r_psn = solve_offset_for_illum(oap, 800.0, oap_flux_lm=10500.0).r
        p_l, e_l, s_l, l1, l2 = resolve_two_hop_lux(
            oap_half_angle_deg=oap,
            beam_half_angle_deg=beam,
            d_m=d_m,
            r_psn_m=r_psn,
            relay_fraction=xi,
            obstacle_height_m=obs_h,
        )
        psn_lx[i], ern_lx[i], ssn_lx[i], h1_lx[i], h2_lx[i] = p_l, e_l, s_l, l1, l2
        etx_en[i] = en
        pols.append(pol)

    hours = 8.0
    batch = run_batch(
        BatchLaneSpec(
            donor_lux=psn_lx,
            ssn_lux=ssn_lx,
            etx_lux=h1_lx,
            topology="two_hop",
            ern_lux=ern_lx,
            hop2_etx_lux=h2_lx,
            etx_enabled=etx_en,
            policy=pols,
            theta_res=0.5,
            theta_crit=0.2,
            timing_mode=timing_mode,
            hours=hours,
            quirks=quirks,
        ),
        backend="vector",
    )

    for i in range(n_lanes):
        sca = run_scalar_lane(
            ScalarLaneSpec(
                donor_lux=(float(psn_lx[i]),),
                donor_face=(1.0,),
                etx_lux_per_donor=(float(h1_lx[i]),),
                ssn_lux=float(ssn_lx[i]),
                ssn_face=1.0,
                topology="two_hop",
                ern_lux=float(ern_lx[i]),
                ern_face=1.0,
                hop2_etx_lux=float(h2_lx[i]),
                etx_enabled=bool(etx_en[i]),
                policy=pols[i],
                theta_res=0.5,
                theta_crit=0.2,
                timing_mode=timing_mode,
                hours=hours,
                quirks=quirks,
            )
        )
        _assert_lane_matches_scalar(batch, i, sca)
        assert sca.ern is not None and batch.ern_e_etx_sent is not None
        assert batch.ern_e_etx_sent[i] == pytest.approx(sca.ern.e_etx_sent, rel=1e-9, abs=1e-12)
        assert batch.ern_e_etx_received[i] == pytest.approx(sca.ern.e_etx_received, rel=1e-9, abs=1e-12)
        assert batch.ern_outage_time[i] == pytest.approx(sca.ern.outage_time, rel=1e-9, abs=1e-12)
