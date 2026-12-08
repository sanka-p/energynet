"""Lane-parallel bisection solver for maximum survivable SSN separation D_aut."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .engine import BatchLaneSpec, run_batch
from .metrics import is_settled
from .optics import etx_lux_at, illuminance_at, receiver_aperture_m2, resolve_two_hop_lux
from .params import ATMEGA328P_STUDY, StudyConfig


@dataclass(frozen=True)
class ReachResult:
    """Result of lane-parallel maximum survivable separation bisection."""

    d_m: np.ndarray  # shape (M,)
    status: tuple[str, ...]  # each in {"converged", "none", ">="}
    outage_pct: np.ndarray  # shape (M,)

    def format_csv(self, idx: int) -> str:
        """Format reach entry matching researchMultiHop.js:survivableCsv."""
        st = self.status[idx]
        val = float(self.d_m[idx])
        if st == "converged":
            return f"{val:.3f}"
        if st == "none":
            return "none"
        return f">={val:.3f}"

    def bar_val(self, idx: int) -> float:
        """Numeric reach value (0.0 for 'none'), matching researchMultiHop.js:survivableBar."""
        if self.status[idx] == "none":
            return 0.0
        return float(self.d_m[idx])


def find_max_survivable_d(
    *,
    oap_half_angle_deg: Sequence[float] | np.ndarray,
    beam_half_angle_deg: Sequence[float] | np.ndarray,
    r_psn_m: Sequence[float] | np.ndarray,
    policy: Sequence[str] | str = "A",
    etx_enabled: Sequence[bool] | np.ndarray | bool = True,
    topology: str = "single_hop",
    relay_fraction: Sequence[float] | np.ndarray | float = 0.5,
    obstacle_height_m: Sequence[float | None] | float | None = None,
    theta_res: Sequence[float] | np.ndarray | float | None = None,
    theta_crit: Sequence[float] | np.ndarray | float | None = None,
    config: StudyConfig = ATMEGA328P_STUDY,
    hours: float | None = None,
    d_min: float | None = None,
    d_max: float | None = None,
    eps_d: float | None = None,
    require_settled: bool = True,
    settle_eps: float | None = None,
) -> ReachResult:
    """Find max survivable single-hop or two-hop separation D for M lanes in parallel.

    Each lane runs the exact bisection probe sequence of etxPolicySim.js:findMaxSurvivableD:
    probe d_min, probe d_max, then bisect [lo, hi] until hi - lo <= eps_d or max_iter.
    """
    oap_arr = np.asarray(oap_half_angle_deg, dtype=np.float64)
    beam_arr = np.asarray(beam_half_angle_deg, dtype=np.float64)
    r_psn_arr = np.asarray(r_psn_m, dtype=np.float64)
    m_lanes = len(oap_arr)
    if len(beam_arr) != m_lanes or len(r_psn_arr) != m_lanes:
        raise ValueError("oap_half_angle_deg, beam_half_angle_deg, and r_psn_m must have equal length")

    if isinstance(policy, str):
        pol_list = [policy] * m_lanes
    else:
        pol_list = list(policy)
        if len(pol_list) != m_lanes:
            raise ValueError("policy length must match lane count")

    etx_arr = np.broadcast_to(np.asarray(etx_enabled, dtype=bool), (m_lanes,)).copy()
    xi_arr = np.broadcast_to(np.asarray(relay_fraction, dtype=np.float64), (m_lanes,)).copy()
    if obstacle_height_m is None or isinstance(obstacle_height_m, (int, float)):
        obs_list: list[float | None] = [
            None if obstacle_height_m is None else float(obstacle_height_m)
        ] * m_lanes
    else:
        obs_list = [None if x is None else float(x) for x in obstacle_height_m]
        if len(obs_list) != m_lanes:
            raise ValueError("obstacle_height_m length must match lane count")
    tres_arr = np.broadcast_to(
        np.asarray(config.theta_res if theta_res is None else theta_res, dtype=np.float64),
        (m_lanes,),
    ).copy()
    tcrit_arr = np.broadcast_to(
        np.asarray(config.theta_crit if theta_crit is None else theta_crit, dtype=np.float64),
        (m_lanes,),
    ).copy()

    sim_hours = config.ss_hours if hours is None else float(hours)
    d_lo_init = config.d_min_m if d_min is None else float(d_min)
    d_hi_init = config.d_max_m if d_max is None else float(d_max)
    tol_d = config.eps_d_m if eps_d is None else float(eps_d)
    s_eps = config.settle_eps_v if settle_eps is None else float(settle_eps)

    rx_ap = receiver_aperture_m2(
        config.ssn_face,
        config.node_model.pv_area_cm2,
        config.node_model.pv_modules,
    )

    # Precompute constant PSN ambient lux per lane (for single-hop)
    psn_lux_all = np.array(
        [
            float(
                illuminance_at(
                    float(r_psn_arr[i]),
                    float(oap_arr[i]),
                    oap_flux_lm=config.oap_flux_lm,
                    oap_y=config.oap_y_m,
                    node_y=config.node_y_m,
                )
            )
            for i in range(m_lanes)
        ],
        dtype=np.float64,
    )

    def _probe(indices: np.ndarray, d_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = len(indices)
        if topology == "two_hop":
            psn_lx = np.empty(k, dtype=np.float64)
            ern_lx = np.empty(k, dtype=np.float64)
            ssn_lx = np.empty(k, dtype=np.float64)
            h1_lx = np.empty(k, dtype=np.float64)
            h2_lx = np.empty(k, dtype=np.float64)
            for pos, li in enumerate(indices):
                li_i = int(li)
                p_l, e_l, s_l, l1, l2 = resolve_two_hop_lux(
                    oap_half_angle_deg=float(oap_arr[li_i]),
                    beam_half_angle_deg=float(beam_arr[li_i]),
                    d_m=float(d_vals[pos]),
                    r_psn_m=float(r_psn_arr[li_i]),
                    relay_fraction=float(xi_arr[li_i]),
                    oap_flux_lm=config.oap_flux_lm,
                    etx_lumen=config.etx_lumen,
                    ern_face=1.0,
                    ssn_face=config.ssn_face,
                    pv_area_cm2=config.node_model.pv_area_cm2,
                    pv_modules=config.node_model.pv_modules,
                    obstacle_height_m=obs_list[li_i],
                    oap_y=config.oap_y_m,
                    node_y=config.node_y_m,
                )
                psn_lx[pos] = p_l
                ern_lx[pos] = e_l
                ssn_lx[pos] = s_l
                h1_lx[pos] = l1
                h2_lx[pos] = l2
            batch_spec = BatchLaneSpec(
                donor_lux=psn_lx,
                ssn_lux=ssn_lx,
                etx_lux=h1_lx,
                donor_face=config.psn_face,
                ssn_face=config.ssn_face,
                topology="two_hop",
                ern_lux=ern_lx,
                ern_face=1.0,
                hop2_etx_lux=h2_lx,
                etx_enabled=etx_arr[indices],
                policy=[pol_list[int(li)] for li in indices],
                theta_res=tres_arr[indices],
                theta_crit=tcrit_arr[indices],
                timing_mode=config.timing_mode,
                n_etx=config.n_etx,
                t_burst_max_s=config.t_burst_max_s,
                p_etx_w=config.p_etx_w,
                hours=sim_hours,
                step_s=config.step_s,
                record_series=require_settled,
                profile=config.profile,
                node_model=config.node_model,
                quirks=config.quirks,
            )
        else:
            ssn_lux = np.empty(k, dtype=np.float64)
            etx_lx = np.empty(k, dtype=np.float64)
            for pos, li in enumerate(indices):
                d_i = float(d_vals[pos])
                ssn_lux[pos] = float(
                    illuminance_at(
                        float(r_psn_arr[li]) + d_i,
                        float(oap_arr[li]),
                        oap_flux_lm=config.oap_flux_lm,
                        oap_y=config.oap_y_m,
                        node_y=config.node_y_m,
                    )
                )
                etx_lx[pos] = float(
                    etx_lux_at(
                        d_i,
                        float(beam_arr[li]),
                        config.etx_lumen,
                        rx_aperture_m2=rx_ap,
                    )
                )
            batch_spec = BatchLaneSpec(
                donor_lux=psn_lux_all[indices],
                ssn_lux=ssn_lux,
                etx_lux=etx_lx,
                donor_face=config.psn_face,
                ssn_face=config.ssn_face,
                etx_enabled=etx_arr[indices],
                policy=[pol_list[int(li)] for li in indices],
                theta_res=tres_arr[indices],
                theta_crit=tcrit_arr[indices],
                timing_mode=config.timing_mode,
                n_etx=config.n_etx,
                t_burst_max_s=config.t_burst_max_s,
                p_etx_w=config.p_etx_w,
                hours=sim_hours,
                step_s=config.step_s,
                record_series=require_settled,
                profile=config.profile,
                node_model=config.node_model,
                quirks=config.quirks,
            )

        summary = run_batch(batch_spec)
        alive = summary.outage_time <= 0.0
        if require_settled and summary.series_v_ssn is not None:
            settled = np.asarray(is_settled(summary.series_v_ssn, settle_eps_v=s_eps), dtype=bool)
            alive = alive & settled
        return alive, summary.outage_pct

    d_out = np.full(m_lanes, d_lo_init, dtype=np.float64)
    status_out: list[str] = ["converged"] * m_lanes
    outage_out = np.zeros(m_lanes, dtype=np.float64)

    all_idx = np.arange(m_lanes, dtype=np.int64)
    alive_min, out_min = _probe(all_idx, np.full(m_lanes, d_lo_init, dtype=np.float64))

    for i in range(m_lanes):
        if not alive_min[i]:
            d_out[i] = d_lo_init
            status_out[i] = "none"
            outage_out[i] = float(out_min[i])

    active = all_idx[alive_min]
    if active.size == 0:
        return ReachResult(d_m=d_out, status=tuple(status_out), outage_pct=outage_out)

    alive_max, out_max = _probe(active, np.full(active.size, d_hi_init, dtype=np.float64))
    for pos, li in enumerate(active):
        if alive_max[pos]:
            d_out[li] = d_hi_init
            status_out[li] = ">="
            outage_out[li] = float(out_max[pos])

    active = active[~alive_max]
    if active.size == 0:
        return ReachResult(d_m=d_out, status=tuple(status_out), outage_pct=outage_out)

    lo = np.full(active.size, d_lo_init, dtype=np.float64)
    hi = np.full(active.size, d_hi_init, dtype=np.float64)
    lo_outage = out_min[active].copy()

    max_iter = min(30, math.ceil(math.log2(max(1.0, (d_hi_init - d_lo_init) / tol_d))) + 2)
    for _ in range(max_iter):
        if float(np.max(hi - lo)) <= tol_d:
            break
        mid = (lo + hi) / 2.0
        alive_mid, out_mid = _probe(active, mid)
        lo = np.where(alive_mid, mid, lo)
        hi = np.where(alive_mid, hi, mid)
        lo_outage = np.where(alive_mid, out_mid, lo_outage)

    for pos, li in enumerate(active):
        d_out[li] = float(lo[pos])
        status_out[li] = "converged"
        outage_out[li] = float(lo_outage[pos])

    return ReachResult(d_m=d_out, status=tuple(status_out), outage_pct=outage_out)
