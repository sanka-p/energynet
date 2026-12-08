"""Two-hop NPJ paper experiments: relay reach ratio (Fig. 13), obstacle (Fig. 14), and relay gain G_MH."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .. import __version__
from ..engine import BatchLaneSpec, run_batch
from ..io import load_npz_cache, save_npz_cache
from ..metrics import energy_gain
from ..optics import etx_lux_at, illuminance_at, receiver_aperture_m2, resolve_two_hop_lux
from ..params import ATMEGA328P_STUDY, StudyConfig
from ..reach import find_max_survivable_d
from .single_hop import compute_geometry

REACH_XI: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
OBSTACLE_HEIGHTS_M: tuple[float, ...] = (0.3, 0.6)
OBSTACLE_D_FACTORS: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5)
OBSTACLE_XI: tuple[float, ...] = (0.3, 0.5, 0.7)
OBSTACLE_GAIN_FLOOR_FRAC: float = 0.1
UPLIFT_D2_PROBE_XI: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8)
UPLIFT_PIN_EPS: float = 0.02
RELAY_GAIN_XI_POINTS: int = 100


@dataclass(frozen=True)
class ReachRatioResults:
    """Two-hop vs single-hop autonomous reach D2(xi) / D1 across beams, OAP angles, and xi."""

    beams_deg: tuple[int, ...]
    oap_angles_deg: tuple[int, ...]
    xi_values: np.ndarray  # (n_xi,)
    d0: np.ndarray  # (n_oap,) extra output: ambient-only reach
    d0_status: tuple[str, ...]
    d1: np.ndarray  # (n_beam, n_oap)
    d1_status: tuple[tuple[str, ...], ...]
    d2: np.ndarray  # (n_beam, n_oap, n_xi)
    d2_status: tuple[tuple[tuple[str, ...], ...], ...]
    rho: np.ndarray  # (n_beam, n_oap, n_xi) = D2 / D1
    best_xi: np.ndarray  # (n_beam, n_oap)
    best_rho: np.ndarray  # (n_beam, n_oap)


@dataclass(frozen=True)
class ObstacleResults:
    """Obstacle study across partition heights, beams, OAP angles, and D/D1 factors."""

    heights_m: tuple[float, ...]
    beams_deg: tuple[int, ...]
    oap_angles_deg: tuple[int, ...]
    d_factors: np.ndarray  # (n_k,)
    xi_probed: np.ndarray  # (n_xi,)
    d1: np.ndarray  # (n_beam, n_oap)
    # Per (height, beam, oap, k) arrays:
    d_m: np.ndarray  # (n_h, n_beam, n_oap, n_k)
    xi_star: np.ndarray  # (n_h, n_beam, n_oap, n_k)
    outage_none_pct: np.ndarray  # (n_h, n_beam, n_oap, n_k)
    outage_2hop_pct: np.ndarray  # (n_h, n_beam, n_oap, n_k)
    outage_1hop_free_pct: np.ndarray  # (n_h, n_beam, n_oap, n_k)
    e_acc_none_j: np.ndarray  # (n_h, n_beam, n_oap, n_k)
    e_acc_2hop_j: np.ndarray  # (n_h, n_beam, n_oap, n_k)
    e_acc_1hop_free_j: np.ndarray  # (n_h, n_beam, n_oap, n_k)
    # Per (height, beam, oap) summary arrays (matching obstacle-summary-*.csv):
    g_obs_at_d1_pct: np.ndarray  # (n_h, n_beam, n_oap), NaN where none.e == 0
    peak_gain_pct: np.ndarray  # (n_h, n_beam, n_oap)
    peak_gain_at_m: np.ndarray  # (n_h, n_beam, n_oap)
    peak_outage_drop_pp: np.ndarray  # (n_h, n_beam, n_oap)
    peak_outage_drop_at_m: np.ndarray  # (n_h, n_beam, n_oap)


@dataclass(frozen=True)
class RelayGainResults:
    """Older relay-position metric G_MH(xi) = E_acc(2hop) / E_acc(1hop) at pin D2."""

    beams_deg: tuple[int, ...]
    oap_angles_deg: tuple[int, ...]
    xi_grid: np.ndarray  # (n_pts,)
    pin_d_m: np.ndarray  # (n_beam, n_oap)
    degenerate: np.ndarray  # (n_beam, n_oap) bool
    g_mh: np.ndarray  # (n_beam, n_oap, n_pts)


@dataclass(frozen=True)
class TwoHopResults:
    """Complete Phase 2 two-hop dataset."""

    config: StudyConfig
    reach_ratio: ReachRatioResults
    obstacle: ObstacleResults
    relay_gain: RelayGainResults


def _encode_st(arr: Sequence[str]) -> np.ndarray:
    m = {"converged": 0, "none": 1, ">=": 2}
    return np.asarray([m[s] for s in arr], dtype=np.int8)


def _decode_st(arr: np.ndarray) -> tuple[str, ...]:
    rev = {0: "converged", 1: "none", 2: ">="}
    return tuple(rev[int(x)] for x in arr)


def solve_reach_ratio(
    config: StudyConfig = ATMEGA328P_STUDY,
    *,
    beams_deg: Sequence[int] | None = None,
    oap_angles_deg: Sequence[int] | None = None,
    xi_values: Sequence[float] = REACH_XI,
    use_cache: bool = True,
    cache_dir: Path | None = None,
) -> ReachRatioResults:
    """Solve D0, D1, and D2(xi) across beams, OAP angles, and relay positions xi."""
    beams = tuple(config.etx_beams_deg if beams_deg is None else beams_deg)
    angles = tuple(config.oap_angles_deg if oap_angles_deg is None else oap_angles_deg)
    xi_arr = np.asarray(xi_values, dtype=np.float64)

    is_full = (
        beams == tuple(config.etx_beams_deg)
        and angles == tuple(config.oap_angles_deg)
        and len(xi_arr) == len(REACH_XI)
        and np.allclose(xi_arr, REACH_XI)
    )
    cache_key = config.config_hash(__version__)
    if use_cache and is_full:
        cached = load_npz_cache("two_hop_reach_ratio", cache_key, cache_dir=cache_dir)
        if cached is not None:
            d1_st = tuple(_decode_st(row) for row in cached["d1_status"])
            d2_st = tuple(
                tuple(_decode_st(row) for row in mat) for mat in cached["d2_status"]
            )
            return ReachRatioResults(
                beams_deg=tuple(int(x) for x in cached["beams_deg"]),
                oap_angles_deg=tuple(int(x) for x in cached["oap_angles_deg"]),
                xi_values=cached["xi_values"],
                d0=cached["d0"],
                d0_status=_decode_st(cached["d0_status"]),
                d1=cached["d1"],
                d1_status=d1_st,
                d2=cached["d2"],
                d2_status=d2_st,
                rho=cached["rho"],
                best_xi=cached["best_xi"],
                best_rho=cached["best_rho"],
            )

    geom = compute_geometry(config, angles)
    n_beam = len(beams)
    n_oap = len(angles)
    n_xi = len(xi_arr)

    # 1. Single-hop batch: D0 (n_oap) + D1 (n_beam * n_oap)
    sh_oap: list[float] = []
    sh_beam: list[float] = []
    sh_rpsn: list[float] = []
    sh_etx: list[bool] = []
    for deg in angles:
        sh_oap.append(float(deg))
        sh_beam.append(float(beams[0]))
        sh_rpsn.append(geom[deg].r)
        sh_etx.append(False)
    for beam in beams:
        for deg in angles:
            sh_oap.append(float(deg))
            sh_beam.append(float(beam))
            sh_rpsn.append(geom[deg].r)
            sh_etx.append(True)

    sh_res = find_max_survivable_d(
        oap_half_angle_deg=sh_oap,
        beam_half_angle_deg=sh_beam,
        r_psn_m=sh_rpsn,
        policy="A",
        etx_enabled=sh_etx,
        topology="single_hop",
        theta_res=0.0,
        theta_crit=config.theta_crit,
        config=config,
        require_settled=True,
    )

    d0 = sh_res.d_m[:n_oap].copy()
    d0_status = tuple(sh_res.status[:n_oap])
    d1 = sh_res.d_m[n_oap:].reshape(n_beam, n_oap).copy()
    d1_status = tuple(
        tuple(sh_res.status[n_oap + bi * n_oap : n_oap + (bi + 1) * n_oap])
        for bi in range(n_beam)
    )

    # 2. Two-hop batch: all (beam, oap, xi) in ONE lane-parallel bisection
    th_oap: list[float] = []
    th_beam: list[float] = []
    th_rpsn: list[float] = []
    th_xi: list[float] = []
    for beam in beams:
        for deg in angles:
            r_p = geom[deg].r
            for xi in xi_arr:
                th_oap.append(float(deg))
                th_beam.append(float(beam))
                th_rpsn.append(r_p)
                th_xi.append(float(xi))

    th_res = find_max_survivable_d(
        oap_half_angle_deg=th_oap,
        beam_half_angle_deg=th_beam,
        r_psn_m=th_rpsn,
        policy="A",
        etx_enabled=True,
        topology="two_hop",
        relay_fraction=th_xi,
        theta_res=0.0,
        theta_crit=config.theta_crit,
        config=config,
        require_settled=True,
    )

    d2 = th_res.d_m.reshape(n_beam, n_oap, n_xi).copy()
    d2_status_list: list[tuple[tuple[str, ...], ...]] = []
    idx_c = 0
    for _ in range(n_beam):
        beam_rows: list[tuple[str, ...]] = []
        for _ in range(n_oap):
            beam_rows.append(tuple(th_res.status[idx_c : idx_c + n_xi]))
            idx_c += n_xi
        d2_status_list.append(tuple(beam_rows))
    d2_status = tuple(d2_status_list)

    rho = np.where(d1[:, :, None] > 0.0, d2 / np.where(d1[:, :, None] > 0.0, d1[:, :, None], 1.0), np.nan)
    best_idx = np.argmax(d2, axis=-1)
    best_xi = xi_arr[best_idx]
    best_rho = np.take_along_axis(rho, best_idx[:, :, None], axis=-1)[:, :, 0]

    out = ReachRatioResults(
        beams_deg=beams,
        oap_angles_deg=angles,
        xi_values=xi_arr,
        d0=d0,
        d0_status=d0_status,
        d1=d1,
        d1_status=d1_status,
        d2=d2,
        d2_status=d2_status,
        rho=rho,
        best_xi=best_xi,
        best_rho=best_rho,
    )

    if use_cache and is_full:
        save_npz_cache(
            "two_hop_reach_ratio",
            cache_key,
            {
                "beams_deg": np.asarray(beams, dtype=np.int32),
                "oap_angles_deg": np.asarray(angles, dtype=np.int32),
                "xi_values": xi_arr,
                "d0": d0,
                "d0_status": _encode_st(d0_status),
                "d1": d1,
                "d1_status": np.stack([_encode_st(r) for r in d1_status], axis=0),
                "d2": d2,
                "d2_status": np.stack(
                    [np.stack([_encode_st(r) for r in mat], axis=0) for mat in d2_status], axis=0
                ),
                "rho": rho,
                "best_xi": best_xi,
                "best_rho": best_rho,
            },
            cache_dir=cache_dir,
        )

    return out


def run_obstacle_study(
    config: StudyConfig = ATMEGA328P_STUDY,
    *,
    d1_table: np.ndarray | None = None,
    heights_m: Sequence[float] = OBSTACLE_HEIGHTS_M,
    beams_deg: Sequence[int] | None = None,
    oap_angles_deg: Sequence[int] | None = None,
    d_factors: Sequence[float] = OBSTACLE_D_FACTORS,
    xi_probed: Sequence[float] = OBSTACLE_XI,
    use_cache: bool = True,
    cache_dir: Path | None = None,
) -> ObstacleResults:
    """Run the two-hop obstacle study (Sec. 5.1.3, Fig. 14) with batched 168 h lanes."""
    heights = tuple(float(h) for h in heights_m)
    beams = tuple(config.etx_beams_deg if beams_deg is None else beams_deg)
    angles = tuple(config.oap_angles_deg if oap_angles_deg is None else oap_angles_deg)
    k_arr = np.asarray(d_factors, dtype=np.float64)
    xi_arr = np.asarray(xi_probed, dtype=np.float64)

    is_full = (
        heights == OBSTACLE_HEIGHTS_M
        and beams == tuple(config.etx_beams_deg)
        and angles == tuple(config.oap_angles_deg)
        and np.allclose(k_arr, OBSTACLE_D_FACTORS)
        and np.allclose(xi_arr, OBSTACLE_XI)
    )
    cache_key = config.config_hash(__version__)
    if use_cache and is_full:
        cached = load_npz_cache("two_hop_obstacle", cache_key, cache_dir=cache_dir)
        if cached is not None:
            return ObstacleResults(
                heights_m=tuple(float(x) for x in cached["heights_m"]),
                beams_deg=tuple(int(x) for x in cached["beams_deg"]),
                oap_angles_deg=tuple(int(x) for x in cached["oap_angles_deg"]),
                d_factors=cached["d_factors"],
                xi_probed=cached["xi_probed"],
                d1=cached["d1"],
                d_m=cached["d_m"],
                xi_star=cached["xi_star"],
                outage_none_pct=cached["outage_none_pct"],
                outage_2hop_pct=cached["outage_2hop_pct"],
                outage_1hop_free_pct=cached["outage_1hop_free_pct"],
                e_acc_none_j=cached["e_acc_none_j"],
                e_acc_2hop_j=cached["e_acc_2hop_j"],
                e_acc_1hop_free_j=cached["e_acc_1hop_free_j"],
                g_obs_at_d1_pct=cached["g_obs_at_d1_pct"],
                peak_gain_pct=cached["peak_gain_pct"],
                peak_gain_at_m=cached["peak_gain_at_m"],
                peak_outage_drop_pp=cached["peak_outage_drop_pp"],
                peak_outage_drop_at_m=cached["peak_outage_drop_at_m"],
            )

    geom = compute_geometry(config, angles)
    n_h = len(heights)
    n_beam = len(beams)
    n_oap = len(angles)
    n_k = len(k_arr)
    n_xi = len(xi_arr)

    if d1_table is None:
        rr = solve_reach_ratio(
            config,
            beams_deg=beams,
            oap_angles_deg=angles,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )
        d1 = rr.d1
    else:
        d1 = np.asarray(d1_table, dtype=np.float64)

    rx_ap = receiver_aperture_m2(
        config.ssn_face, config.node_model.pv_area_cm2, config.node_model.pv_modules
    )

    # 1. Unobstructed 1-hop reference: (n_beam, n_oap, n_k)
    free_psn: list[float] = []
    free_ssn: list[float] = []
    free_etx: list[float] = []
    for bi, beam in enumerate(beams):
        for ai, deg in enumerate(angles):
            r_p = geom[deg].r
            p_lx = float(illuminance_at(r_p, float(deg), config.oap_flux_lm, oap_y=config.oap_y_m, node_y=config.node_y_m))
            for k_val in k_arr:
                d_val = float(k_val * d1[bi, ai])
                s_lx = float(illuminance_at(r_p + d_val, float(deg), config.oap_flux_lm, oap_y=config.oap_y_m, node_y=config.node_y_m))
                e_lx = float(etx_lux_at(d_val, float(beam), config.etx_lumen, rx_aperture_m2=rx_ap))
                free_psn.append(p_lx)
                free_ssn.append(s_lx)
                free_etx.append(e_lx)

    free_res = run_batch(
        BatchLaneSpec(
            donor_lux=np.asarray(free_psn),
            ssn_lux=np.asarray(free_ssn),
            etx_lux=np.asarray(free_etx),
            donor_face=config.psn_face,
            ssn_face=config.ssn_face,
            etx_enabled=True,
            policy="A",
            theta_res=0.0,
            theta_crit=config.theta_crit,
            timing_mode="derived",
            p_etx_w=config.p_etx_w,
            hours=config.ss_hours,
            step_s=config.step_s,
            record_series=False,
            profile=config.profile,
            node_model=config.node_model,
            quirks=config.quirks,
        )
    )
    free_e = free_res.e_accumulated.reshape(n_beam, n_oap, n_k)
    free_out = free_res.outage_pct.reshape(n_beam, n_oap, n_k)

    # 2. All obstacle (h, beam, oap, k, xi) lanes: two-hop AND shaded no-ETX baseline
    obs_psn: list[float] = []
    obs_ern: list[float] = []
    obs_ssn: list[float] = []
    obs_h1: list[float] = []
    obs_h2: list[float] = []
    for h_val in heights:
        for bi, beam in enumerate(beams):
            for ai, deg in enumerate(angles):
                r_p = geom[deg].r
                for k_val in k_arr:
                    d_val = float(k_val * d1[bi, ai])
                    for xi in xi_arr:
                        p_l, e_l, s_l, l1, l2 = resolve_two_hop_lux(
                            oap_half_angle_deg=float(deg),
                            beam_half_angle_deg=float(beam),
                            d_m=d_val,
                            r_psn_m=r_p,
                            relay_fraction=float(xi),
                            oap_flux_lm=config.oap_flux_lm,
                            etx_lumen=config.etx_lumen,
                            ern_face=1.0,
                            ssn_face=config.ssn_face,
                            pv_area_cm2=config.node_model.pv_area_cm2,
                            pv_modules=config.node_model.pv_modules,
                            obstacle_height_m=h_val,
                            oap_y=config.oap_y_m,
                            node_y=config.node_y_m,
                        )
                        obs_psn.append(p_l)
                        obs_ern.append(e_l)
                        obs_ssn.append(s_l)
                        obs_h1.append(l1)
                        obs_h2.append(l2)

    obs_psn_arr = np.asarray(obs_psn)
    obs_ern_arr = np.asarray(obs_ern)
    obs_ssn_arr = np.asarray(obs_ssn)
    obs_h1_arr = np.asarray(obs_h1)
    obs_h2_arr = np.asarray(obs_h2)

    none_res = run_batch(
        BatchLaneSpec(
            donor_lux=obs_psn_arr,
            ssn_lux=obs_ssn_arr,
            etx_lux=np.zeros_like(obs_psn_arr),
            donor_face=config.psn_face,
            ssn_face=config.ssn_face,
            etx_enabled=False,
            policy="A",
            theta_res=0.0,
            theta_crit=config.theta_crit,
            timing_mode="derived",
            p_etx_w=config.p_etx_w,
            hours=config.ss_hours,
            step_s=config.step_s,
            record_series=False,
            profile=config.profile,
            node_model=config.node_model,
            quirks=config.quirks,
        )
    )
    two_res = run_batch(
        BatchLaneSpec(
            donor_lux=obs_psn_arr,
            ssn_lux=obs_ssn_arr,
            etx_lux=obs_h1_arr,
            donor_face=config.psn_face,
            ssn_face=config.ssn_face,
            topology="two_hop",
            ern_lux=obs_ern_arr,
            ern_face=1.0,
            hop2_etx_lux=obs_h2_arr,
            etx_enabled=True,
            policy="A",
            theta_res=0.0,
            theta_crit=config.theta_crit,
            timing_mode="derived",
            p_etx_w=config.p_etx_w,
            hours=config.ss_hours,
            step_s=config.step_s,
            record_series=False,
            profile=config.profile,
            node_model=config.node_model,
            quirks=config.quirks,
        )
    )

    none_e_all = none_res.e_accumulated.reshape(n_h, n_beam, n_oap, n_k, n_xi)
    none_out_all = none_res.outage_pct.reshape(n_h, n_beam, n_oap, n_k, n_xi)
    two_e_all = two_res.e_accumulated.reshape(n_h, n_beam, n_oap, n_k, n_xi)
    two_out_all = two_res.outage_pct.reshape(n_h, n_beam, n_oap, n_k, n_xi)

    # Select xi_star per (h, beam, oap, k): lowest two-hop outage, tie broken by highest two-hop E_acc
    d_m_out = np.empty((n_h, n_beam, n_oap, n_k), dtype=np.float64)
    xi_star = np.empty((n_h, n_beam, n_oap, n_k), dtype=np.float64)
    out_none = np.empty((n_h, n_beam, n_oap, n_k), dtype=np.float64)
    out_two = np.empty((n_h, n_beam, n_oap, n_k), dtype=np.float64)
    out_free = np.empty((n_h, n_beam, n_oap, n_k), dtype=np.float64)
    e_none = np.empty((n_h, n_beam, n_oap, n_k), dtype=np.float64)
    e_two = np.empty((n_h, n_beam, n_oap, n_k), dtype=np.float64)
    e_free = np.empty((n_h, n_beam, n_oap, n_k), dtype=np.float64)

    g_obs_d1 = np.full((n_h, n_beam, n_oap), np.nan, dtype=np.float64)
    peak_gain = np.full((n_h, n_beam, n_oap), np.nan, dtype=np.float64)
    peak_gain_m = np.full((n_h, n_beam, n_oap), np.nan, dtype=np.float64)
    peak_drop = np.full((n_h, n_beam, n_oap), np.nan, dtype=np.float64)
    peak_drop_m = np.full((n_h, n_beam, n_oap), np.nan, dtype=np.float64)

    k1_matches = np.flatnonzero(np.abs(k_arr - 1.0) < 1e-9)
    k1_idx = int(k1_matches[0]) if k1_matches.size > 0 else -1

    for hi in range(n_h):
        for bi in range(n_beam):
            for ai in range(n_oap):
                for ki in range(n_k):
                    d_m_out[hi, bi, ai, ki] = float(k_arr[ki] * d1[bi, ai])
                    best_xi_i = 0
                    for xi_i in range(1, n_xi):
                        t_out = two_out_all[hi, bi, ai, ki, xi_i]
                        b_out = two_out_all[hi, bi, ai, ki, best_xi_i]
                        t_e = two_e_all[hi, bi, ai, ki, xi_i]
                        b_e = two_e_all[hi, bi, ai, ki, best_xi_i]
                        if (t_out < b_out - 1e-9) or (abs(t_out - b_out) <= 1e-9 and t_e > b_e):
                            best_xi_i = xi_i
                    xi_star[hi, bi, ai, ki] = xi_arr[best_xi_i]
                    out_none[hi, bi, ai, ki] = 100.0 * none_out_all[hi, bi, ai, ki, best_xi_i]
                    out_two[hi, bi, ai, ki] = 100.0 * two_out_all[hi, bi, ai, ki, best_xi_i]
                    out_free[hi, bi, ai, ki] = 100.0 * free_out[bi, ai, ki]
                    e_none[hi, bi, ai, ki] = none_e_all[hi, bi, ai, ki, best_xi_i]
                    e_two[hi, bi, ai, ki] = two_e_all[hi, bi, ai, ki, best_xi_i]
                    e_free[hi, bi, ai, ki] = free_e[bi, ai, ki]

                # Summary metrics matching obstacleSummaryCsv
                floor = OBSTACLE_GAIN_FLOOR_FRAC * max(0.0, float(np.max(e_none[hi, bi, ai])))
                pg: float | None = None
                pg_d: float | None = None
                pd: float | None = None
                pd_d: float | None = None
                for ki in range(n_k):
                    ne = float(e_none[hi, bi, ai, ki])
                    te = float(e_two[hi, bi, ai, ki])
                    dv = float(d_m_out[hi, bi, ai, ki])
                    if ne >= floor and ne > 0.0:
                        g_pct = 100.0 * (te / ne - 1.0)
                        if pg is None or g_pct > pg:
                            pg, pg_d = g_pct, dv
                    drop_pp = float(out_none[hi, bi, ai, ki] - out_two[hi, bi, ai, ki])
                    if pd is None or drop_pp > pd:
                        pd, pd_d = drop_pp, dv

                if k1_idx >= 0 and e_none[hi, bi, ai, k1_idx] > 0.0:
                    g_obs_d1[hi, bi, ai] = 100.0 * (
                        e_two[hi, bi, ai, k1_idx] / e_none[hi, bi, ai, k1_idx] - 1.0
                    )
                if pg is not None and pg_d is not None:
                    peak_gain[hi, bi, ai] = pg
                    peak_gain_m[hi, bi, ai] = pg_d
                if pd is not None and pd_d is not None:
                    peak_drop[hi, bi, ai] = pd
                    peak_drop_m[hi, bi, ai] = pd_d

    out = ObstacleResults(
        heights_m=heights,
        beams_deg=beams,
        oap_angles_deg=angles,
        d_factors=k_arr,
        xi_probed=xi_arr,
        d1=d1.copy(),
        d_m=d_m_out,
        xi_star=xi_star,
        outage_none_pct=out_none,
        outage_2hop_pct=out_two,
        outage_1hop_free_pct=out_free,
        e_acc_none_j=e_none,
        e_acc_2hop_j=e_two,
        e_acc_1hop_free_j=e_free,
        g_obs_at_d1_pct=g_obs_d1,
        peak_gain_pct=peak_gain,
        peak_gain_at_m=peak_gain_m,
        peak_outage_drop_pp=peak_drop,
        peak_outage_drop_at_m=peak_drop_m,
    )

    if use_cache and is_full:
        save_npz_cache(
            "two_hop_obstacle",
            cache_key,
            {
                "heights_m": np.asarray(heights, dtype=np.float64),
                "beams_deg": np.asarray(beams, dtype=np.int32),
                "oap_angles_deg": np.asarray(angles, dtype=np.int32),
                "d_factors": k_arr,
                "xi_probed": xi_arr,
                "d1": d1,
                "d_m": d_m_out,
                "xi_star": xi_star,
                "outage_none_pct": out_none,
                "outage_2hop_pct": out_two,
                "outage_1hop_free_pct": out_free,
                "e_acc_none_j": e_none,
                "e_acc_2hop_j": e_two,
                "e_acc_1hop_free_j": e_free,
                "g_obs_at_d1_pct": g_obs_d1,
                "peak_gain_pct": peak_gain,
                "peak_gain_at_m": peak_gain_m,
                "peak_outage_drop_pp": peak_drop,
                "peak_outage_drop_at_m": peak_drop_m,
            },
            cache_dir=cache_dir,
        )

    return out


def run_relay_gain_study(
    config: StudyConfig = ATMEGA328P_STUDY,
    *,
    reach_ratio: ReachRatioResults | None = None,
    beams_deg: Sequence[int] | None = None,
    oap_angles_deg: Sequence[int] | None = None,
    n_points: int = RELAY_GAIN_XI_POINTS,
    use_cache: bool = True,
    cache_dir: Path | None = None,
) -> RelayGainResults:
    """Run G_MH(xi) = E_acc(2hop) / E_acc(1hop) at the JS pin D2 = max(D2(0.5..0.8)) over 48 h."""
    beams = tuple(config.etx_beams_deg if beams_deg is None else beams_deg)
    angles = tuple(config.oap_angles_deg if oap_angles_deg is None else oap_angles_deg)
    xi_grid = np.linspace(0.1, 0.9, n_points)

    is_full = (
        beams == tuple(config.etx_beams_deg)
        and angles == tuple(config.oap_angles_deg)
        and n_points == RELAY_GAIN_XI_POINTS
    )
    cache_key = config.config_hash(__version__)
    if use_cache and is_full:
        cached = load_npz_cache("two_hop_relay_gain", cache_key, cache_dir=cache_dir)
        if cached is not None:
            return RelayGainResults(
                beams_deg=tuple(int(x) for x in cached["beams_deg"]),
                oap_angles_deg=tuple(int(x) for x in cached["oap_angles_deg"]),
                xi_grid=cached["xi_grid"],
                pin_d_m=cached["pin_d_m"],
                degenerate=cached["degenerate"],
                g_mh=cached["g_mh"],
            )

    if reach_ratio is None:
        reach_ratio = solve_reach_ratio(
            config,
            beams_deg=beams,
            oap_angles_deg=angles,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )

    geom = compute_geometry(config, angles)
    n_beam = len(beams)
    n_oap = len(angles)

    # Extract pin = max D2 over xi in {0.5, 0.6, 0.7, 0.8} matching solveUpliftCell
    probe_idx = [int(np.argmin(np.abs(reach_ratio.xi_values - x))) for x in UPLIFT_D2_PROBE_XI]
    pin_d = np.max(reach_ratio.d2[:, :, probe_idx], axis=-1)
    degenerate = (pin_d - reach_ratio.d0[None, :]) < UPLIFT_PIN_EPS

    rx_ap = receiver_aperture_m2(
        config.ssn_face, config.node_model.pv_area_cm2, config.node_model.pv_modules
    )

    # 1. Single-hop reference at D = pin_d (48 h)
    sh_psn: list[float] = []
    sh_ssn: list[float] = []
    sh_etx: list[float] = []
    for bi, beam in enumerate(beams):
        for ai, deg in enumerate(angles):
            r_p = geom[deg].r
            d_val = float(pin_d[bi, ai])
            sh_psn.append(float(illuminance_at(r_p, float(deg), config.oap_flux_lm, oap_y=config.oap_y_m, node_y=config.node_y_m)))
            sh_ssn.append(float(illuminance_at(r_p + d_val, float(deg), config.oap_flux_lm, oap_y=config.oap_y_m, node_y=config.node_y_m)))
            sh_etx.append(float(etx_lux_at(d_val, float(beam), config.etx_lumen, rx_aperture_m2=rx_ap)))

    sh_res = run_batch(
        BatchLaneSpec(
            donor_lux=np.asarray(sh_psn),
            ssn_lux=np.asarray(sh_ssn),
            etx_lux=np.asarray(sh_etx),
            donor_face=config.psn_face,
            ssn_face=config.ssn_face,
            etx_enabled=True,
            policy="A",
            theta_res=0.0,
            theta_crit=config.theta_crit,
            timing_mode="derived",
            p_etx_w=config.p_etx_w,
            hours=config.hours,
            step_s=config.step_s,
            record_series=False,
            profile=config.profile,
            node_model=config.node_model,
            quirks=config.quirks,
        )
    )
    e_1hop = sh_res.e_accumulated.reshape(n_beam, n_oap)

    # 2. Two-hop 100-point xi sweep at D = pin_d (48 h), batched per beam
    g_mh = np.empty((n_beam, n_oap, n_points), dtype=np.float64)
    for bi, beam in enumerate(beams):
        th_psn: list[float] = []
        th_ern: list[float] = []
        th_ssn: list[float] = []
        th_h1: list[float] = []
        th_h2: list[float] = []
        for ai, deg in enumerate(angles):
            r_p = geom[deg].r
            d_val = float(pin_d[bi, ai])
            for xi in xi_grid:
                p_l, e_l, s_l, l1, l2 = resolve_two_hop_lux(
                    oap_half_angle_deg=float(deg),
                    beam_half_angle_deg=float(beam),
                    d_m=d_val,
                    r_psn_m=r_p,
                    relay_fraction=float(xi),
                    oap_flux_lm=config.oap_flux_lm,
                    etx_lumen=config.etx_lumen,
                    ern_face=1.0,
                    ssn_face=config.ssn_face,
                    pv_area_cm2=config.node_model.pv_area_cm2,
                    pv_modules=config.node_model.pv_modules,
                    obstacle_height_m=None,
                    oap_y=config.oap_y_m,
                    node_y=config.node_y_m,
                )
                th_psn.append(p_l)
                th_ern.append(e_l)
                th_ssn.append(s_l)
                th_h1.append(l1)
                th_h2.append(l2)

        th_res = run_batch(
            BatchLaneSpec(
                donor_lux=np.asarray(th_psn),
                ssn_lux=np.asarray(th_ssn),
                etx_lux=np.asarray(th_h1),
                donor_face=config.psn_face,
                ssn_face=config.ssn_face,
                topology="two_hop",
                ern_lux=np.asarray(th_ern),
                ern_face=1.0,
                hop2_etx_lux=np.asarray(th_h2),
                etx_enabled=True,
                policy="A",
                theta_res=0.0,
                theta_crit=config.theta_crit,
                timing_mode="derived",
                p_etx_w=config.p_etx_w,
                hours=config.hours,
                step_s=config.step_s,
                record_series=False,
                profile=config.profile,
                node_model=config.node_model,
                quirks=config.quirks,
            )
        )
        e_2hop = th_res.e_accumulated.reshape(n_oap, n_points)
        g_mh[bi] = energy_gain(e_2hop, e_1hop[bi, :, None])

    out = RelayGainResults(
        beams_deg=beams,
        oap_angles_deg=angles,
        xi_grid=xi_grid,
        pin_d_m=pin_d,
        degenerate=degenerate,
        g_mh=g_mh,
    )

    if use_cache and is_full:
        save_npz_cache(
            "two_hop_relay_gain",
            cache_key,
            {
                "beams_deg": np.asarray(beams, dtype=np.int32),
                "oap_angles_deg": np.asarray(angles, dtype=np.int32),
                "xi_grid": xi_grid,
                "pin_d_m": pin_d,
                "degenerate": degenerate,
                "g_mh": g_mh,
            },
            cache_dir=cache_dir,
        )

    return out


def run_all_two_hop(
    config: StudyConfig = ATMEGA328P_STUDY,
    *,
    use_cache: bool = True,
    cache_dir: Path | None = None,
) -> TwoHopResults:
    """Run (or load from .npz cache) all three Phase 2 two-hop studies."""
    rr = solve_reach_ratio(config, use_cache=use_cache, cache_dir=cache_dir)
    obs = run_obstacle_study(config, d1_table=rr.d1, use_cache=use_cache, cache_dir=cache_dir)
    rg = run_relay_gain_study(config, reach_ratio=rr, use_cache=use_cache, cache_dir=cache_dir)
    return TwoHopResults(config=config, reach_ratio=rr, obstacle=obs, relay_gain=rg)
