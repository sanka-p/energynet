"""Network-level multi-hop ETX simulation engine (scalar + vectorized batch).

Port of feature/deployment_nrf digital-twin/src/{cycle.js, energy.js, experiment.js, metrics.js}.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .deployments import NetworkScene
from .metrics import en_of
from .physics import (
    ATMEGA_DATA_UPLINK_W,
    ATMEGA_DEEP_SLEEP_W,
    ATMEGA_INTERNODE_W,
    ATMEGA_STANDBY_W,
    CAP_EXCESS_LEAK_A,
    CAP_F,
    CAP_LEAK_IREF_A,
    CAP_LEAK_VREF,
    ETX_COUPLING_EFF,
    ETX_ELEC_POWER_W,
    ETX_LED_LUMEN,
    ETX_NEED_V,
    ETX_START_V,
    ETX_STOP_V,
    IC_QUIESCENT_A,
    N_ETX_DEFAULT,
    STEP_S,
    T_DATA_NET_REC_S,
    T_DATA_NET_S,
    T_ENERGY_NET_MAX_S,
    T_ENERGY_NET_REC_S,
    T_INT_S,
    V_CAP_MAX,
    V_CAP_MIN,
    V_RESTART_DELTA_V,
    etx_lux_at_3d,
    harvest_power_net,
    receiver_aperture_m2_net,
    threshold_voltage,
)
from .routing import ROUTING_EPS, etx_floor_v, greedy_route_step

PHASE_SUBSAMPLES: int = 16


@dataclass(frozen=True)
class NetworkNodeResult:
    """Per-node summary matching the JS runner output objects."""

    idx: int
    seed: int
    name: str
    role: str
    illum: int
    en: float
    final_v: float
    v_mean: float
    v_std: float
    outage_pct: float
    etx_tx_j: float
    etx_rx_j: float
    aggressive_entries: int


@dataclass(frozen=True)
class NetworkRunResult:
    """Output of a single network simulation run."""

    scene: NetworkScene
    etx_enabled: bool
    nodes: tuple[NetworkNodeResult, ...]  # creation order (0..N-1)
    samples: tuple[dict, ...] = ()
    routing_events: tuple[dict, ...] = ()
    routing_event_count: int = 0


def _phase_at(t: float, n_etx: int = N_ETX_DEFAULT) -> str:
    """Exact port of cycle.js phaseAt(t, N, dur) in dynamic mode."""
    if t < T_DATA_NET_S:
        return "A"
    acc = T_DATA_NET_S
    if t < acc + T_DATA_NET_REC_S:
        return "B"
    acc += T_DATA_NET_REC_S
    for _ in range(n_etx):
        if t < acc + T_ENERGY_NET_MAX_S:
            return "C"
        acc += T_ENERGY_NET_MAX_S
        if t < acc + T_ENERGY_NET_REC_S:
            return "D"
        acc += T_ENERGY_NET_REC_S
    return "IDLE"


def _build_cycle_table(
    step_s: float = STEP_S,
    n_etx: int = N_ETX_DEFAULT,
) -> tuple[list[bool], list[int], list[int]]:
    """Precompute per-step (is_phase_c_end, n_subsamples_A, n_subsamples_C) over one 3600 s cycle."""
    seq = T_DATA_NET_S + T_DATA_NET_REC_S + n_etx * (T_ENERGY_NET_MAX_S + T_ENERGY_NET_REC_S)
    cycle_len = max(T_INT_S, seq)
    n_steps = int(round(cycle_len / step_s))
    is_c_end: list[bool] = []
    a_cnts: list[int] = []
    c_cnts: list[int] = []
    for s in range(n_steps):
        prev_t = s * step_s
        new_t = (prev_t + step_s) % cycle_len
        is_c_end.append(_phase_at(new_t, n_etx) == "C")
        ac = 0
        cc = 0
        for k in range(PHASE_SUBSAMPLES):
            tt = (prev_t + ((k + 0.5) * step_s) / PHASE_SUBSAMPLES) % cycle_len
            p = _phase_at(tt, n_etx)
            if p == "A":
                ac += 1
            elif p == "C":
                cc += 1
        a_cnts.append(ac)
        c_cnts.append(cc)
    return is_c_end, a_cnts, c_cnts


_CYCLE_IS_C_END, _CYCLE_A_CNTS, _CYCLE_C_CNTS = _build_cycle_table()
_CYCLE_STEPS: int = len(_CYCLE_IS_C_END)


def _precompute_rx_lux_matrix(scene: NetworkScene, beam_deg: float) -> np.ndarray:
    """Precompute N x N matrix of ETX illuminance (lux) from tx -> rx."""
    n = scene.n_nodes
    mat = np.zeros((n, n), dtype=np.float64)
    rx_aps = [receiver_aperture_m2_net(float(scene.pv_face_factor[j])) for j in range(n)]
    coords = scene.coords
    for i in range(n):
        tx_xyz = (float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2]))
        for j in range(n):
            if i == j:
                continue
            rx_xyz = (float(coords[j, 0]), float(coords[j, 1]), float(coords[j, 2]))
            mat[i, j] = etx_lux_at_3d(
                tx_xyz,
                rx_xyz,
                lumen=ETX_LED_LUMEN,
                half_angle_deg=beam_deg,
                coupling_eff=ETX_COUPLING_EFF,
                aim_error_deg=0.0,
                rx_aperture_m2=rx_aps[j],
            )
    return mat


def run_network_scalar(
    scene: NetworkScene,
    *,
    etx_enabled: bool,
    beam_deg: float = 5.0,
    routing: str = "distanceGreedy",
    alpha: float = 0.5,
    policy: str = "aggressive",
    theta_res: float = 0.5,
    theta_crit: float = 0.1,
    hours: float = 48.0,
    step_s: float = STEP_S,
    record_trace: bool = False,
    sample_every_steps: int = 300,
) -> NetworkRunResult:
    """Line-faithful scalar port of feature/deployment_nrf experiment.js + cycle.js + energy.js."""
    n = scene.n_nodes
    steps = int(math.ceil(hours * 3600.0 / step_s))
    is_psn = [bool(x) for x in scene.is_psn]
    illum = [float(x) for x in scene.illum]
    pv_face = [float(x) for x in scene.pv_face_factor]
    pv_k = [float(x) for x in scene.pv_low_light_k]
    dist_mat = [[float(scene.dist_matrix[i, j]) for j in range(n)] for i in range(n)]
    rx_lux_mat = _precompute_rx_lux_matrix(scene, beam_deg).tolist()

    # Precomputed constant per-node ambient harvest & phase-A awake power
    p_amb = [float(harvest_power_net(illum[i], pv_face[i], pv_k[i])) for i in range(n)]
    p_a_awake = [
        ATMEGA_STANDBY_W + ATMEGA_DATA_UPLINK_W + int(scene.relayed_count[i]) * ATMEGA_INTERNODE_W
        for i in range(n)
    ]

    # Dynamic state
    vcap = [V_CAP_MAX] * n
    armed = [False] * n
    locked = [v <= V_CAP_MIN for v in vcap]
    restart_v = min(V_CAP_MAX, V_CAP_MIN + V_RESTART_DELTA_V)
    e_max = 0.5 * CAP_F * V_CAP_MAX * V_CAP_MAX
    two_over_c = 2.0 / CAP_F
    half_c = 0.5 * CAP_F

    # Accumulators
    t_sum = 0.0
    v_sum = [0.0] * n
    v_sq_sum = [0.0] * n
    outage_time = [0.0] * n
    e_etx_sent = [0.0] * n
    e_etx_recv = [0.0] * n
    aggr_entries = [0] * n
    relax_prev = [False] * n

    samples: list[dict] = []
    routing_events: list[dict] = []
    prev_pairs_key: tuple[tuple[int, int], ...] | None = None

    is_c_end = _CYCLE_IS_C_END
    a_cnts = _CYCLE_A_CNTS
    c_cnts = _CYCLE_C_CNTS
    cyc_len = _CYCLE_STEPS

    inv_vref = 1.0 / CAP_LEAK_VREF
    inv_vmax = 1.0 / V_CAP_MAX

    for step_i in range(steps):
        cyc_idx = step_i % cyc_len
        phase_is_c = is_c_end[cyc_idx]
        a_cnt = a_cnts[cyc_idx]
        c_cnt = c_cnts[cyc_idx]

        # 1. computeEtxPairs (energy.js)
        pairs, relaxed = greedy_route_step(
            vcap=vcap,
            is_psn=is_psn,
            armed=armed,
            dist_mat=dist_mat,
            routing=routing,
            alpha=alpha,
            policy=policy,
            range_m=scene.range_m,
            theta_res=theta_res,
            theta_crit=theta_crit,
            etx_enabled=etx_enabled,
            need_pairs=phase_is_c or record_trace,
        )

        if record_trace:
            pair_tuples = tuple((k, pairs[k]) for k in range(n) if pairs[k] >= 0)
            if pair_tuples != prev_pairs_key:
                routing_events.append(
                    {
                        "step": step_i,
                        "t_s": step_i * step_s,
                        "pairs": [[a, b] for a, b in pair_tuples],
                    }
                )
                prev_pairs_key = pair_tuples

        # 2. stepSimulation (cycle.js) — lockout update
        for i in range(n):
            vi = vcap[i]
            if vi <= V_CAP_MIN:
                locked[i] = True
            elif locked[i] and vi >= restart_v:
                locked[i] = False

        # 3. ETX transfer during phase C
        rx_lux = [0.0] * n
        tx_power = [0.0] * n
        if phase_is_c and etx_enabled:
            for i in range(n):
                rx_idx = pairs[i]
                if rx_idx >= 0 and is_psn[i] and not locked[i]:
                    tx_power[i] = ETX_ELEC_POWER_W
                    rx_lux[rx_idx] += rx_lux_mat[i][rx_idx]

        # 4. Integrate supercapacitor & record metrics
        t_sum += step_s
        for i in range(n):
            outage = locked[i]
            rxl = rx_lux[i]
            if rxl > 0.0:
                p_in = float(harvest_power_net(illum[i] + rxl, pv_face[i], pv_k[i]))
                p_etx_rx = p_in - p_amb[i]
            else:
                p_in = p_amb[i]
                p_etx_rx = 0.0

            txp = tx_power[i]
            if outage:
                p_local = ATMEGA_DEEP_SLEEP_W
            elif txp > 0.0 and c_cnt > 0:
                p_local = (
                    c_cnt * ATMEGA_STANDBY_W + (PHASE_SUBSAMPLES - c_cnt) * ATMEGA_DEEP_SLEEP_W
                ) / PHASE_SUBSAMPLES
            elif a_cnt > 0:
                p_local = (
                    a_cnt * p_a_awake[i] + (PHASE_SUBSAMPLES - a_cnt) * ATMEGA_DEEP_SLEEP_W
                ) / PHASE_SUBSAMPLES
            else:
                p_local = ATMEGA_DEEP_SLEEP_W

            vi = vcap[i]
            if vi > 0.0:
                vr1 = vi * inv_vref
                vr2 = vi * inv_vmax
                p_leak = vi * (
                    CAP_LEAK_IREF_A * vr1 * vr1 + CAP_EXCESS_LEAK_A * vr2 * vr2 + IC_QUIESCENT_A
                )
            else:
                p_leak = 0.0

            p_net = p_in - p_local - p_leak - txp
            energy_j = half_c * vi * vi + p_net * step_s
            if energy_j < 0.0:
                energy_j = 0.0
            elif energy_j > e_max:
                energy_j = e_max
            v_new = math.sqrt(two_over_c * energy_j)
            vcap[i] = v_new

            v_sum[i] += v_new * step_s
            v_sq_sum[i] += v_new * v_new * step_s
            if outage:
                outage_time[i] += step_s
            if txp > 0.0:
                e_etx_sent[i] += txp * step_s
            if p_etx_rx > 0.0:
                e_etx_recv[i] += p_etx_rx * step_s
            rel_now = relaxed[i]
            if rel_now and not relax_prev[i]:
                aggr_entries[i] += 1
            relax_prev[i] = rel_now

        if record_trace and (
            (step_i + 1) % sample_every_steps == 0 or step_i == 0 or step_i == steps - 1
        ):
            samples.append(
                {
                    "step": step_i + 1,
                    "t_s": (step_i + 1) * step_s,
                    "vcap": list(vcap),
                    "locked": list(locked),
                    "armed": list(armed),
                }
            )

    node_results: list[NetworkNodeResult] = []
    for i in range(n):
        vm = v_sum[i] / t_sum
        vv = max(0.0, v_sq_sum[i] / t_sum - vm * vm)
        vs = math.sqrt(vv)
        node_results.append(
            NetworkNodeResult(
                idx=i,
                seed=scene.seed,
                name=scene.names[i],
                role=scene.roles[i],
                illum=int(scene.illum[i]),
                en=en_of(vm, vs),
                final_v=vcap[i],
                v_mean=vm,
                v_std=vs,
                outage_pct=outage_time[i] / t_sum,
                etx_tx_j=e_etx_sent[i],
                etx_rx_j=e_etx_recv[i],
                aggressive_entries=aggr_entries[i],
            )
        )

    return NetworkRunResult(
        scene=scene,
        etx_enabled=etx_enabled,
        nodes=tuple(node_results),
        samples=tuple(samples),
        routing_events=tuple(routing_events[:60]),
        routing_event_count=len(routing_events),
    )


def run_network_batch(
    scenes: Sequence[NetworkScene],
    *,
    etx_enabled: Sequence[bool] | bool,
    beam_deg: float = 5.0,
    routing: str = "distanceGreedy",
    alpha: float = 0.5,
    policy: str = "aggressive",
    theta_res: float = 0.5,
    theta_crit: float = 0.1,
    hours: float = 48.0,
    step_s: float = STEP_S,
) -> list[NetworkRunResult]:
    """Vectorized batch engine over M lanes (same node count N, e.g. seeds x {noETX, ETX}).

    Exact parity with `run_network_scalar`:
    - Per-lane N x N distance & rx_lux matrices;
    - Exact JS greedyRoute Pass 1 / Pass 2 tie-breaking on active lanes;
    - Full NumPy vectorisation for lockout, arming, leakage, harvest, and integration.
    """
    m = len(scenes)
    if m == 0:
        return []
    if isinstance(etx_enabled, bool):
        etx_flags = [etx_enabled] * m
    else:
        etx_flags = [bool(x) for x in etx_enabled]
        if len(etx_flags) != m:
            raise ValueError("etx_enabled length must match scenes length")

    n = scenes[0].n_nodes
    if any(sc.n_nodes != n for sc in scenes):
        raise ValueError("All scenes in a batch must have the same node count N")

    steps = int(math.ceil(hours * 3600.0 / step_s))

    # Stack static arrays: shape (M, N) and (M, N, N)
    is_psn = np.stack([sc.is_psn for sc in scenes], axis=0)  # (M, N) bool
    is_ssn = ~is_psn
    illum = np.stack([sc.illum for sc in scenes], axis=0)  # (M, N)
    pv_face = np.stack([sc.pv_face_factor for sc in scenes], axis=0)  # (M, N)
    pv_k = np.stack([sc.pv_low_light_k for sc in scenes], axis=0)  # (M, N)
    relayed_cnt = np.stack([sc.relayed_count for sc in scenes], axis=0)  # (M, N)
    dist_mat = np.stack([sc.dist_matrix for sc in scenes], axis=0)  # (M, N, N)
    rx_lux_mat = np.stack([_precompute_rx_lux_matrix(sc, beam_deg) for sc in scenes], axis=0)
    range_m = np.array([sc.range_m for sc in scenes], dtype=np.float64)  # (M,)
    etx_on = np.array(etx_flags, dtype=bool)  # (M,)
    etx_lane_indices = np.flatnonzero(etx_on)

    # Precomputed per-lane Python lists for exact greedyRoute on active lanes only
    dist_lists = [dist_mat[li].tolist() for li in range(m)]
    is_psn_lists = [is_psn[li].tolist() for li in range(m)]
    # Precompute static neighbor candidates within rangeM for each (lane, psn)
    # (massive speedup: typically only 1-6 nodes within rangeM!)
    in_range_nbrs: list[list[list[int]]] = []
    for li in range(m):
        rm = float(range_m[li])
        dm = dist_lists[li]
        lane_nbrs: list[list[int]] = []
        for i in range(n):
            lane_nbrs.append([r for r in range(n) if r != i and dm[i][r] <= rm])
        in_range_nbrs.append(lane_nbrs)

    p_amb = np.asarray(harvest_power_net(illum, pv_face, pv_k), dtype=np.float64)  # (M, N)
    p_a_awake = ATMEGA_STANDBY_W + ATMEGA_DATA_UPLINK_W + relayed_cnt * ATMEGA_INTERNODE_W

    # Dynamic state (M, N)
    vcap = np.full((m, n), V_CAP_MAX, dtype=np.float64)
    armed = np.zeros((m, n), dtype=bool)
    locked = vcap <= V_CAP_MIN
    restart_v = min(V_CAP_MAX, V_CAP_MIN + V_RESTART_DELTA_V)
    e_max = 0.5 * CAP_F * V_CAP_MAX * V_CAP_MAX
    half_c = 0.5 * CAP_F
    two_over_c = 2.0 / CAP_F

    v_sum = np.zeros((m, n), dtype=np.float64)
    v_sq_sum = np.zeros((m, n), dtype=np.float64)
    outage_time = np.zeros((m, n), dtype=np.float64)
    e_etx_sent = np.zeros((m, n), dtype=np.float64)
    e_etx_recv = np.zeros((m, n), dtype=np.float64)
    aggr_entries = np.zeros((m, n), dtype=np.int64)
    relax_prev = np.zeros((m, n), dtype=bool)

    is_dg = routing == "distanceGreedy"
    is_crit_pol = policy == "criticality"
    b_floor = threshold_voltage(theta_res, V_CAP_MIN, V_CAP_MAX)
    fixed_psn_floor = etx_floor_v(policy, ssn_critical=False, theta_res=theta_res)
    v_min_sq = V_CAP_MIN * V_CAP_MIN
    en_den = V_CAP_MAX * V_CAP_MAX - v_min_sq
    inv_vref = 1.0 / CAP_LEAK_VREF
    inv_vmax = 1.0 / V_CAP_MAX

    # Scratch arrays
    rx_lux = np.zeros((m, n), dtype=np.float64)
    tx_power = np.zeros((m, n), dtype=np.float64)
    relaxed = np.zeros((m, n), dtype=bool)
    p_in = np.empty((m, n), dtype=np.float64)
    p_local = np.empty((m, n), dtype=np.float64)

    is_c_end = _CYCLE_IS_C_END
    a_cnts = _CYCLE_A_CNTS
    c_cnts = _CYCLE_C_CNTS
    cyc_len = _CYCLE_STEPS
    any_etx = len(etx_lane_indices) > 0
    etx_mask_2d = etx_on[:, None]

    for step_i in range(steps):
        cyc_idx = step_i % cyc_len
        phase_is_c = is_c_end[cyc_idx]
        a_cnt = a_cnts[cyc_idx]
        c_cnt = c_cnts[cyc_idx]

        # 1. Policy-C criticality + arming hysteresis (vectorized across all M lanes)
        if any_etx:
            if is_crit_pol:
                en_all = np.clip((vcap * vcap - v_min_sq) / en_den, 0.0, 1.0)
                ssn_crit_lane = np.any(is_ssn & (en_all <= theta_crit), axis=1) & etx_on  # (M,)
                psn_floor_lane = np.where(ssn_crit_lane, V_CAP_MIN, b_floor)  # (M,)
                floor_2d = np.where(is_psn, psn_floor_lane[:, None], ETX_STOP_V)
            else:
                ssn_crit_lane = None
                floor_2d = np.where(is_psn, fixed_psn_floor, ETX_STOP_V)

            armed = np.where(
                etx_mask_2d,
                np.where(vcap >= ETX_START_V, True, np.where(vcap <= floor_2d, False, armed)),
                False,
            )

        # 2. Lockout update (before ETX and consumption)
        locked = np.where(vcap <= V_CAP_MIN, True, np.where(locked & (vcap >= restart_v), False, locked))

        # 3. Greedy routing + ETX transfer on active lanes
        has_etx_activity = False
        if any_etx and (phase_is_c or (is_crit_pol and ssn_crit_lane is not None and bool(np.any(ssn_crit_lane)))):
            rx_lux.fill(0.0)
            tx_power.fill(0.0)
            if is_crit_pol:
                relaxed.fill(False)

            for li in etx_lane_indices:
                lane_crit = bool(ssn_crit_lane[li]) if ssn_crit_lane is not None else False
                if (not phase_is_c) and (not lane_crit):
                    continue
                v_l = vcap[li].tolist()
                psn_l = is_psn_lists[li]
                arm_l = armed[li].tolist()
                needy = [i for i in range(n) if (not psn_l[i]) and v_l[i] < ETX_NEED_V]
                if not needy:
                    continue
                active = [i for i in range(n) if psn_l[i] and arm_l[i]]
                if not active:
                    continue
                dm = dist_lists[li]
                nbrs_l = in_range_nbrs[li]

                # Pass 1
                picks: list[tuple[int, int, float]] = []
                d_max = ROUTING_EPS
                for psn in active:
                    nbrs = nbrs_l[psn]
                    if not nbrs:
                        continue
                    d_psn = dm[psn]
                    ranked = sorted(
                        (s for s in needy if s != psn),
                        key=lambda s: v_l[s] * 1e6 + d_psn[s],
                    )
                    for target in ranked:
                        dij = d_psn[target]
                        d_target = dm[target]
                        feasible = False
                        for r in nbrs:
                            is_t = r == target
                            if (not is_t) and (not psn_l[r]):
                                continue
                            drj = 0.0 if is_t else d_target[r]
                            if (not is_t) and drj >= dij - ROUTING_EPS:
                                continue
                            if v_l[r] < ETX_NEED_V:
                                feasible = True
                                break
                        if feasible:
                            if dij > d_max:
                                d_max = dij
                            picks.append((psn, target, dij))
                            break

                # Pass 2
                if not picks:
                    continue
                lock_l = locked[li]
                rxl_mat_l = rx_lux_mat[li]
                for psn, target, dij in picks:
                    d_target = dm[target]
                    best = -1
                    best_cost = math.inf
                    best_drj = math.inf
                    for r in nbrs_l[psn]:
                        is_t = r == target
                        if (not is_t) and (not psn_l[r]):
                            continue
                        drj = 0.0 if is_t else d_target[r]
                        if (not is_t) and drj >= dij - ROUTING_EPS:
                            continue
                        if v_l[r] >= ETX_NEED_V:
                            continue
                        if is_dg:
                            cost = drj
                        else:
                            vr = v_l[r]
                            en_r = (vr * vr - v_min_sq) / en_den
                            if en_r < 0.0:
                                en_r = 0.0
                            elif en_r > 1.0:
                                en_r = 1.0
                            cost = alpha * (drj / d_max) + (1.0 - alpha) * (1.0 - en_r)
                        if cost < best_cost - ROUTING_EPS or (
                            cost < best_cost + ROUTING_EPS and drj < best_drj
                        ):
                            best_cost = cost
                            best_drj = drj
                            best = r
                    if best >= 0:
                        if lane_crit and v_l[psn] < b_floor:
                            relaxed[li, psn] = True
                        if phase_is_c and not lock_l[psn]:
                            tx_power[li, psn] = ETX_ELEC_POWER_W
                            rx_lux[li, best] += rxl_mat_l[psn, best]
                            has_etx_activity = True

        # 4. Harvest power
        if has_etx_activity:
            rx_mask = rx_lux > 0.0
            np.copyto(p_in, p_amb)
            if np.any(rx_mask):
                p_in[rx_mask] = harvest_power_net(
                    illum[rx_mask] + rx_lux[rx_mask],
                    pv_face[rx_mask],
                    pv_k[rx_mask],
                )
                e_etx_recv[rx_mask] += (p_in[rx_mask] - p_amb[rx_mask]) * step_s
            tx_mask = tx_power > 0.0
            if np.any(tx_mask):
                e_etx_sent[tx_mask] += tx_power[tx_mask] * step_s
        else:
            np.copyto(p_in, p_amb)

        # 5. Phase consumption
        if a_cnt > 0:
            p_awake_step = (
                a_cnt * p_a_awake + (PHASE_SUBSAMPLES - a_cnt) * ATMEGA_DEEP_SLEEP_W
            ) / PHASE_SUBSAMPLES
            np.copyto(p_local, p_awake_step)
            p_local[locked] = ATMEGA_DEEP_SLEEP_W
        elif has_etx_activity and c_cnt > 0:
            p_tx_c = (
                c_cnt * ATMEGA_STANDBY_W + (PHASE_SUBSAMPLES - c_cnt) * ATMEGA_DEEP_SLEEP_W
            ) / PHASE_SUBSAMPLES
            p_local.fill(ATMEGA_DEEP_SLEEP_W)
            p_local[(~locked) & (tx_power > 0.0)] = p_tx_c
        else:
            p_local.fill(ATMEGA_DEEP_SLEEP_W)

        # 6. Leakage + supercapacitor integration
        vr1 = vcap * inv_vref
        vr2 = vcap * inv_vmax
        p_leak = np.where(
            vcap > 0.0,
            vcap * (CAP_LEAK_IREF_A * vr1 * vr1 + CAP_EXCESS_LEAK_A * vr2 * vr2 + IC_QUIESCENT_A),
            0.0,
        )
        if has_etx_activity:
            p_net = p_in - p_local - p_leak - tx_power
        else:
            p_net = p_in - p_local - p_leak

        energy_j = half_c * vcap * vcap + p_net * step_s
        np.clip(energy_j, 0.0, e_max, out=energy_j)
        vcap = np.sqrt(two_over_c * energy_j)

        # 7. Accumulators
        v_sum += vcap * step_s
        v_sq_sum += vcap * vcap * step_s
        outage_time += locked * step_s
        if is_crit_pol:
            if any_etx and ssn_crit_lane is not None and bool(np.any(ssn_crit_lane)):
                aggr_entries += relaxed & (~relax_prev)
                np.copyto(relax_prev, relaxed)
            else:
                relax_prev.fill(False)

    t_sum = steps * step_s
    results: list[NetworkRunResult] = []
    for li, sc in enumerate(scenes):
        nodes_out: list[NetworkNodeResult] = []
        for i in range(n):
            vm = float(v_sum[li, i] / t_sum)
            vv = max(0.0, float(v_sq_sum[li, i] / t_sum) - vm * vm)
            vs = math.sqrt(vv)
            nodes_out.append(
                NetworkNodeResult(
                    idx=i,
                    seed=sc.seed,
                    name=sc.names[i],
                    role=sc.roles[i],
                    illum=int(sc.illum[i]),
                    en=en_of(vm, vs),
                    final_v=float(vcap[li, i]),
                    v_mean=vm,
                    v_std=vs,
                    outage_pct=float(outage_time[li, i] / t_sum),
                    etx_tx_j=float(e_etx_sent[li, i]),
                    etx_rx_j=float(e_etx_recv[li, i]),
                    aggressive_entries=int(aggr_entries[li, i]),
                )
            )
        results.append(
            NetworkRunResult(
                scene=sc,
                etx_enabled=etx_flags[li],
                nodes=tuple(nodes_out),
            )
        )
    return results
