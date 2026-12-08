"""Greedy energy routing and ETX arming/policy gating (port of energy.js)."""

from __future__ import annotations

import math

import numpy as np

from .physics import (
    ETX_NEED_V,
    ETX_START_V,
    ETX_STOP_V,
    V_CAP_MAX,
    V_CAP_MIN,
    normalized_energy,
    threshold_voltage,
)

ROUTING_EPS: float = 1e-6


def etx_floor_v(
    policy: str,
    *,
    ssn_critical: bool = False,
    theta_res: float = 0.5,
    v_min: float = V_CAP_MIN,
    v_max: float = V_CAP_MAX,
    stop_v: float = ETX_STOP_V,
) -> float:
    """Capacitor voltage floor below which an armed PSN disarms (energy.js etxFloorV)."""
    if policy == "aggressive":
        return v_min
    if policy == "fixedReserve":
        return threshold_voltage(theta_res, v_min, v_max)
    if policy == "criticality":
        return v_min if ssn_critical else threshold_voltage(theta_res, v_min, v_max)
    return stop_v


def ssn_critical_now(
    vcap: list[float] | np.ndarray,
    is_psn: list[bool] | np.ndarray,
    policy: str,
    theta_crit: float = 0.1,
    v_min: float = V_CAP_MIN,
    v_max: float = V_CAP_MAX,
) -> bool:
    """True when policy is 'criticality' and ANY SSN has e_n <= theta_crit."""
    if policy != "criticality":
        return False
    den = v_max * v_max - v_min * v_min
    v_min_sq = v_min * v_min
    for i in range(len(vcap)):
        if not is_psn[i]:
            en = (vcap[i] * vcap[i] - v_min_sq) / den if den > 0.0 else 0.0
            if en < 0.0:
                en = 0.0
            elif en > 1.0:
                en = 1.0
            if en <= theta_crit:
                return True
    return False


def greedy_route_step(
    *,
    vcap: list[float],
    is_psn: list[bool],
    armed: list[bool],
    dist_mat: list[list[float]],
    routing: str,
    alpha: float,
    policy: str,
    range_m: float,
    theta_res: float = 0.5,
    theta_crit: float = 0.1,
    need_v: float = ETX_NEED_V,
    start_v: float = ETX_START_V,
    max_hops: int = 0,
    etx_enabled: bool = True,
    need_pairs: bool = True,
) -> tuple[list[int], list[bool]]:
    """Exact port of energy.js computeEtxPairs + greedyRoute for one network step.

    Mutates `armed` in place and returns `(pair_rx_idx, policy_relaxed)` where
    `pair_rx_idx[i] == -1` means node `i` has no ETX target this step.
    """
    n = len(vcap)
    pairs = [-1] * n
    relaxed = [False] * n

    if not etx_enabled:
        for i in range(n):
            armed[i] = False
        return pairs, relaxed

    ssn_crit = ssn_critical_now(vcap, is_psn, policy, theta_crit=theta_crit)
    psn_floor = etx_floor_v(policy, ssn_critical=ssn_crit, theta_res=theta_res)

    # Arming hysteresis update (runs every step)
    for i in range(n):
        floor_i = psn_floor if is_psn[i] else ETX_STOP_V
        vi = vcap[i]
        if vi >= start_v:
            armed[i] = True
        elif vi <= floor_i:
            armed[i] = False

    # Short-circuit greedyRoute when pairs cannot affect physics or Policy-C relaxed tracking
    if not need_pairs and not (policy == "criticality" and ssn_crit):
        return pairs, relaxed

    needy = [i for i in range(n) if (not is_psn[i]) and vcap[i] < need_v]
    if not needy:
        return pairs, relaxed

    active = [i for i in range(n) if is_psn[i] and armed[i]]
    if not active:
        return pairs, relaxed

    # Pass 1: target SSN j per active donor + round dMax
    picks: list[tuple[int, int, float]] = []
    d_max = ROUTING_EPS
    max_hop_bound = (max_hops - 1) * range_m + ROUTING_EPS if max_hops >= 2 else math.inf

    for psn in active:
        d_psn = dist_mat[psn]
        ranked = sorted(
            (s for s in needy if s != psn),
            key=lambda s: vcap[s] * 1e6 + d_psn[s],
        )
        for target in ranked:
            dij = d_psn[target]
            # hasFeasibleHop(psn, target, dij)
            d_target = dist_mat[target]
            feasible = False
            for r in range(n):
                if r == psn:
                    continue
                is_target = r == target
                if (not is_target) and (not is_psn[r]):
                    continue
                if d_psn[r] > range_m:
                    continue
                drj = 0.0 if is_target else d_target[r]
                if (not is_target) and drj >= dij - ROUTING_EPS:
                    continue
                if (not is_target) and max_hops >= 2 and drj > max_hop_bound:
                    continue
                if vcap[r] < need_v:
                    feasible = True
                    break
            if feasible:
                if dij > d_max:
                    d_max = dij
                picks.append((psn, target, dij))
                break

    # Pass 2: select best next hop r* in R_i(j)
    is_dg = routing == "distanceGreedy"
    b_floor = (
        threshold_voltage(theta_res, V_CAP_MIN, V_CAP_MAX)
        if (policy == "criticality" and ssn_crit)
        else 0.0
    )

    for psn, target, dij in picks:
        d_psn = dist_mat[psn]
        d_target = dist_mat[target]
        best = -1
        best_cost = math.inf
        best_drj = math.inf
        for r in range(n):
            if r == psn:
                continue
            is_target = r == target
            if (not is_target) and (not is_psn[r]):
                continue
            if d_psn[r] > range_m:
                continue
            drj = 0.0 if is_target else d_target[r]
            if (not is_target) and drj >= dij - ROUTING_EPS:
                continue
            if (not is_target) and max_hops >= 2 and drj > max_hop_bound:
                continue
            if vcap[r] >= need_v:
                continue
            if is_dg:
                cost = drj
            else:
                en_r = float(normalized_energy(vcap[r]))
                cost = alpha * (drj / d_max) + (1.0 - alpha) * (1.0 - en_r)
            if cost < best_cost - ROUTING_EPS or (
                cost < best_cost + ROUTING_EPS and drj < best_drj
            ):
                best_cost = cost
                best_drj = drj
                best = r
        if best >= 0:
            pairs[psn] = best
            if policy == "criticality" and ssn_crit:
                relaxed[psn] = vcap[psn] < b_floor

    return pairs, relaxed
