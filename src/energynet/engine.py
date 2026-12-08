"""Vectorized multi-lane NumPy simulation engine (lux-driven, K donors -> 1 SSN)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np

from .harvest import harvest_power
from .metrics import RunSummary
from .params import (
    ATMEGA328P_PROFILE,
    DEFAULT_N_ETX,
    DEFAULT_NODE_MODEL,
    NodeModel,
    PowerProfile,
    REC_MAX_S,
    REC_MIN_S,
    STEP_S,
    T_BURST_MIN_S,
    T_DATA_NET_REC_S,
    T_DATA_NET_S,
    T_ENERGY_NET_REC_S,
    T_ENERGY_NET_S,
    T_INT_S,
    TwinQuirks,
)
from .scalar import ScalarLaneSpec, run_scalar_lane
from .storage import leakage_power
from .timing import clamp_n

POLICY_A: int = 0
POLICY_B: int = 1
POLICY_C: int = 2
_POLICY_MAP: dict[str, int] = {"A": POLICY_A, "B": POLICY_B, "C": POLICY_C}
OUTAGE_RECOVERY_V: float = 0.05
# Below this lane count, pure-Python scalar execution beats NumPy per-step dispatch overhead.
_SCALAR_LANE_THRESHOLD: int = 4


@dataclass(frozen=True)
class BatchLaneSpec:
    """Batch specification for N independent lux-driven lanes with K donors -> 1 SSN.

    Array shapes:
    - donor_lux, donor_face, etx_lux: (N,) for K=1 or (N, K) for general K
    - ssn_lux, ssn_face: (N,) or scalar broadcast to (N,)
    - etx_enabled: (N,) bool or scalar bool
    - policy: sequence of "A"/"B"/"C" of length N, or single policy string
    - theta_res, theta_crit: (N,) float or scalar float
    """

    donor_lux: np.ndarray
    ssn_lux: np.ndarray
    etx_lux: np.ndarray
    donor_face: np.ndarray | float = 1.0
    ssn_face: np.ndarray | float = 1.0
    donors_concurrent: bool = True
    topology: str = "single_hop"  # "single_hop" | "two_hop"
    ern_lux: np.ndarray | float = 0.0
    ern_face: np.ndarray | float = 1.0
    hop2_etx_lux: np.ndarray | float = 0.0
    criticality_reference: str = "ssn"
    etx_enabled: np.ndarray | bool = True
    policy: Sequence[str] | str = "A"
    theta_res: np.ndarray | float = 0.0
    theta_crit: np.ndarray | float = 0.2
    timing_mode: str = "derived"
    n_etx: int = DEFAULT_N_ETX
    t_burst_max_s: float = math.inf
    p_etx_w: float = 17.48e-3
    hours: float = 48.0
    step_s: float = STEP_S
    series_dt_override: float | None = None
    record_series: bool = True
    profile: PowerProfile = ATMEGA328P_PROFILE
    node_model: NodeModel = field(default_factory=lambda: DEFAULT_NODE_MODEL)
    quirks: TwinQuirks = field(default_factory=TwinQuirks)
    data_enabled: bool = True


def _as_2d_lk(arr: np.ndarray | float, n_lanes: int, k_donors: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 0:
        return np.full((k_donors, n_lanes), float(a), dtype=np.float64)
    if a.ndim == 1:
        if k_donors == 1 and a.shape[0] == n_lanes:
            return np.ascontiguousarray(a.reshape(1, n_lanes))
        if a.shape[0] == k_donors:
            return np.broadcast_to(a.reshape(k_donors, 1), (k_donors, n_lanes)).copy()
        raise ValueError(f"Cannot broadcast shape {a.shape} to (L={n_lanes}, K={k_donors})")
    if a.shape == (n_lanes, k_donors):
        return np.ascontiguousarray(a.T)
    raise ValueError(f"Expected shape ({n_lanes}, {k_donors}), got {a.shape}")


def _as_1d_l(arr: np.ndarray | float, n_lanes: int, dtype: type = np.float64) -> np.ndarray:
    a = np.asarray(arr, dtype=dtype)
    if a.ndim == 0:
        return np.full(n_lanes, a.item(), dtype=dtype)
    if a.shape == (n_lanes,):
        return np.ascontiguousarray(a)
    raise ValueError(f"Expected shape ({n_lanes},), got {a.shape}")


def _run_batch_via_scalar(
    spec: BatchLaneSpec,
    donor_lux: np.ndarray,
    donor_face: np.ndarray,
    etx_lux: np.ndarray,
    ssn_lux: np.ndarray,
    ssn_face: np.ndarray,
    etx_enabled: np.ndarray,
    policies: list[str],
    theta_res: np.ndarray,
    theta_crit: np.ndarray,
) -> RunSummary:
    k_donors, n_lanes = donor_lux.shape
    results = []
    for i in range(n_lanes):
        sca = run_scalar_lane(
            ScalarLaneSpec(
                donor_lux=tuple(float(donor_lux[k, i]) for k in range(k_donors)),
                donor_face=tuple(float(donor_face[k, i]) for k in range(k_donors)),
                etx_lux_per_donor=tuple(float(etx_lux[k, i]) for k in range(k_donors)),
                ssn_lux=float(ssn_lux[i]),
                ssn_face=float(ssn_face[i]),
                donors_concurrent=spec.donors_concurrent,
                etx_enabled=bool(etx_enabled[i]),
                policy=policies[i],
                theta_res=float(theta_res[i]),
                theta_crit=float(theta_crit[i]),
                timing_mode=spec.timing_mode,
                n_etx=spec.n_etx,
                t_burst_max_s=spec.t_burst_max_s,
                p_etx_w=spec.p_etx_w,
                hours=spec.hours,
                step_s=spec.step_s,
                series_dt_override=spec.series_dt_override,
                profile=spec.profile,
                node_model=spec.node_model,
                quirks=spec.quirks,
                data_enabled=spec.data_enabled,
            )
        )
        results.append(sca)

    series_t = results[0].series_t if (spec.record_series and n_lanes > 0) else None
    series_v = (
        np.stack([r.series_v_ssn for r in results], axis=0)
        if (spec.record_series and n_lanes > 0)
        else None
    )
    return RunSummary(
        duration=np.array([r.ssn.duration for r in results], dtype=np.float64),
        e_harvested=np.array([r.ssn.e_harvested for r in results], dtype=np.float64),
        e_local=np.array([r.ssn.e_local for r in results], dtype=np.float64),
        e_etx_received=np.array([r.ssn.e_etx_received for r in results], dtype=np.float64),
        e_wasted=np.array([r.ssn.e_wasted for r in results], dtype=np.float64),
        e_utilized=np.array([r.ssn.e_utilized for r in results], dtype=np.float64),
        e_accumulated=np.array([r.ssn.e_accumulated for r in results], dtype=np.float64),
        outage_count=np.array([r.ssn.outage_count for r in results], dtype=np.int64),
        outage_time=np.array([r.ssn.outage_time for r in results], dtype=np.float64),
        outage_pct=np.array([r.ssn.outage_pct for r in results], dtype=np.float64),
        first_outage_t=np.array(
            [np.nan if r.ssn.first_outage_t is None else r.ssn.first_outage_t for r in results],
            dtype=np.float64,
        ),
        data_slots=np.array([r.ssn.data_slots for r in results], dtype=np.int64),
        data_missed=np.array([r.ssn.data_missed for r in results], dtype=np.int64),
        v_mean=np.array([r.ssn.v_mean for r in results], dtype=np.float64),
        v_std=np.array([r.ssn.v_std for r in results], dtype=np.float64),
        v_lo=np.array([r.ssn.v_lo for r in results], dtype=np.float64),
        v_hi=np.array([r.ssn.v_hi for r in results], dtype=np.float64),
        avg_illum=np.array([r.ssn.avg_illum for r in results], dtype=np.float64),
        avg_illum_eff=np.array([r.ssn.avg_illum_eff for r in results], dtype=np.float64),
        illum_gain_pct=np.array([r.ssn.illum_gain_pct for r in results], dtype=np.float64),
        donor_e_etx_sent=np.array(
            [[d.e_etx_sent for d in r.donors] for r in results], dtype=np.float64
        ),
        donor_e_harvested=np.array(
            [[d.e_harvested for d in r.donors] for r in results], dtype=np.float64
        ),
        donor_e_wasted=np.array(
            [[d.e_wasted for d in r.donors] for r in results], dtype=np.float64
        ),
        donor_outage_time=np.array(
            [[d.outage_time for d in r.donors] for r in results], dtype=np.float64
        ),
        donor_etx_bursts=np.array(
            [[d.etx_bursts for d in r.donors] for r in results], dtype=np.int64
        ),
        series_t=series_t,
        series_v_ssn=series_v,
    )


def _run_batch_two_hop_via_scalar(
    spec: BatchLaneSpec,
    psn_lux: np.ndarray,
    psn_face: np.ndarray,
    hop1_etx_lux: np.ndarray,
    ern_lux: np.ndarray,
    ern_face: np.ndarray,
    hop2_etx_lux: np.ndarray,
    ssn_lux: np.ndarray,
    ssn_face: np.ndarray,
    etx_enabled: np.ndarray,
    policies: list[str],
    theta_res: np.ndarray,
    theta_crit: np.ndarray,
) -> RunSummary:
    n_lanes = psn_lux.shape[0]
    results = []
    for i in range(n_lanes):
        sca = run_scalar_lane(
            ScalarLaneSpec(
                donor_lux=(float(psn_lux[i]),),
                donor_face=(float(psn_face[i]),),
                etx_lux_per_donor=(float(hop1_etx_lux[i]),),
                ssn_lux=float(ssn_lux[i]),
                ssn_face=float(ssn_face[i]),
                topology="two_hop",
                ern_lux=float(ern_lux[i]),
                ern_face=float(ern_face[i]),
                hop2_etx_lux=float(hop2_etx_lux[i]),
                criticality_reference=spec.criticality_reference,
                etx_enabled=bool(etx_enabled[i]),
                policy=policies[i],
                theta_res=float(theta_res[i]),
                theta_crit=float(theta_crit[i]),
                timing_mode=spec.timing_mode,
                n_etx=spec.n_etx,
                t_burst_max_s=spec.t_burst_max_s,
                p_etx_w=spec.p_etx_w,
                hours=spec.hours,
                step_s=spec.step_s,
                series_dt_override=spec.series_dt_override,
                profile=spec.profile,
                node_model=spec.node_model,
                quirks=spec.quirks,
                data_enabled=spec.data_enabled,
            )
        )
        results.append(sca)

    series_t = results[0].series_t if (spec.record_series and n_lanes > 0) else None
    series_v = (
        np.stack([r.series_v_ssn for r in results], axis=0)
        if (spec.record_series and n_lanes > 0)
        else None
    )
    return RunSummary(
        duration=np.array([r.ssn.duration for r in results], dtype=np.float64),
        e_harvested=np.array([r.ssn.e_harvested for r in results], dtype=np.float64),
        e_local=np.array([r.ssn.e_local for r in results], dtype=np.float64),
        e_etx_received=np.array([r.ssn.e_etx_received for r in results], dtype=np.float64),
        e_wasted=np.array([r.ssn.e_wasted for r in results], dtype=np.float64),
        e_utilized=np.array([r.ssn.e_utilized for r in results], dtype=np.float64),
        e_accumulated=np.array([r.ssn.e_accumulated for r in results], dtype=np.float64),
        outage_count=np.array([r.ssn.outage_count for r in results], dtype=np.int64),
        outage_time=np.array([r.ssn.outage_time for r in results], dtype=np.float64),
        outage_pct=np.array([r.ssn.outage_pct for r in results], dtype=np.float64),
        first_outage_t=np.array(
            [np.nan if r.ssn.first_outage_t is None else r.ssn.first_outage_t for r in results],
            dtype=np.float64,
        ),
        data_slots=np.array([r.ssn.data_slots for r in results], dtype=np.int64),
        data_missed=np.array([r.ssn.data_missed for r in results], dtype=np.int64),
        v_mean=np.array([r.ssn.v_mean for r in results], dtype=np.float64),
        v_std=np.array([r.ssn.v_std for r in results], dtype=np.float64),
        v_lo=np.array([r.ssn.v_lo for r in results], dtype=np.float64),
        v_hi=np.array([r.ssn.v_hi for r in results], dtype=np.float64),
        avg_illum=np.array([r.ssn.avg_illum for r in results], dtype=np.float64),
        avg_illum_eff=np.array([r.ssn.avg_illum_eff for r in results], dtype=np.float64),
        illum_gain_pct=np.array([r.ssn.illum_gain_pct for r in results], dtype=np.float64),
        donor_e_etx_sent=np.array([[r.donors[0].e_etx_sent] for r in results], dtype=np.float64),
        donor_e_harvested=np.array([[r.donors[0].e_harvested] for r in results], dtype=np.float64),
        donor_e_wasted=np.array([[r.donors[0].e_wasted] for r in results], dtype=np.float64),
        donor_outage_time=np.array([[r.donors[0].outage_time] for r in results], dtype=np.float64),
        donor_etx_bursts=np.array([[r.donors[0].etx_bursts] for r in results], dtype=np.int64),
        series_t=series_t,
        series_v_ssn=series_v,
        ern_e_etx_sent=np.array([r.ern.e_etx_sent for r in results if r.ern is not None], dtype=np.float64),
        ern_e_etx_received=np.array([r.ern.e_etx_received for r in results if r.ern is not None], dtype=np.float64),
        ern_e_harvested=np.array([r.ern.e_harvested for r in results if r.ern is not None], dtype=np.float64),
        ern_e_wasted=np.array([r.ern.e_wasted for r in results if r.ern is not None], dtype=np.float64),
        ern_outage_time=np.array([r.ern.outage_time for r in results if r.ern is not None], dtype=np.float64),
        ern_avg_illum=np.array([r.ern.avg_illum for r in results if r.ern is not None], dtype=np.float64),
    )


def _run_batch_two_hop_vector(
    spec: BatchLaneSpec,
    psn_lux: np.ndarray,
    psn_face: np.ndarray,
    hop1_etx_lux: np.ndarray,
    ern_lux: np.ndarray,
    ern_face: np.ndarray,
    hop2_etx_lux: np.ndarray,
    ssn_lux: np.ndarray,
    ssn_face: np.ndarray,
    etx_enabled: np.ndarray,
    policy_code: np.ndarray,
    theta_res: np.ndarray,
    theta_crit: np.ndarray,
) -> RunSummary:
    """Vectorized NumPy execution for two-hop PSN -> ERN -> SSN chains."""
    n_lanes = psn_lux.shape[0]
    model = spec.node_model
    profile = spec.profile
    quirks = spec.quirks

    standby_w = profile.standby_mw / 1000.0
    uplink_w = profile.data_uplink_mw / 1000.0
    phase_a_w = standby_w + uplink_w
    sleep_w = profile.deep_sleep_mw / 1000.0
    p_etx_w = spec.p_etx_w

    v_max = model.v_cap_max
    v_min = model.v_cap_min
    v_max_sq = v_max * v_max
    v_min_sq = v_min * v_min
    v_span_sq = v_max_sq - v_min_sq
    inv_v_span_sq = 1.0 / v_span_sq if v_span_sq > 0.0 else 0.0
    c_f = model.capacitance_f
    half_c = 0.5 * c_f
    two_over_c = 2.0 / c_f
    e_max = half_c * v_max_sq
    e_window_full = max(0.0, half_c * v_span_sq)
    v_restart = min(v_max, v_min + model.v_restart_delta_v)
    strict_hyst = v_restart > v_min
    v_outage_rec = v_min + OUTAGE_RECOVERY_V

    quad_leak = model.cap_leak_exp == 2.0
    c_ref = model.cap_leak_iref_a / (model.cap_leak_vref * model.cap_leak_vref)
    c_ex_base = model.cap_excess_leak_a / (v_max * v_max)
    i_q = model.ic_quiescent_a
    hold_h = model.cap_excess_hold_h
    tau_h = model.cap_excess_tau_h

    total_s = spec.hours * 3600.0
    series_dt = (
        spec.series_dt_override
        if spec.series_dt_override is not None
        else max(5.0, total_s / 1400.0)
    )
    derived = spec.timing_mode == "derived"
    dur_a = T_DATA_NET_S
    dur_b = T_DATA_NET_REC_S
    dur_c = T_ENERGY_NET_S
    dur_d = T_ENERGY_NET_REC_S
    n_rep = clamp_n(spec.n_etx)
    rep_dur = dur_c + dur_d
    cycle_len_etx = max(T_INT_S, dur_a + dur_b + n_rep * rep_dur)
    cycle_len = cycle_len_etx if (derived or np.any(etx_enabled)) else T_INT_S
    bursts_start = dur_a + dur_b
    hop1_dur = dur_c / 2.0
    hop2_dur = dur_c / 2.0
    burst_ceiling = min(spec.t_burst_max_s, T_INT_S)
    imm_ref = spec.criticality_reference == "immediate_receiver"

    # Precompute constant ambient and ETX-on harvest powers
    psn_p_in = np.asarray(harvest_power(psn_lux, psn_face, model), dtype=np.float64)
    ern_p_in = np.asarray(harvest_power(ern_lux, ern_face, model), dtype=np.float64)
    ssn_p_in = np.asarray(harvest_power(ssn_lux, ssn_face, model), dtype=np.float64)

    psn_p_in_sleep = psn_p_in - sleep_w
    psn_p_in_phase_a = psn_p_in - phase_a_w
    ern_p_in_sleep = ern_p_in - sleep_w
    ern_p_in_phase_a = ern_p_in - phase_a_w
    ssn_p_in_sleep = ssn_p_in - sleep_w
    ssn_p_in_phase_a = ssn_p_in - phase_a_w

    has_h1 = hop1_etx_lux > 0.0
    ern_p_rx_on = np.where(
        has_h1,
        np.asarray(harvest_power(ern_lux + np.where(has_h1, hop1_etx_lux, 0.0), ern_face, model), dtype=np.float64)
        - ern_p_in,
        0.0,
    )
    has_h2 = hop2_etx_lux > 0.0
    ssn_p_rx_on = np.where(
        has_h2,
        np.asarray(harvest_power(ssn_lux + np.where(has_h2, hop2_etx_lux, 0.0), ssn_face, model), dtype=np.float64)
        - ssn_p_in,
        0.0,
    )

    def _allowance_1d(p_in_arr: np.ndarray, rx_in_arr: np.ndarray | float, s_loss_val: float) -> np.ndarray:
        if not np.any(etx_enabled):
            return np.zeros(n_lanes, dtype=np.float64)
        if not derived:
            return np.where(etx_enabled, float(n_rep), 0.0)
        drain = np.maximum(0.0, p_etx_w + standby_w + s_loss_val - p_in_arr)
        sur = p_in_arr - sleep_w - s_loss_val + rx_in_arr
        pos_d = drain > 1e-9
        t_raw = np.where(pos_d, e_window_full / np.where(pos_d, drain, 1.0), math.inf)
        b_full = np.where(
            ~np.isfinite(t_raw),
            burst_ceiling,
            np.where(t_raw < T_BURST_MIN_S, 0.0, np.minimum(t_raw, burst_ceiling)),
        )
        rb = np.maximum(T_BURST_MIN_S, b_full)
        e_burst = drain * rb
        valid = etx_enabled & (sur > 0.0) & (e_burst > 0.0)
        return np.where(valid, (sur * T_INT_S) / np.where(valid, e_burst, 1.0), 0.0)

    s_loss_init = float(leakage_power(v_max, None, model))

    psn_v = np.full(n_lanes, v_max, dtype=np.float64)
    psn_locked = np.zeros(n_lanes, dtype=bool)
    ern_v = np.full(n_lanes, v_max, dtype=np.float64)
    ern_locked = np.zeros(n_lanes, dtype=bool)
    ssn_v = np.full(n_lanes, v_max, dtype=np.float64)
    ssn_locked = np.zeros(n_lanes, dtype=bool)

    ern_rx_in_w = np.zeros(n_lanes, dtype=np.float64)
    ern_rx_j = np.zeros(n_lanes, dtype=np.float64)

    h1_next_ready = np.full(n_lanes, bursts_start, dtype=np.float64)
    h1_end_t = np.full(n_lanes, -1.0, dtype=np.float64)
    h1_budget = _allowance_1d(psn_p_in, 0.0, s_loss_init)
    h1_open = np.zeros(n_lanes, dtype=bool)
    h1_admitted = np.zeros(n_lanes, dtype=bool)

    h2_next_ready = np.full(n_lanes, bursts_start, dtype=np.float64)
    h2_end_t = np.full(n_lanes, -1.0, dtype=np.float64)
    h2_budget = _allowance_1d(ern_p_in, 0.0, s_loss_init)
    h2_open = np.zeros(n_lanes, dtype=bool)
    h2_admitted = np.zeros(n_lanes, dtype=bool)

    min_ready1 = bursts_start
    max_end1 = -1.0
    any_h1_open = False
    min_ready2 = bursts_start
    max_end2 = -1.0
    any_h2_open = False

    any_psn_locked = False
    any_ern_locked = False
    any_ssn_locked = False
    any_out_latch = False

    # Accumulators
    e_local = np.zeros(n_lanes, dtype=np.float64)
    e_etx_received = np.zeros(n_lanes, dtype=np.float64)
    e_wasted_acc = np.zeros(n_lanes, dtype=np.float64)
    outage_count = np.zeros(n_lanes, dtype=np.int64)
    outage_time = np.zeros(n_lanes, dtype=np.float64)
    first_outage_t = np.full(n_lanes, np.nan, dtype=np.float64)
    out_latch = np.zeros(n_lanes, dtype=bool)
    data_slots = np.zeros(n_lanes, dtype=np.int64)
    data_missed = np.zeros(n_lanes, dtype=np.int64)
    v_sum = np.zeros(n_lanes, dtype=np.float64)
    v_sq_sum = np.zeros(n_lanes, dtype=np.float64)
    v_lo = np.full(n_lanes, np.inf, dtype=np.float64)
    v_hi = np.full(n_lanes, -np.inf, dtype=np.float64)
    illum_eff_sum = np.zeros(n_lanes, dtype=np.float64)

    psn_e_etx_sent = np.zeros(n_lanes, dtype=np.float64)
    psn_e_wasted_acc = np.zeros(n_lanes, dtype=np.float64)
    psn_outage_time = np.zeros(n_lanes, dtype=np.float64)
    psn_etx_bursts = np.zeros(n_lanes, dtype=np.int64)
    psn_tx_prev = np.zeros(n_lanes, dtype=bool)

    ern_e_etx_sent = np.zeros(n_lanes, dtype=np.float64)
    ern_e_etx_received = np.zeros(n_lanes, dtype=np.float64)
    ern_e_wasted_acc = np.zeros(n_lanes, dtype=np.float64)
    ern_outage_time = np.zeros(n_lanes, dtype=np.float64)

    steps = math.ceil(total_s / spec.step_s)
    series_t_arr: np.ndarray | None = None
    series_v_arr: np.ndarray | None = None
    sample_step_set: dict[int, int] = {}
    if spec.record_series and series_dt > 0.0:
        st_list: list[float] = []
        last_st = -1e12
        t_scan = 0.0
        for i in range(steps):
            dt_scan = min(spec.step_s, total_s - t_scan)
            if dt_scan <= 0.0:
                break
            if t_scan - last_st >= series_dt:
                last_st = t_scan
                sample_step_set[i] = len(st_list)
                st_list.append(t_scan)
            t_scan += dt_scan
        series_t_arr = np.asarray(st_list, dtype=np.float64)
        series_v_arr = np.empty((n_lanes, len(st_list)), dtype=np.float64)

    buf_v2 = np.empty(n_lanes, dtype=np.float64)
    buf_leak = np.empty(n_lanes, dtype=np.float64)
    buf_energy = np.empty(n_lanes, dtype=np.float64)
    buf_wasted = np.empty(n_lanes, dtype=np.float64)
    buf_ploc = np.empty(n_lanes, dtype=np.float64)
    buf_pnet = np.empty(n_lanes, dtype=np.float64)
    h1_tx_act = np.zeros(n_lanes, dtype=bool)
    h2_tx_act = np.zeros(n_lanes, dtype=bool)
    any_h1_tx = False
    any_h2_tx = False

    any_etx_lane = bool(np.any(etx_enabled))
    has_non_a_policy = bool(np.any(policy_code != POLICY_A))
    prev_phase_a = False
    cycle_t = 0.0
    t = 0.0
    t_sum = 0.0
    step_s_ref = spec.step_s

    np_mul = np.multiply
    np_sub = np.subtract
    np_clip = np.clip
    np_sqrt = np.sqrt
    np_max = np.maximum
    np_min = np.minimum

    def _try_open_hop(
        idx: np.ndarray,
        donor_v: np.ndarray,
        donor_lk: np.ndarray,
        donor_p_in: np.ndarray,
        rx_in_arr: np.ndarray | float,
        ref_v_arr: np.ndarray,
        end_t_arr: np.ndarray,
        budget_arr: np.ndarray,
        next_ready_arr: np.ndarray,
        admitted_arr: np.ndarray,
        s_loss_val: float,
        t_now: float,
    ) -> float:
        dv = donor_v[idx]
        dlk = donor_lk[idx]
        dp_in = donor_p_in[idx]
        pol = policy_code[idx]
        tres = theta_res[idx]
        tcrit = theta_crit[idx]
        rv = ref_v_arr[idx]
        rec_en = np.clip((rv * rv - v_min_sq) * inv_v_span_sq, 0.0, 1.0)

        starved = dlk | (dv <= v_min)
        p_net_probe = dp_in - (standby_w + s_loss_val) - p_etx_w
        e_post = np.clip(half_c * dv * dv + p_net_probe * T_BURST_MIN_S, 0.0, e_max)
        v_post = np.sqrt(two_over_c * e_post)
        en_post = np.clip((v_post * v_post - v_min_sq) * inv_v_span_sq, 0.0, 1.0)

        if not has_non_a_policy:
            admit = (~starved) & (en_post >= 0.0)
            v_res = np.full(idx.shape, v_min, dtype=np.float64)
        else:
            admit_a = en_post >= 0.0
            admit_b = en_post >= tres
            admit_c = admit_b | ((rec_en <= tcrit) & admit_a)
            admit = (~starved) & np.where(
                pol == POLICY_A, admit_a, np.where(pol == POLICY_B, admit_b, admit_c)
            )
            v_theta = np.sqrt(v_min_sq + tres * v_span_sq)
            v_res = np.where(
                pol == POLICY_A,
                v_min,
                np.where(pol == POLICY_B, v_theta, np.where(rec_en <= tcrit, v_min, v_theta)),
            )

        drain = np.maximum(0.0, p_etx_w + standby_w + s_loss_val - dp_in)
        rx_sub = rx_in_arr[idx] if isinstance(rx_in_arr, np.ndarray) else rx_in_arr
        sur = dp_in - sleep_w - s_loss_val + rx_sub

        de_sur = np.maximum(0.0, half_c * (dv * dv - v_res * v_res))
        pos_d = drain > 1e-9
        t_b_raw = np.where(pos_d, de_sur / np.where(pos_d, drain, 1.0), math.inf)
        burst_s = np.where(
            ~np.isfinite(t_b_raw),
            burst_ceiling,
            np.where(t_b_raw < T_BURST_MIN_S, 0.0, np.minimum(t_b_raw, burst_ceiling)),
        )

        opened = admit & (burst_s > 0.0)
        rejected = ~opened
        new_max_end = -1.0

        if opened.any():
            o_idx = idx[opened]
            b_o = burst_s[opened]
            d_o = drain[opened]
            s_o = sur[opened]
            end_o = t_now + b_o
            end_t_arr[o_idx] = end_o
            budget_arr[o_idx] -= 1.0
            spent_o = d_o * b_o
            pos_s = s_o > 1e-9
            rec_o = np.where(
                pos_s, np.clip(spent_o / np.where(pos_s, s_o, 1.0), REC_MIN_S, REC_MAX_S), REC_MAX_S
            )
            next_ready_arr[o_idx] = end_o + rec_o
            admitted_arr[o_idx] = True
            new_max_end = float(end_o.max())

        if rejected.any():
            r_idx = idx[rejected]
            d_r = drain[rejected]
            s_r = sur[rejected]
            pos_dr = d_r > 1e-9
            t_fr = np.where(pos_dr, e_window_full / np.where(pos_dr, d_r, 1.0), math.inf)
            b_fr = np.where(
                ~np.isfinite(t_fr),
                burst_ceiling,
                np.where(t_fr < T_BURST_MIN_S, 0.0, np.minimum(t_fr, burst_ceiling)),
            )
            rb_r = np.maximum(T_BURST_MIN_S, b_fr)
            spent_r = d_r * rb_r
            pos_sr = s_r > 1e-9
            rec_r = np.where(
                pos_sr, np.clip(spent_r / np.where(pos_sr, s_r, 1.0), REC_MIN_S, REC_MAX_S), REC_MAX_S
            )
            next_ready_arr[r_idx] = t_now + rec_r

        return new_max_end

    for step_i in range(steps):
        step_dt = step_s_ref if (total_s - t) >= step_s_ref else (total_s - t)
        if step_dt <= 0.0:
            break
        age_h = t / 3600.0
        decay = 1.0 if (not (tau_h > 0.0) or age_h <= hold_h) else math.exp(-(age_h - hold_h) / tau_h)
        c_leak_tot = c_ref + c_ex_base * decay
        if quad_leak:
            s_loss = v_max * (c_leak_tot * v_max_sq + i_q)
        else:
            s_loss = float(leakage_power(v_max, age_h, model))

        cycle_wrapped = (cycle_t + step_dt) >= cycle_len
        phase_a = cycle_t < dur_a
        in_burst_win = cycle_t >= bursts_start

        fixed_phase = 0  # 0=other, 1=C1, 2=C2
        if not derived and in_burst_win:
            since_b = cycle_t - bursts_start
            k_rep = math.floor(since_b / rep_dur)
            if k_rep < n_rep:
                offset = since_b - k_rep * rep_dur
                if offset < hop1_dur:
                    fixed_phase = 1
                elif offset < hop1_dur + hop2_dur:
                    fixed_phase = 2

        # --- Scheduling ---
        if derived and any_etx_lane:
            if in_burst_win:
                # Hop 1 (PSN -> ERN)
                if t >= min_ready1:
                    can1 = etx_enabled & (t >= h1_next_ready) & (h1_budget > 0.0)
                    if t < max_end1:
                        can1 &= ~(t < h1_end_t)
                    if t < max_end2:
                        can1 &= ~(t < h2_end_t)
                    if can1.any():
                        m1 = _try_open_hop(
                            np.flatnonzero(can1),
                            psn_v, psn_locked, psn_p_in, 0.0,
                            ern_v if imm_ref else ssn_v,
                            h1_end_t, h1_budget, h1_next_ready, h1_admitted,
                            s_loss, t,
                        )
                        if m1 > max_end1:
                            max_end1 = m1
                    elig1 = etx_enabled & (h1_budget > 0.0)
                    min_ready1 = float(h1_next_ready[elig1].min()) if elig1.any() else math.inf

                # Hop 2 (ERN -> SSN) — serialized against just-updated h1_end_t
                if t >= min_ready2:
                    can2 = etx_enabled & (t >= h2_next_ready) & (h2_budget > 0.0)
                    if t < max_end2:
                        can2 &= ~(t < h2_end_t)
                    if t < max_end1:
                        can2 &= ~(t < h1_end_t)
                    if can2.any():
                        m2 = _try_open_hop(
                            np.flatnonzero(can2),
                            ern_v, ern_locked, ern_p_in, ern_rx_in_w,
                            ssn_v,
                            h2_end_t, h2_budget, h2_next_ready, h2_admitted,
                            s_loss, t,
                        )
                        if m2 > max_end2:
                            max_end2 = m2
                    elig2 = etx_enabled & (h2_budget > 0.0)
                    min_ready2 = float(h2_next_ready[elig2].min()) if elig2.any() else math.inf

                # Phase C1 takes precedence over C2 (matching JS if/else if)
                if t < max_end1:
                    np.less(t, h1_end_t, out=h1_open)
                    any_h1_open = bool(h1_open.any())
                elif any_h1_open:
                    h1_open.fill(False)
                    any_h1_open = False

                if t < max_end2:
                    np.less(t, h2_end_t, out=h2_open)
                    if any_h1_open:
                        h2_open &= ~h1_open
                    any_h2_open = bool(h2_open.any())
                elif any_h2_open:
                    h2_open.fill(False)
                    any_h2_open = False
            elif not quirks.burst_carryover:
                if any_h1_open:
                    h1_open.fill(False)
                    any_h1_open = False
                if any_h2_open:
                    h2_open.fill(False)
                    any_h2_open = False
        elif not derived:
            if fixed_phase == 1 and any_etx_lane:
                rising1 = etx_enabled & (~h1_open)
                if rising1.any():
                    idx = np.flatnonzero(rising1)
                    h1_open[idx] = True
                    any_h1_open = True
                    dv, dlk, dp_in = psn_v[idx], psn_locked[idx], psn_p_in[idx]
                    pol, tres, tcrit = policy_code[idx], theta_res[idx], theta_crit[idx]
                    rv = (ern_v if imm_ref else ssn_v)[idx]
                    rec_en = np.clip((rv * rv - v_min_sq) * inv_v_span_sq, 0.0, 1.0)
                    starved = dlk | (dv <= v_min)
                    e_post = np.clip(half_c * dv * dv + (dp_in - (standby_w + s_loss) - p_etx_w) * hop1_dur, 0.0, e_max)
                    en_post = np.clip((two_over_c * e_post - v_min_sq) * inv_v_span_sq, 0.0, 1.0)
                    admit_a = en_post >= 0.0
                    admit_b = en_post >= tres
                    admit_c = admit_b | ((rec_en <= tcrit) & admit_a)
                    h1_admitted[idx] = (~starved) & np.where(pol == POLICY_A, admit_a, np.where(pol == POLICY_B, admit_b, admit_c))
            elif any_h1_open:
                h1_open.fill(False)
                any_h1_open = False

            if fixed_phase == 2 and any_etx_lane:
                rising2 = etx_enabled & (~h2_open)
                if rising2.any():
                    idx = np.flatnonzero(rising2)
                    h2_open[idx] = True
                    any_h2_open = True
                    dv, dlk, dp_in = ern_v[idx], ern_locked[idx], ern_p_in[idx]
                    pol, tres, tcrit = policy_code[idx], theta_res[idx], theta_crit[idx]
                    rv = ssn_v[idx]
                    rec_en = np.clip((rv * rv - v_min_sq) * inv_v_span_sq, 0.0, 1.0)
                    starved = dlk | (dv <= v_min)
                    e_post = np.clip(half_c * dv * dv + (dp_in - (standby_w + s_loss) - p_etx_w) * hop2_dur, 0.0, e_max)
                    en_post = np.clip((two_over_c * e_post - v_min_sq) * inv_v_span_sq, 0.0, 1.0)
                    admit_a = en_post >= 0.0
                    admit_b = en_post >= tres
                    admit_c = admit_b | ((rec_en <= tcrit) & admit_a)
                    h2_admitted[idx] = (~starved) & np.where(pol == POLICY_A, admit_a, np.where(pol == POLICY_B, admit_b, admit_c))
            elif any_h2_open:
                h2_open.fill(False)
                any_h2_open = False

        # --- Lockouts and active TX masks ---
        if quirks.bill_locked_donor:
            if any_h1_open:
                np.logical_and(h1_open, h1_admitted, out=h1_tx_act)
                any_h1_tx = bool(h1_tx_act.any())
            elif any_h1_tx:
                h1_tx_act.fill(False)
                any_h1_tx = False
            if any_h2_open:
                np.logical_and(h2_open, h2_admitted, out=h2_tx_act)
                any_h2_tx = bool(h2_tx_act.any())
            elif any_h2_tx:
                h2_tx_act.fill(False)
                any_h2_tx = False

            if strict_hyst:
                if any_psn_locked or float(psn_v.min()) <= v_min:
                    psn_locked |= psn_v <= v_min
                    psn_locked &= ~(psn_v >= v_restart)
                    any_psn_locked = bool(psn_locked.any())
                if any_ern_locked or float(ern_v.min()) <= v_min:
                    ern_locked |= ern_v <= v_min
                    ern_locked &= ~(ern_v >= v_restart)
                    any_ern_locked = bool(ern_locked.any())
            else:
                psn_locked[:] = np.where(psn_v <= v_min, True, np.where(psn_locked & (psn_v >= v_restart), False, psn_locked))
                ern_locked[:] = np.where(ern_v <= v_min, True, np.where(ern_locked & (ern_v >= v_restart), False, ern_locked))
                any_psn_locked = bool(psn_locked.any())
                any_ern_locked = bool(ern_locked.any())
        else:
            if strict_hyst:
                if any_psn_locked or float(psn_v.min()) <= v_min:
                    psn_locked |= psn_v <= v_min
                    psn_locked &= ~(psn_v >= v_restart)
                    any_psn_locked = bool(psn_locked.any())
                if any_ern_locked or float(ern_v.min()) <= v_min:
                    ern_locked |= ern_v <= v_min
                    ern_locked &= ~(ern_v >= v_restart)
                    any_ern_locked = bool(ern_locked.any())
            else:
                psn_locked[:] = np.where(psn_v <= v_min, True, np.where(psn_locked & (psn_v >= v_restart), False, psn_locked))
                ern_locked[:] = np.where(ern_v <= v_min, True, np.where(ern_locked & (ern_v >= v_restart), False, ern_locked))
                any_psn_locked = bool(psn_locked.any())
                any_ern_locked = bool(ern_locked.any())

            if any_h1_open:
                h1_tx_act[:] = h1_open & h1_admitted & (~psn_locked)
                any_h1_tx = bool(h1_tx_act.any())
            elif any_h1_tx:
                h1_tx_act.fill(False)
                any_h1_tx = False
            if any_h2_open:
                h2_tx_act[:] = h2_open & h2_admitted & (~ern_locked)
                any_h2_tx = bool(h2_tx_act.any())
            elif any_h2_tx:
                h2_tx_act.fill(False)
                any_h2_tx = False

        # --- Integrate PSN ---
        np_mul(psn_v, psn_v, out=buf_v2)
        if quad_leak:
            np_mul(buf_v2, c_leak_tot, out=buf_leak)
            buf_leak += i_q
            buf_leak *= psn_v
        else:
            buf_leak[:] = leakage_power(psn_v, age_h, model)

        if not any_psn_locked and not any_h1_tx:
            np_sub(psn_p_in_phase_a if phase_a else psn_p_in_sleep, buf_leak, out=buf_pnet)
        else:
            if phase_a:
                buf_ploc.fill(phase_a_w)
            elif any_h1_tx:
                buf_ploc.fill(sleep_w)
                buf_ploc[h1_tx_act] = standby_w
            else:
                buf_ploc.fill(sleep_w)
            if any_psn_locked:
                buf_ploc[psn_locked] = 0.0
            np_sub(psn_p_in, buf_ploc, out=buf_pnet)
            if any_h1_tx:
                buf_pnet[h1_tx_act] -= p_etx_w
            buf_pnet -= buf_leak

        np_mul(buf_v2, half_c, out=buf_energy)
        buf_pnet *= step_dt
        buf_energy += buf_pnet
        np_sub(buf_energy, e_max, out=buf_wasted)
        np_max(buf_wasted, 0.0, out=buf_wasted)
        np_clip(buf_energy, 0.0, e_max, out=buf_energy)
        buf_energy *= two_over_c
        np_sqrt(buf_energy, out=psn_v)

        psn_e_wasted_acc += buf_wasted
        if any_h1_tx:
            psn_e_etx_sent[h1_tx_act] += p_etx_w * step_dt
            rising_tx = h1_tx_act & (~psn_tx_prev)
            if rising_tx.any():
                psn_etx_bursts[rising_tx] += 1
            psn_tx_prev[:] = h1_tx_act
        elif psn_tx_prev.any():
            psn_tx_prev.fill(False)
        if any_psn_locked:
            psn_outage_time[psn_locked] += step_dt

        # --- Integrate ERN ---
        np_mul(ern_v, ern_v, out=buf_v2)
        if quad_leak:
            np_mul(buf_v2, c_leak_tot, out=buf_leak)
            buf_leak += i_q
            buf_leak *= ern_v
        else:
            buf_leak[:] = leakage_power(ern_v, age_h, model)

        if not any_ern_locked and not any_h2_tx:
            np_sub(ern_p_in_phase_a if phase_a else ern_p_in_sleep, buf_leak, out=buf_pnet)
        else:
            if phase_a:
                buf_ploc.fill(phase_a_w)
            elif any_h2_tx:
                buf_ploc.fill(sleep_w)
                buf_ploc[h2_tx_act] = standby_w
            else:
                buf_ploc.fill(sleep_w)
            if any_ern_locked:
                buf_ploc[ern_locked] = 0.0
            np_sub(ern_p_in, buf_ploc, out=buf_pnet)
            if any_h2_tx:
                buf_pnet[h2_tx_act] -= p_etx_w
            buf_pnet -= buf_leak

        if any_h1_tx:
            buf_pnet[h1_tx_act] += ern_p_rx_on[h1_tx_act]
            ern_rx_j[h1_tx_act] += ern_p_rx_on[h1_tx_act] * step_dt
            ern_e_etx_received[h1_tx_act] += ern_p_rx_on[h1_tx_act] * step_dt

        np_mul(buf_v2, half_c, out=buf_energy)
        buf_pnet *= step_dt
        buf_energy += buf_pnet
        np_sub(buf_energy, e_max, out=buf_wasted)
        np_max(buf_wasted, 0.0, out=buf_wasted)
        np_clip(buf_energy, 0.0, e_max, out=buf_energy)
        buf_energy *= two_over_c
        np_sqrt(buf_energy, out=ern_v)

        ern_e_wasted_acc += buf_wasted
        if any_h2_tx:
            ern_e_etx_sent[h2_tx_act] += p_etx_w * step_dt
        if any_ern_locked:
            ern_outage_time[ern_locked] += step_dt

        # --- Integrate SSN ---
        if strict_hyst:
            if any_ssn_locked or float(ssn_v.min()) <= v_min:
                ssn_locked |= ssn_v <= v_min
                ssn_locked &= ~(ssn_v >= v_restart)
                any_ssn_locked = bool(ssn_locked.any())
        else:
            ssn_locked[:] = np.where(ssn_v <= v_min, True, np.where(ssn_locked & (ssn_v >= v_restart), False, ssn_locked))
            any_ssn_locked = bool(ssn_locked.any())

        np_mul(ssn_v, ssn_v, out=buf_v2)
        if quad_leak:
            np_mul(buf_v2, c_leak_tot, out=buf_leak)
            buf_leak += i_q
            buf_leak *= ssn_v
        else:
            buf_leak[:] = leakage_power(ssn_v, age_h, model)

        if not any_ssn_locked:
            loc_scalar = phase_a_w if phase_a else sleep_w
            np_sub(ssn_p_in_phase_a if phase_a else ssn_p_in_sleep, buf_leak, out=buf_pnet)
            e_local += loc_scalar * step_dt
        else:
            buf_ploc.fill(phase_a_w if phase_a else sleep_w)
            buf_ploc[ssn_locked] = 0.0
            np_sub(ssn_p_in, buf_ploc, out=buf_pnet)
            buf_pnet -= buf_leak
            e_local += buf_ploc * step_dt

        if any_h2_tx:
            buf_pnet[h2_tx_act] += ssn_p_rx_on[h2_tx_act]

        np_mul(buf_v2, half_c, out=buf_energy)
        buf_pnet *= step_dt
        buf_energy += buf_pnet
        np_sub(buf_energy, e_max, out=buf_wasted)
        np_max(buf_wasted, 0.0, out=buf_wasted)
        np_clip(buf_energy, 0.0, e_max, out=buf_energy)
        buf_energy *= two_over_c
        np_sqrt(buf_energy, out=ssn_v)

        if any_h2_tx:
            e_etx_received[h2_tx_act] += ssn_p_rx_on[h2_tx_act] * step_dt
            illum_eff_sum[h2_tx_act] += hop2_etx_lux[h2_tx_act] * step_dt
        e_wasted_acc += buf_wasted

        if any_ssn_locked:
            outage_time[ssn_locked] += step_dt
            new_out = ssn_locked & (~out_latch)
            if new_out.any():
                out_latch[new_out] = True
                any_out_latch = True
                outage_count[new_out] += 1
                first_mask = new_out & np.isnan(first_outage_t)
                if first_mask.any():
                    first_outage_t[first_mask] = t
        if any_out_latch:
            rec_mask = (~ssn_locked) & out_latch & (ssn_v > v_outage_rec)
            if rec_mask.any():
                out_latch[rec_mask] = False
                any_out_latch = bool(out_latch.any())

        if spec.data_enabled and phase_a and not prev_phase_a:
            data_slots += 1
            if any_ssn_locked:
                data_missed[ssn_locked] += 1
        prev_phase_a = phase_a

        t_sum += step_dt
        v_sum += ssn_v * step_dt
        np_mul(ssn_v, ssn_v, out=buf_v2)
        v_sq_sum += buf_v2 * step_dt
        np_min(v_lo, ssn_v, out=v_lo)
        np_max(v_hi, ssn_v, out=v_hi)

        s_idx = sample_step_set.get(step_i)
        if s_idx is not None and series_v_arr is not None:
            series_v_arr[:, s_idx] = ssn_v

        if cycle_wrapped:
            ern_rx_in_w[:] = ern_rx_j / cycle_len
            ern_rx_j.fill(0.0)
            if any_etx_lane:
                h1_budget = _allowance_1d(psn_p_in, 0.0, s_loss)
                h2_budget = _allowance_1d(ern_p_in, ern_rx_in_w, s_loss)
                elig1 = etx_enabled & (h1_budget > 0.0)
                min_ready1 = float(h1_next_ready[elig1].min()) if elig1.any() else math.inf
                elig2 = etx_enabled & (h2_budget > 0.0)
                min_ready2 = float(h2_next_ready[elig2].min()) if elig2.any() else math.inf

        t += step_dt
        cycle_t = (cycle_t + step_dt) % cycle_len

    dur_arr = np.full(n_lanes, t_sum, dtype=np.float64)
    e_harvested = ssn_p_in * t_sum
    v_mean = v_sum / t_sum if t_sum > 0.0 else np.zeros(n_lanes, dtype=np.float64)
    v_var = (
        np.maximum(0.0, v_sq_sum / t_sum - v_mean * v_mean)
        if t_sum > 0.0
        else np.zeros(n_lanes, dtype=np.float64)
    )
    e_util = np.maximum(0.0, e_harvested - e_wasted_acc)
    e_accum = e_util + e_etx_received
    illum_sum_arr = ssn_lux * t_sum
    total_illum_eff_sum = illum_sum_arr + illum_eff_sum
    avg_illum = ssn_lux.copy()
    avg_illum_eff = total_illum_eff_sum / t_sum if t_sum > 0.0 else np.zeros(n_lanes, dtype=np.float64)
    illum_gain_pct = np.where(
        illum_sum_arr > 0.0,
        (total_illum_eff_sum - illum_sum_arr) / np.where(illum_sum_arr > 0.0, illum_sum_arr, 1.0),
        0.0,
    )

    return RunSummary(
        duration=dur_arr,
        e_harvested=e_harvested,
        e_local=e_local,
        e_etx_received=e_etx_received,
        e_wasted=e_wasted_acc,
        e_utilized=e_util,
        e_accumulated=e_accum,
        outage_count=outage_count,
        outage_time=outage_time,
        outage_pct=outage_time / t_sum if t_sum > 0.0 else np.zeros(n_lanes, dtype=np.float64),
        first_outage_t=first_outage_t,
        data_slots=data_slots,
        data_missed=data_missed,
        v_mean=v_mean,
        v_std=np.sqrt(v_var),
        v_lo=v_lo,
        v_hi=v_hi,
        avg_illum=avg_illum,
        avg_illum_eff=avg_illum_eff,
        illum_gain_pct=illum_gain_pct,
        donor_e_etx_sent=psn_e_etx_sent.reshape(n_lanes, 1),
        donor_e_harvested=(psn_p_in * t_sum).reshape(n_lanes, 1),
        donor_e_wasted=psn_e_wasted_acc.reshape(n_lanes, 1),
        donor_outage_time=psn_outage_time.reshape(n_lanes, 1),
        donor_etx_bursts=psn_etx_bursts.reshape(n_lanes, 1),
        series_t=series_t_arr,
        series_v_ssn=series_v_arr,
        ern_e_etx_sent=ern_e_etx_sent,
        ern_e_etx_received=ern_e_etx_received,
        ern_e_harvested=ern_p_in * t_sum,
        ern_e_wasted=ern_e_wasted_acc,
        ern_outage_time=ern_outage_time,
        ern_avg_illum=ern_lux.copy(),
    )


def run_batch(
    spec: BatchLaneSpec,
    *,
    backend: Literal["auto", "vector", "scalar"] = "auto",
) -> RunSummary:
    """Execute a batch of independent lanes in lockstep with vectorized NumPy operations."""
    donor_lux_in = np.asarray(spec.donor_lux, dtype=np.float64)
    if donor_lux_in.ndim == 1:
        n_lanes = donor_lux_in.shape[0]
        k_donors = 1
    elif donor_lux_in.ndim == 2:
        n_lanes, k_donors = donor_lux_in.shape
    else:
        raise ValueError(f"donor_lux must be 1D or 2D, got ndim={donor_lux_in.ndim}")

    donor_lux = _as_2d_lk(donor_lux_in, n_lanes, k_donors)  # (K, L)
    donor_face = _as_2d_lk(spec.donor_face, n_lanes, k_donors)  # (K, L)
    etx_lux = _as_2d_lk(spec.etx_lux, n_lanes, k_donors)  # (K, L)
    ssn_lux = _as_1d_l(spec.ssn_lux, n_lanes, np.float64)
    ssn_face = _as_1d_l(spec.ssn_face, n_lanes, np.float64)
    etx_enabled = _as_1d_l(spec.etx_enabled, n_lanes, bool)
    theta_res = _as_1d_l(spec.theta_res, n_lanes, np.float64)
    theta_crit = _as_1d_l(spec.theta_crit, n_lanes, np.float64)

    if isinstance(spec.policy, str):
        policy_list = [spec.policy] * n_lanes
        policy_code = np.full(n_lanes, _POLICY_MAP[spec.policy], dtype=np.int8)
    else:
        policy_list = list(spec.policy)
        policy_code = np.asarray([_POLICY_MAP[p] for p in policy_list], dtype=np.int8)
        if policy_code.shape != (n_lanes,):
            raise ValueError(f"policy length {policy_code.shape[0]} != n_lanes {n_lanes}")

    if spec.topology == "two_hop":
        if k_donors != 1:
            raise ValueError("topology='two_hop' requires single PSN per lane (K=1)")
        ern_lux_1d = _as_1d_l(spec.ern_lux, n_lanes, np.float64)
        ern_face_1d = _as_1d_l(spec.ern_face, n_lanes, np.float64)
        hop2_lux_1d = _as_1d_l(spec.hop2_etx_lux, n_lanes, np.float64)
        if backend == "scalar" or (backend == "auto" and n_lanes <= _SCALAR_LANE_THRESHOLD):
            return _run_batch_two_hop_via_scalar(
                spec,
                donor_lux[0], donor_face[0], etx_lux[0],
                ern_lux_1d, ern_face_1d, hop2_lux_1d,
                ssn_lux, ssn_face,
                etx_enabled, policy_list, theta_res, theta_crit,
            )
        return _run_batch_two_hop_vector(
            spec,
            donor_lux[0], donor_face[0], etx_lux[0],
            ern_lux_1d, ern_face_1d, hop2_lux_1d,
            ssn_lux, ssn_face,
            etx_enabled, policy_code, theta_res, theta_crit,
        )

    if backend == "scalar" or (backend == "auto" and n_lanes <= _SCALAR_LANE_THRESHOLD):
        return _run_batch_via_scalar(
            spec,
            donor_lux,
            donor_face,
            etx_lux,
            ssn_lux,
            ssn_face,
            etx_enabled,
            policy_list,
            theta_res,
            theta_crit,
        )

    model = spec.node_model
    profile = spec.profile
    quirks = spec.quirks

    standby_w = profile.standby_mw / 1000.0
    uplink_w = profile.data_uplink_mw / 1000.0
    phase_a_w = standby_w + uplink_w
    sleep_w = profile.deep_sleep_mw / 1000.0
    p_etx_w = spec.p_etx_w

    v_max = model.v_cap_max
    v_min = model.v_cap_min
    v_max_sq = v_max * v_max
    v_min_sq = v_min * v_min
    v_span_sq = v_max_sq - v_min_sq
    inv_v_span_sq = 1.0 / v_span_sq if v_span_sq > 0.0 else 0.0
    c_f = model.capacitance_f
    half_c = 0.5 * c_f
    two_over_c = 2.0 / c_f
    e_max = half_c * v_max_sq
    e_window_full = max(0.0, half_c * v_span_sq)
    v_restart = min(v_max, v_min + model.v_restart_delta_v)
    strict_hyst = v_restart > v_min
    v_outage_rec = v_min + OUTAGE_RECOVERY_V

    quad_leak = model.cap_leak_exp == 2.0
    c_ref = model.cap_leak_iref_a / (model.cap_leak_vref * model.cap_leak_vref)
    c_ex_base = model.cap_excess_leak_a / (v_max * v_max)
    i_q = model.ic_quiescent_a
    hold_h = model.cap_excess_hold_h
    tau_h = model.cap_excess_tau_h

    total_s = spec.hours * 3600.0
    series_dt = (
        spec.series_dt_override
        if spec.series_dt_override is not None
        else max(5.0, total_s / 1400.0)
    )
    derived = spec.timing_mode == "derived"
    dur_a = T_DATA_NET_S
    dur_b = T_DATA_NET_REC_S
    dur_c = T_ENERGY_NET_S
    dur_d = T_ENERGY_NET_REC_S
    n_rep = clamp_n(spec.n_etx)
    rep_dur = dur_c + dur_d
    cycle_len_etx = max(T_INT_S, dur_a + dur_b + n_rep * rep_dur)
    if not derived and cycle_len_etx > T_INT_S and not np.all(etx_enabled) and np.any(etx_enabled):
        raise ValueError("Mixed etx_enabled with n_etx > 7 in fixed timing mode is not supported in one batch")
    cycle_len = cycle_len_etx if (derived or np.any(etx_enabled)) else T_INT_S
    bursts_start = dur_a + dur_b
    hop1_dur = dur_c
    burst_ceiling = min(spec.t_burst_max_s, T_INT_S)

    # Precompute constant ambient harvest powers
    donor_p_in = np.asarray(harvest_power(donor_lux, donor_face, model), dtype=np.float64)
    ssn_p_in = np.asarray(harvest_power(ssn_lux, ssn_face, model), dtype=np.float64)
    donor_p_in_sleep = donor_p_in - sleep_w
    donor_p_in_phase_a = donor_p_in - phase_a_w
    ssn_p_in_sleep = ssn_p_in - sleep_w
    ssn_p_in_phase_a = ssn_p_in - phase_a_w

    # Precompute K=1 ETX harvest increment
    ssn_p_etx_rx_k1: np.ndarray | None = None
    if k_donors == 1:
        has_lx = etx_lux[0] > 0.0
        p_tot_k1 = np.asarray(
            harvest_power(ssn_lux + np.where(has_lx, etx_lux[0], 0.0), ssn_face, model),
            dtype=np.float64,
        )
        ssn_p_etx_rx_k1 = np.where(has_lx, p_tot_k1 - ssn_p_in, 0.0)

    def _compute_allowances(s_loss_val: float) -> np.ndarray:
        out = np.zeros((k_donors, n_lanes), dtype=np.float64)
        if not np.any(etx_enabled):
            return out
        if not derived:
            out[:, etx_enabled] = float(n_rep)
            return out
        for k in range(k_donors):
            drain = np.maximum(0.0, p_etx_w + standby_w + s_loss_val - donor_p_in[k])
            sur = donor_p_in[k] - sleep_w - s_loss_val
            pos_d = drain > 1e-9
            t_raw = np.where(pos_d, e_window_full / np.where(pos_d, drain, 1.0), math.inf)
            b_full = np.where(
                ~np.isfinite(t_raw),
                burst_ceiling,
                np.where(t_raw < T_BURST_MIN_S, 0.0, np.minimum(t_raw, burst_ceiling)),
            )
            rb = np.maximum(T_BURST_MIN_S, b_full)
            e_burst = drain * rb
            valid = etx_enabled & (sur > 0.0) & (e_burst > 0.0)
            out[k] = np.where(valid, (sur * T_INT_S) / np.where(valid, e_burst, 1.0), 0.0)
        return out

    s_loss_init = float(leakage_power(v_max, None, model))

    donor_v = np.full((k_donors, n_lanes), v_max, dtype=np.float64)
    donor_locked = np.zeros((k_donors, n_lanes), dtype=bool)
    donor_next_ready = np.full((k_donors, n_lanes), bursts_start, dtype=np.float64)
    donor_end_t = np.full((k_donors, n_lanes), -1.0, dtype=np.float64)
    donor_budget = _compute_allowances(s_loss_init)
    donor_open = np.zeros((k_donors, n_lanes), dtype=bool)
    donor_admitted = np.zeros((k_donors, n_lanes), dtype=bool)

    # Scalar event-horizon trackers per donor to skip empty array work on >90% of steps
    min_ready_t = [bursts_start] * k_donors
    max_end_t = [-1.0] * k_donors
    donor_any_open = [False] * k_donors

    ssn_v = np.full(n_lanes, v_max, dtype=np.float64)
    ssn_locked = np.zeros(n_lanes, dtype=bool)
    any_ssn_locked = False
    any_out_latch = False
    donor_any_locked = [False] * k_donors

    e_local = np.zeros(n_lanes, dtype=np.float64)
    e_etx_received = np.zeros(n_lanes, dtype=np.float64)
    e_wasted_acc = np.zeros(n_lanes, dtype=np.float64)
    outage_count = np.zeros(n_lanes, dtype=np.int64)
    outage_time = np.zeros(n_lanes, dtype=np.float64)
    first_outage_t = np.full(n_lanes, np.nan, dtype=np.float64)
    out_latch = np.zeros(n_lanes, dtype=bool)
    data_slots = np.zeros(n_lanes, dtype=np.int64)
    data_missed = np.zeros(n_lanes, dtype=np.int64)
    v_sum = np.zeros(n_lanes, dtype=np.float64)
    v_sq_sum = np.zeros(n_lanes, dtype=np.float64)
    v_lo = np.full(n_lanes, np.inf, dtype=np.float64)
    v_hi = np.full(n_lanes, -np.inf, dtype=np.float64)
    illum_eff_sum = np.zeros(n_lanes, dtype=np.float64)

    donor_e_etx_sent = np.zeros((k_donors, n_lanes), dtype=np.float64)
    donor_e_wasted_acc = np.zeros((k_donors, n_lanes), dtype=np.float64)
    donor_outage_time = np.zeros((k_donors, n_lanes), dtype=np.float64)
    donor_etx_bursts = np.zeros((k_donors, n_lanes), dtype=np.int64)
    donor_tx_prev = np.zeros((k_donors, n_lanes), dtype=bool)

    steps = math.ceil(total_s / spec.step_s)
    series_t_arr: np.ndarray | None = None
    series_v_arr: np.ndarray | None = None
    sample_step_set: dict[int, int] = {}
    if spec.record_series and series_dt > 0.0:
        st_list: list[float] = []
        last_st = -1e12
        t_scan = 0.0
        for i in range(steps):
            dt_scan = min(spec.step_s, total_s - t_scan)
            if dt_scan <= 0.0:
                break
            if t_scan - last_st >= series_dt:
                last_st = t_scan
                sample_step_set[i] = len(st_list)
                st_list.append(t_scan)
            t_scan += dt_scan
        series_t_arr = np.asarray(st_list, dtype=np.float64)
        series_v_arr = np.empty((n_lanes, len(st_list)), dtype=np.float64)

    buf_v2 = np.empty(n_lanes, dtype=np.float64)
    buf_leak = np.empty(n_lanes, dtype=np.float64)
    buf_energy = np.empty(n_lanes, dtype=np.float64)
    buf_wasted = np.empty(n_lanes, dtype=np.float64)
    buf_ploc = np.empty(n_lanes, dtype=np.float64)
    buf_pnet = np.empty(n_lanes, dtype=np.float64)
    buf_rx_lux = np.empty(n_lanes, dtype=np.float64)
    buf_p_rx = np.empty(n_lanes, dtype=np.float64)
    donor_tx_active = np.zeros((k_donors, n_lanes), dtype=bool)
    donor_any_tx = [False] * k_donors

    any_etx_lane = bool(np.any(etx_enabled))
    has_non_a_policy = bool(np.any(policy_code != POLICY_A))
    prev_phase_a = False
    cycle_t = 0.0
    t = 0.0
    t_sum = 0.0
    step_s_ref = spec.step_s

    # Fast local references for numpy ufuncs
    np_mul = np.multiply
    np_sub = np.subtract
    np_clip = np.clip
    np_sqrt = np.sqrt
    np_max = np.maximum
    np_min = np.minimum

    for step_i in range(steps):
        step_dt = step_s_ref if (total_s - t) >= step_s_ref else (total_s - t)
        if step_dt <= 0.0:
            break
        age_h = t / 3600.0
        decay = 1.0 if (not (tau_h > 0.0) or age_h <= hold_h) else math.exp(-(age_h - hold_h) / tau_h)
        c_leak_tot = c_ref + c_ex_base * decay
        if quad_leak:
            s_loss = v_max * (c_leak_tot * v_max_sq + i_q)
        else:
            s_loss = float(leakage_power(v_max, age_h, model))

        cycle_wrapped = (cycle_t + step_dt) >= cycle_len
        phase_a = cycle_t < dur_a
        in_burst_win = cycle_t >= bursts_start

        fixed_c1 = False
        if not derived and in_burst_win:
            since_b = cycle_t - bursts_start
            k_rep = math.floor(since_b / rep_dur)
            if k_rep < n_rep and (since_b - k_rep * rep_dur) < hop1_dur:
                fixed_c1 = True

        # --- ETX scheduling / admission ---
        if derived and any_etx_lane:
            if in_burst_win:
                for k in range(k_donors):
                    if t >= min_ready_t[k]:
                        in_fl = t < donor_end_t[k] if t < max_end_t[k] else None
                        if in_fl is None:
                            can_open = etx_enabled & (t >= donor_next_ready[k]) & (donor_budget[k] > 0.0)
                        else:
                            can_open = etx_enabled & (~in_fl) & (t >= donor_next_ready[k]) & (donor_budget[k] > 0.0)
                        if not spec.donors_concurrent and k_donors > 1 and can_open.any():
                            for j in range(k_donors):
                                if j != k and t < max_end_t[j]:
                                    can_open &= ~(t < donor_end_t[j])
                        if can_open.any():
                            idx = np.flatnonzero(can_open)
                            dv = donor_v[k, idx]
                            dlk = donor_locked[k, idx]
                            dp_in = donor_p_in[k, idx]
                            pol = policy_code[idx]
                            tres = theta_res[idx]
                            tcrit = theta_crit[idx]

                            sv = ssn_v[idx]
                            rec_en = np.clip((sv * sv - v_min_sq) * inv_v_span_sq, 0.0, 1.0)

                            starved = dlk | (dv <= v_min)
                            p_net_probe = dp_in - (standby_w + s_loss) - p_etx_w
                            e_post = np.clip(half_c * dv * dv + p_net_probe * T_BURST_MIN_S, 0.0, e_max)
                            v_post = np.sqrt(two_over_c * e_post)
                            en_post = np.clip((v_post * v_post - v_min_sq) * inv_v_span_sq, 0.0, 1.0)

                            if not has_non_a_policy:
                                admit = (~starved) & (en_post >= 0.0)
                            else:
                                admit_a = en_post >= 0.0
                                admit_b = en_post >= tres
                                admit_c = admit_b | ((rec_en <= tcrit) & admit_a)
                                admit = (~starved) & np.where(
                                    pol == POLICY_A,
                                    admit_a,
                                    np.where(pol == POLICY_B, admit_b, admit_c),
                                )

                            drain = np.maximum(0.0, p_etx_w + standby_w + s_loss - dp_in)
                            sur = dp_in - sleep_w - s_loss

                            if not has_non_a_policy:
                                v_res = np.full(idx.shape, v_min, dtype=np.float64)
                            else:
                                v_theta = np.sqrt(v_min_sq + tres * v_span_sq)
                                v_res = np.where(
                                    pol == POLICY_A,
                                    v_min,
                                    np.where(
                                        pol == POLICY_B,
                                        v_theta,
                                        np.where(rec_en <= tcrit, v_min, v_theta),
                                    ),
                                )

                            de_sur = np.maximum(0.0, half_c * (dv * dv - v_res * v_res))
                            pos_d = drain > 1e-9
                            t_b_raw = np.where(pos_d, de_sur / np.where(pos_d, drain, 1.0), math.inf)
                            burst_s = np.where(
                                ~np.isfinite(t_b_raw),
                                burst_ceiling,
                                np.where(t_b_raw < T_BURST_MIN_S, 0.0, np.minimum(t_b_raw, burst_ceiling)),
                            )

                            opened = admit & (burst_s > 0.0)
                            rejected = ~opened

                            if opened.any():
                                o_idx = idx[opened]
                                b_o = burst_s[opened]
                                d_o = drain[opened]
                                s_o = sur[opened]
                                end_o = t + b_o
                                donor_end_t[k, o_idx] = end_o
                                donor_budget[k, o_idx] -= 1.0
                                spent_o = d_o * b_o
                                pos_s = s_o > 1e-9
                                rec_o = np.where(
                                    pos_s,
                                    np.clip(spent_o / np.where(pos_s, s_o, 1.0), REC_MIN_S, REC_MAX_S),
                                    REC_MAX_S,
                                )
                                donor_next_ready[k, o_idx] = end_o + rec_o
                                donor_admitted[k, o_idx] = True
                                max_o = float(end_o.max())
                                if max_o > max_end_t[k]:
                                    max_end_t[k] = max_o

                            if rejected.any():
                                r_idx = idx[rejected]
                                d_r = drain[rejected]
                                s_r = sur[rejected]
                                pos_dr = d_r > 1e-9
                                t_fr = np.where(pos_dr, e_window_full / np.where(pos_dr, d_r, 1.0), math.inf)
                                b_fr = np.where(
                                    ~np.isfinite(t_fr),
                                    burst_ceiling,
                                    np.where(t_fr < T_BURST_MIN_S, 0.0, np.minimum(t_fr, burst_ceiling)),
                                )
                                rb_r = np.maximum(T_BURST_MIN_S, b_fr)
                                spent_r = d_r * rb_r
                                pos_sr = s_r > 1e-9
                                rec_r = np.where(
                                    pos_sr,
                                    np.clip(spent_r / np.where(pos_sr, s_r, 1.0), REC_MIN_S, REC_MAX_S),
                                    REC_MAX_S,
                                )
                                donor_next_ready[k, r_idx] = t + rec_r

                        # Recompute scalar horizon for next eligible open
                        elig = etx_enabled & (donor_budget[k] > 0.0)
                        if elig.any():
                            min_ready_t[k] = float(donor_next_ready[k, elig].min())
                        else:
                            min_ready_t[k] = math.inf

                    if t < max_end_t[k]:
                        np.less(t, donor_end_t[k], out=donor_open[k])
                        donor_any_open[k] = bool(donor_open[k].any())
                    elif donor_any_open[k]:
                        donor_open[k].fill(False)
                        donor_any_open[k] = False
            elif not quirks.burst_carryover:
                for k in range(k_donors):
                    if donor_any_open[k]:
                        donor_open[k].fill(False)
                        donor_any_open[k] = False
        elif not derived:
            if fixed_c1 and any_etx_lane:
                for k in range(k_donors):
                    rising = etx_enabled & (~donor_open[k])
                    if rising.any():
                        idx = np.flatnonzero(rising)
                        donor_open[k, idx] = True
                        donor_any_open[k] = True
                        dv = donor_v[k, idx]
                        dlk = donor_locked[k, idx]
                        dp_in = donor_p_in[k, idx]
                        pol = policy_code[idx]
                        tres = theta_res[idx]
                        tcrit = theta_crit[idx]
                        sv = ssn_v[idx]
                        rec_en = np.clip((sv * sv - v_min_sq) * inv_v_span_sq, 0.0, 1.0)

                        starved = dlk | (dv <= v_min)
                        p_net_probe = dp_in - (standby_w + s_loss) - p_etx_w
                        e_post = np.clip(half_c * dv * dv + p_net_probe * hop1_dur, 0.0, e_max)
                        v_post = np.sqrt(two_over_c * e_post)
                        en_post = np.clip((v_post * v_post - v_min_sq) * inv_v_span_sq, 0.0, 1.0)

                        admit_a = en_post >= 0.0
                        admit_b = en_post >= tres
                        admit_c = admit_b | ((rec_en <= tcrit) & admit_a)
                        admit = (~starved) & np.where(
                            pol == POLICY_A,
                            admit_a,
                            np.where(pol == POLICY_B, admit_b, admit_c),
                        )
                        donor_admitted[k, idx] = admit
            else:
                for k in range(k_donors):
                    if donor_any_open[k]:
                        donor_open[k].fill(False)
                        donor_any_open[k] = False

        # --- Donor lockout and ETX TX/RX ---
        for k in range(k_donors):
            dv = donor_v[k]
            dlk = donor_locked[k]
            if quirks.bill_locked_donor:
                if donor_any_open[k]:
                    np.logical_and(donor_open[k], donor_admitted[k], out=donor_tx_active[k])
                    donor_any_tx[k] = bool(donor_tx_active[k].any())
                elif donor_any_tx[k]:
                    donor_tx_active[k].fill(False)
                    donor_any_tx[k] = False

                # Update lockout fast path
                if strict_hyst:
                    if donor_any_locked[k] or float(dv.min()) <= v_min:
                        dlk |= dv <= v_min
                        dlk &= ~(dv >= v_restart)
                        donor_any_locked[k] = bool(dlk.any())
                else:
                    dlk[:] = np.where(dv <= v_min, True, np.where(dlk & (dv >= v_restart), False, dlk))
                    donor_any_locked[k] = bool(dlk.any())
            else:
                if strict_hyst:
                    if donor_any_locked[k] or float(dv.min()) <= v_min:
                        dlk |= dv <= v_min
                        dlk &= ~(dv >= v_restart)
                        donor_any_locked[k] = bool(dlk.any())
                else:
                    dlk[:] = np.where(dv <= v_min, True, np.where(dlk & (dv >= v_restart), False, dlk))
                    donor_any_locked[k] = bool(dlk.any())

                if donor_any_open[k]:
                    donor_tx_active[k][:] = donor_open[k] & donor_admitted[k] & (~dlk)
                    donor_any_tx[k] = bool(donor_tx_active[k].any())
                elif donor_any_tx[k]:
                    donor_tx_active[k].fill(False)
                    donor_any_tx[k] = False

        # --- Integrate donors ---
        for k in range(k_donors):
            dv = donor_v[k]
            dlk = donor_locked[k]
            tx_act = donor_tx_active[k]
            any_tx_k = donor_any_tx[k]
            any_lk_k = donor_any_locked[k]

            np_mul(dv, dv, out=buf_v2)
            if quad_leak:
                np_mul(buf_v2, c_leak_tot, out=buf_leak)
                buf_leak += i_q
                buf_leak *= dv
            else:
                buf_leak[:] = leakage_power(dv, age_h, model)

            if not any_lk_k and not any_tx_k:
                src = donor_p_in_phase_a[k] if phase_a else donor_p_in_sleep[k]
                np_sub(src, buf_leak, out=buf_pnet)
            else:
                if phase_a:
                    buf_ploc.fill(phase_a_w)
                elif any_tx_k:
                    buf_ploc.fill(sleep_w)
                    buf_ploc[tx_act] = standby_w
                else:
                    buf_ploc.fill(sleep_w)
                if any_lk_k:
                    buf_ploc[dlk] = 0.0
                np_sub(donor_p_in[k], buf_ploc, out=buf_pnet)
                if any_tx_k:
                    buf_pnet[tx_act] -= p_etx_w
                buf_pnet -= buf_leak

            np_mul(buf_v2, half_c, out=buf_energy)
            buf_pnet *= step_dt
            buf_energy += buf_pnet
            np_sub(buf_energy, e_max, out=buf_wasted)
            np_max(buf_wasted, 0.0, out=buf_wasted)
            np_clip(buf_energy, 0.0, e_max, out=buf_energy)
            buf_energy *= two_over_c
            np_sqrt(buf_energy, out=dv)

            donor_e_wasted_acc[k] += buf_wasted
            if any_tx_k:
                donor_e_etx_sent[k, tx_act] += p_etx_w * step_dt
                rising_tx = tx_act & (~donor_tx_prev[k])
                if rising_tx.any():
                    donor_etx_bursts[k, rising_tx] += 1
                donor_tx_prev[k] = tx_act
            elif donor_tx_prev[k].any():
                donor_tx_prev[k].fill(False)
            if any_lk_k:
                donor_outage_time[k, dlk] += step_dt

        # --- SSN lockout ---
        if strict_hyst:
            if any_ssn_locked or float(ssn_v.min()) <= v_min:
                ssn_locked |= ssn_v <= v_min
                ssn_locked &= ~(ssn_v >= v_restart)
                any_ssn_locked = bool(ssn_locked.any())
        else:
            ssn_locked[:] = np.where(
                ssn_v <= v_min,
                True,
                np.where(ssn_locked & (ssn_v >= v_restart), False, ssn_locked),
            )
            any_ssn_locked = bool(ssn_locked.any())

        # --- SSN ETX RX ---
        if k_donors == 1:
            any_rx = donor_any_tx[0]
            if any_rx:
                tx0 = donor_tx_active[0]
                buf_rx_lux.fill(0.0)
                buf_rx_lux[tx0] = etx_lux[0, tx0]
                buf_p_rx.fill(0.0)
                buf_p_rx[tx0] = ssn_p_etx_rx_k1[tx0]
        else:
            any_rx = any(donor_any_tx)
            if any_rx:
                buf_rx_lux.fill(0.0)
                for k in range(k_donors):
                    if donor_any_tx[k]:
                        tx_k = donor_tx_active[k]
                        buf_rx_lux[tx_k] += etx_lux[k, tx_k]
                rx_pos = buf_rx_lux > 0.0
                buf_p_rx.fill(0.0)
                if rx_pos.any():
                    buf_p_rx[rx_pos] = (
                        harvest_power(ssn_lux[rx_pos] + buf_rx_lux[rx_pos], ssn_face[rx_pos], model)
                        - ssn_p_in[rx_pos]
                    )
                else:
                    any_rx = False

        # --- SSN leakage & integration ---
        np_mul(ssn_v, ssn_v, out=buf_v2)
        if quad_leak:
            np_mul(buf_v2, c_leak_tot, out=buf_leak)
            buf_leak += i_q
            buf_leak *= ssn_v
        else:
            buf_leak[:] = leakage_power(ssn_v, age_h, model)

        if not any_ssn_locked:
            loc_scalar = phase_a_w if phase_a else sleep_w
            src_ssn = ssn_p_in_phase_a if phase_a else ssn_p_in_sleep
            np_sub(src_ssn, buf_leak, out=buf_pnet)
            e_local += loc_scalar * step_dt
        else:
            buf_ploc.fill(phase_a_w if phase_a else sleep_w)
            buf_ploc[ssn_locked] = 0.0
            np_sub(ssn_p_in, buf_ploc, out=buf_pnet)
            buf_pnet -= buf_leak
            e_local += buf_ploc * step_dt

        if any_rx:
            buf_pnet += buf_p_rx

        np_mul(buf_v2, half_c, out=buf_energy)
        buf_pnet *= step_dt
        buf_energy += buf_pnet
        np_sub(buf_energy, e_max, out=buf_wasted)
        np_max(buf_wasted, 0.0, out=buf_wasted)
        np_clip(buf_energy, 0.0, e_max, out=buf_energy)
        buf_energy *= two_over_c
        np_sqrt(buf_energy, out=ssn_v)

        # --- SSN metrics ---
        if any_rx:
            e_etx_received += buf_p_rx * step_dt
            illum_eff_sum += buf_rx_lux * step_dt
        e_wasted_acc += buf_wasted

        if any_ssn_locked:
            outage_time[ssn_locked] += step_dt
            new_out = ssn_locked & (~out_latch)
            if new_out.any():
                out_latch[new_out] = True
                any_out_latch = True
                outage_count[new_out] += 1
                first_mask = new_out & np.isnan(first_outage_t)
                if first_mask.any():
                    first_outage_t[first_mask] = t
        if any_out_latch:
            rec_mask = (~ssn_locked) & out_latch & (ssn_v > v_outage_rec)
            if rec_mask.any():
                out_latch[rec_mask] = False
                any_out_latch = bool(out_latch.any())

        if spec.data_enabled and phase_a and not prev_phase_a:
            data_slots += 1
            if any_ssn_locked:
                data_missed[ssn_locked] += 1
        prev_phase_a = phase_a

        t_sum += step_dt
        v_sum += ssn_v * step_dt
        np_mul(ssn_v, ssn_v, out=buf_v2)
        v_sq_sum += buf_v2 * step_dt
        np_min(v_lo, ssn_v, out=v_lo)
        np_max(v_hi, ssn_v, out=v_hi)

        s_idx = sample_step_set.get(step_i)
        if s_idx is not None and series_v_arr is not None:
            series_v_arr[:, s_idx] = ssn_v

        if cycle_wrapped and any_etx_lane:
            donor_budget = _compute_allowances(s_loss)
            for k in range(k_donors):
                elig = etx_enabled & (donor_budget[k] > 0.0)
                min_ready_t[k] = float(donor_next_ready[k, elig].min()) if elig.any() else math.inf

        t += step_dt
        cycle_t = (cycle_t + step_dt) % cycle_len

    dur_arr = np.full(n_lanes, t_sum, dtype=np.float64)
    e_harvested = ssn_p_in * t_sum
    v_mean = v_sum / t_sum if t_sum > 0.0 else np.zeros(n_lanes, dtype=np.float64)
    v_var = (
        np.maximum(0.0, v_sq_sum / t_sum - v_mean * v_mean)
        if t_sum > 0.0
        else np.zeros(n_lanes, dtype=np.float64)
    )
    e_util = np.maximum(0.0, e_harvested - e_wasted_acc)
    e_accum = e_util + e_etx_received
    illum_sum_arr = ssn_lux * t_sum
    total_illum_eff_sum = illum_sum_arr + illum_eff_sum
    avg_illum = ssn_lux.copy()
    avg_illum_eff = total_illum_eff_sum / t_sum if t_sum > 0.0 else np.zeros(n_lanes, dtype=np.float64)
    illum_gain_pct = np.where(
        illum_sum_arr > 0.0,
        (total_illum_eff_sum - illum_sum_arr) / np.where(illum_sum_arr > 0.0, illum_sum_arr, 1.0),
        0.0,
    )
    donor_e_harv_tot = (donor_p_in * t_sum).T

    return RunSummary(
        duration=dur_arr,
        e_harvested=e_harvested,
        e_local=e_local,
        e_etx_received=e_etx_received,
        e_wasted=e_wasted_acc,
        e_utilized=e_util,
        e_accumulated=e_accum,
        outage_count=outage_count,
        outage_time=outage_time,
        outage_pct=outage_time / t_sum if t_sum > 0.0 else np.zeros(n_lanes, dtype=np.float64),
        first_outage_t=first_outage_t,
        data_slots=data_slots,
        data_missed=data_missed,
        v_mean=v_mean,
        v_std=np.sqrt(v_var),
        v_lo=v_lo,
        v_hi=v_hi,
        avg_illum=avg_illum,
        avg_illum_eff=avg_illum_eff,
        illum_gain_pct=illum_gain_pct,
        donor_e_etx_sent=donor_e_etx_sent.T.copy(),
        donor_e_harvested=donor_e_harv_tot.copy(),
        donor_e_wasted=donor_e_wasted_acc.T.copy(),
        donor_outage_time=donor_outage_time.T.copy(),
        donor_etx_bursts=donor_etx_bursts.T.copy(),
        series_t=series_t_arr,
        series_v_ssn=series_v_arr,
    )
