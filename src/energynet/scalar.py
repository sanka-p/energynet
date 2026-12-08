"""Pure-Python scalar reference engine: line-faithful port of etxPolicySim.js:runPolicyStudy."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .harvest import harvest_power
from .metrics import NodeSummary, ScalarRunResult
from .optics import etx_lux_at, illuminance_at, receiver_aperture_m2, resolve_two_hop_lux
from .params import (
    ATMEGA328P_PROFILE,
    DEFAULT_N_ETX,
    DEFAULT_NODE_MODEL,
    NodeModel,
    PowerProfile,
    STEP_S,
    T_BURST_MIN_S,
    T_DATA_NET_REC_S,
    T_DATA_NET_S,
    T_ENERGY_NET_REC_S,
    T_ENERGY_NET_S,
    T_INT_S,
    TwinQuirks,
)
from .storage import energy_soc, integrate_capacitor, leakage_power, update_lockout
from .timing import (
    admission_decision,
    clamp_n,
    derived_burst_s,
    derived_recovery_s,
    funded_burst_allowance,
    idle_surplus_w,
    net_burst_drain_w,
    reserve_voltage,
    retry_burst_s,
)

OUTAGE_RECOVERY_V: float = 0.05


@dataclass(frozen=True)
class ScalarLaneSpec:
    """Lux-driven single-lane specification supporting K donors -> 1 SSN or two-hop PSN -> ERN -> SSN."""

    donor_lux: tuple[float, ...]
    donor_face: tuple[float, ...]
    etx_lux_per_donor: tuple[float, ...]
    ssn_lux: float
    ssn_face: float = 1.0
    donors_concurrent: bool = True
    topology: str = "single_hop"  # "single_hop" | "two_hop"
    ern_lux: float = 0.0
    ern_face: float = 1.0
    hop2_etx_lux: float = 0.0
    criticality_reference: str = "ssn"  # "ssn" | "immediate_receiver"
    etx_enabled: bool = True
    policy: str = "A"
    theta_res: float = 0.0
    theta_crit: float = 0.2
    timing_mode: str = "derived"
    n_etx: int = DEFAULT_N_ETX
    t_burst_max_s: float = math.inf
    p_etx_w: float = 17.48e-3
    hours: float = 48.0
    step_s: float = STEP_S
    series_dt_override: float | None = None
    profile: PowerProfile = ATMEGA328P_PROFILE
    node_model: NodeModel = field(default_factory=lambda: DEFAULT_NODE_MODEL)
    quirks: TwinQuirks = field(default_factory=TwinQuirks)
    data_enabled: bool = True


class _NodeAccumulator:
    """Mutable per-node accumulator mirroring metrics.js:MetricsRecorder."""

    __slots__ = (
        "e_harvested",
        "e_local",
        "e_etx_sent",
        "e_etx_received",
        "e_wasted",
        "etx_bursts",
        "outage_count",
        "outage_time",
        "first_outage_t",
        "_out_latch",
        "data_slots",
        "data_missed",
        "t_sum",
        "v_sum",
        "v_sq_sum",
        "v_lo",
        "v_hi",
        "illum_sum",
        "illum_eff_sum",
        "_tx_prev",
        "_phase_prev",
    )

    def __init__(self) -> None:
        self.e_harvested = 0.0
        self.e_local = 0.0
        self.e_etx_sent = 0.0
        self.e_etx_received = 0.0
        self.e_wasted = 0.0
        self.etx_bursts = 0
        self.outage_count = 0
        self.outage_time = 0.0
        self.first_outage_t: float | None = None
        self._out_latch = False
        self.data_slots = 0
        self.data_missed = 0
        self.t_sum = 0.0
        self.v_sum = 0.0
        self.v_sq_sum = 0.0
        self.v_lo = math.inf
        self.v_hi = -math.inf
        self.illum_sum = 0.0
        self.illum_eff_sum = 0.0
        self._tx_prev = False
        self._phase_prev: str | None = None

    def record(
        self,
        *,
        t: float,
        dt: float,
        v_now: float,
        v_min: float,
        p_harvest: float,
        p_local: float,
        p_etx_tx: float,
        p_etx_rx: float,
        rx_lux: float,
        e_wasted: float,
        outage: bool,
        phase: str,
        data_on: bool,
        illum: float,
    ) -> None:
        self.e_harvested += p_harvest * dt
        self.e_local += p_local * dt
        self.e_etx_sent += p_etx_tx * dt
        self.e_etx_received += p_etx_rx * dt
        self.e_wasted += e_wasted

        tx = p_etx_tx > 0.0
        if tx and not self._tx_prev:
            self.etx_bursts += 1
        self._tx_prev = tx

        if outage:
            self.outage_time += dt
            if not self._out_latch:
                self._out_latch = True
                self.outage_count += 1
                if self.first_outage_t is None:
                    self.first_outage_t = t
        elif self._out_latch and v_now > v_min + OUTAGE_RECOVERY_V:
            self._out_latch = False

        if data_on and phase == "A" and self._phase_prev != "A":
            self.data_slots += 1
            if outage:
                self.data_missed += 1
        self._phase_prev = phase

        self.t_sum += dt
        self.v_sum += v_now * dt
        self.v_sq_sum += v_now * v_now * dt
        if v_now < self.v_lo:
            self.v_lo = v_now
        if v_now > self.v_hi:
            self.v_hi = v_now

        eff_lux = illum + rx_lux
        self.illum_sum += illum * dt
        self.illum_eff_sum += eff_lux * dt

    def summary(self) -> NodeSummary:
        t_sum = self.t_sum
        v_mean = self.v_sum / t_sum if t_sum > 0.0 else 0.0
        v_var = max(0.0, self.v_sq_sum / t_sum - v_mean * v_mean) if t_sum > 0.0 else 0.0
        e_util = max(0.0, self.e_harvested - self.e_wasted)
        e_acc = e_util + self.e_etx_received
        avg_illum = self.illum_sum / t_sum if t_sum > 0.0 else 0.0
        avg_illum_eff = self.illum_eff_sum / t_sum if t_sum > 0.0 else 0.0
        illum_gain = (
            (self.illum_eff_sum - self.illum_sum) / self.illum_sum
            if self.illum_sum > 0.0
            else 0.0
        )
        return NodeSummary(
            duration=t_sum,
            e_harvested=self.e_harvested,
            e_local=self.e_local,
            e_etx_sent=self.e_etx_sent,
            e_etx_received=self.e_etx_received,
            e_wasted=self.e_wasted,
            e_utilized=e_util,
            e_accumulated=e_acc,
            outage_count=self.outage_count,
            outage_time=self.outage_time,
            outage_pct=self.outage_time / t_sum if t_sum > 0.0 else 0.0,
            first_outage_t=self.first_outage_t,
            data_slots=self.data_slots,
            data_missed=self.data_missed,
            etx_bursts=self.etx_bursts,
            v_mean=v_mean,
            v_std=math.sqrt(v_var),
            v_lo=self.v_lo,
            v_hi=self.v_hi,
            avg_illum=avg_illum,
            avg_illum_eff=avg_illum_eff,
            illum_gain_pct=illum_gain,
        )


def _run_scalar_two_hop(spec: ScalarLaneSpec) -> ScalarRunResult:
    """Line-faithful pure-Python port of etxPolicySim.js:runPolicyStudy for topology='twoHop'."""
    model = spec.node_model
    profile = spec.profile
    quirks = spec.quirks

    standby_w = profile.standby_mw / 1000.0
    uplink_w = profile.data_uplink_mw / 1000.0
    sleep_w = profile.deep_sleep_mw / 1000.0
    p_etx_w = spec.p_etx_w

    v_max = model.v_cap_max
    v_min = model.v_cap_min
    c_f = model.capacitance_f
    v_restart_delta = model.v_restart_delta_v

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
    n_rep = clamp_n(spec.n_etx) if spec.etx_enabled else 0
    rep_dur = dur_c + dur_d
    cycle_len = max(T_INT_S, dur_a + dur_b + n_rep * rep_dur)
    bursts_start = dur_a + dur_b
    hop1_dur = dur_c / 2.0
    hop2_dur = dur_c / 2.0

    psn_lux = float(spec.donor_lux[0])
    psn_face = float(spec.donor_face[0])
    hop1_etx_lux = float(spec.etx_lux_per_donor[0])
    ern_lux = float(spec.ern_lux)
    ern_face = float(spec.ern_face)
    hop2_etx_lux = float(spec.hop2_etx_lux)
    ssn_lux = float(spec.ssn_lux)
    ssn_face = float(spec.ssn_face)

    psn_p_in = float(harvest_power(psn_lux, psn_face, model))
    ern_p_in = float(harvest_power(ern_lux, ern_face, model))
    ssn_p_in = float(harvest_power(ssn_lux, ssn_face, model))
    ern_p_rx_on = (
        float(harvest_power(ern_lux + hop1_etx_lux, ern_face, model)) - ern_p_in
        if hop1_etx_lux > 0.0
        else 0.0
    )
    ssn_p_rx_on = (
        float(harvest_power(ssn_lux + hop2_etx_lux, ssn_face, model)) - ssn_p_in
        if hop2_etx_lux > 0.0
        else 0.0
    )
    half_c = 0.5 * c_f
    two_over_c = 2.0 / c_f
    e_max = half_c * v_max * v_max
    v_restart = min(v_max, v_min + v_restart_delta)
    strict_hyst = v_restart > v_min
    quad_leak = model.cap_leak_exp == 2.0
    c_ref = model.cap_leak_iref_a / (model.cap_leak_vref * model.cap_leak_vref)
    c_ex_base = model.cap_excess_leak_a / (v_max * v_max)
    i_q = model.ic_quiescent_a
    hold_h = model.cap_excess_hold_h
    tau_h = model.cap_excess_tau_h
    phase_a_w = standby_w + uplink_w

    def allowance_for(p_in_val: float, rx_in_w: float, age_h: float | None) -> float:
        if not spec.etx_enabled:
            return 0.0
        if not derived:
            return float(n_rep)
        s_loss = float(leakage_power(v_max, age_h, model))
        drain = net_burst_drain_w(p_in_val, standby_w, s_loss, p_etx_w)
        sur = idle_surplus_w(p_in_val, sleep_w, s_loss, rx_in_w)
        rb = retry_burst_s(
            drain,
            v_max=v_max,
            v_min=v_min,
            c_f=c_f,
            t_max=spec.t_burst_max_s,
            t_int=T_INT_S,
            t_burst_min=T_BURST_MIN_S,
        )
        return funded_burst_allowance(drain, rb, sur, t_int=T_INT_S)

    psn_v = v_max
    psn_locked = False
    ern_v = v_max
    ern_locked = False
    ssn_v = v_max
    ssn_locked = False

    ern_rx_in_w = 0.0
    ern_rx_j = 0.0

    hop1_next_ready = bursts_start
    hop1_end_t = -1.0
    hop1_budget = allowance_for(psn_p_in, 0.0, None)
    hop1_open = False
    hop1_admitted = False

    hop2_next_ready = bursts_start
    hop2_end_t = -1.0
    hop2_budget = allowance_for(ern_p_in, 0.0, None)
    hop2_open = False
    hop2_admitted = False

    psn_rec = _NodeAccumulator()
    ern_rec = _NodeAccumulator()
    ssn_rec = _NodeAccumulator()

    series_t_list: list[float] = []
    series_v_ssn_list: list[float] = []
    series_v_psn_list: list[float] = []
    series_v_ern_list: list[float] = []
    last_series_t = -1e12

    cycle_t = 0.0
    t = 0.0
    steps = math.ceil(total_s / spec.step_s)

    for _ in range(steps):
        step_dt = min(spec.step_s, total_s - t)
        if step_dt <= 0.0:
            break
        age_h = t / 3600.0
        if quad_leak:
            if age_h <= hold_h:
                ex_mult = 1.0
            elif tau_h > 0.0:
                ex_mult = math.exp(-(age_h - hold_h) / tau_h)
            else:
                ex_mult = 1.0
            c_tot = c_ref + c_ex_base * ex_mult
            s_loss = v_max * (v_max * v_max * c_tot + i_q)
        else:
            s_loss = float(leakage_power(v_max, age_h, model))
            c_tot = 0.0
        cycle_wrapped = (cycle_t + step_dt) >= cycle_len

        phase = "IDLE"
        if cycle_t < dur_a:
            phase = "A"
        elif cycle_t < bursts_start:
            phase = "B"
        elif not derived:
            since_bursts = cycle_t - bursts_start
            k_rep = math.floor(since_bursts / rep_dur)
            if k_rep < n_rep:
                offset = since_bursts - k_rep * rep_dur
                if offset < hop1_dur:
                    phase = "C1"
                elif offset < hop1_dur + hop2_dur:
                    phase = "C2"
                else:
                    phase = "D"

        if derived and spec.etx_enabled:
            if cycle_t >= bursts_start:
                # Try hop 1 (PSN -> ERN)
                if not (t < hop1_end_t) and t >= hop1_next_ready and hop1_budget > 0.0 and not (t < hop2_end_t):
                    ref_v = ern_v if spec.criticality_reference == "immediate_receiver" else ssn_v
                    rec_en = float(energy_soc(ref_v, v_min=v_min, v_max=v_max))
                    decision = admission_decision(
                        psn_v,
                        psn_locked,
                        psn_p_in,
                        standby_w,
                        s_loss,
                        p_etx_w,
                        rec_en,
                        spec.policy,
                        spec.theta_res,
                        spec.theta_crit,
                        T_BURST_MIN_S,
                        c_f=c_f,
                        v_min=v_min,
                        v_max=v_max,
                    )
                    drain1 = net_burst_drain_w(psn_p_in, standby_w, s_loss, p_etx_w)
                    sur1 = idle_surplus_w(psn_p_in, sleep_w, s_loss, 0.0)
                    if not decision.admit:
                        rb1 = retry_burst_s(
                            drain1,
                            v_max=v_max,
                            v_min=v_min,
                            c_f=c_f,
                            t_max=spec.t_burst_max_s,
                            t_int=T_INT_S,
                            t_burst_min=T_BURST_MIN_S,
                        )
                        hop1_next_ready = t + derived_recovery_s(drain1, rb1, sur1)
                    else:
                        v_res1 = reserve_voltage(
                            spec.policy, spec.theta_res, spec.theta_crit, rec_en, v_min=v_min, v_max=v_max
                        )
                        b1 = derived_burst_s(
                            psn_v,
                            v_res1,
                            drain1,
                            c_f=c_f,
                            t_max=spec.t_burst_max_s,
                            t_int=T_INT_S,
                            t_burst_min=T_BURST_MIN_S,
                        )
                        if b1 <= 0.0:
                            rb1 = retry_burst_s(
                                drain1,
                                v_max=v_max,
                                v_min=v_min,
                                c_f=c_f,
                                t_max=spec.t_burst_max_s,
                                t_int=T_INT_S,
                                t_burst_min=T_BURST_MIN_S,
                            )
                            hop1_next_ready = t + derived_recovery_s(drain1, rb1, sur1)
                        else:
                            hop1_end_t = t + b1
                            hop1_budget -= 1.0
                            hop1_next_ready = hop1_end_t + derived_recovery_s(drain1, b1, sur1)
                            hop1_admitted = True

                # Try hop 2 (ERN -> SSN)
                if not (t < hop2_end_t) and t >= hop2_next_ready and hop2_budget > 0.0 and not (t < hop1_end_t):
                    rec_en2 = float(energy_soc(ssn_v, v_min=v_min, v_max=v_max))
                    decision2 = admission_decision(
                        ern_v,
                        ern_locked,
                        ern_p_in,
                        standby_w,
                        s_loss,
                        p_etx_w,
                        rec_en2,
                        spec.policy,
                        spec.theta_res,
                        spec.theta_crit,
                        T_BURST_MIN_S,
                        c_f=c_f,
                        v_min=v_min,
                        v_max=v_max,
                    )
                    drain2 = net_burst_drain_w(ern_p_in, standby_w, s_loss, p_etx_w)
                    sur2 = idle_surplus_w(ern_p_in, sleep_w, s_loss, ern_rx_in_w)
                    if not decision2.admit:
                        rb2 = retry_burst_s(
                            drain2,
                            v_max=v_max,
                            v_min=v_min,
                            c_f=c_f,
                            t_max=spec.t_burst_max_s,
                            t_int=T_INT_S,
                            t_burst_min=T_BURST_MIN_S,
                        )
                        hop2_next_ready = t + derived_recovery_s(drain2, rb2, sur2)
                    else:
                        v_res2 = reserve_voltage(
                            spec.policy, spec.theta_res, spec.theta_crit, rec_en2, v_min=v_min, v_max=v_max
                        )
                        b2 = derived_burst_s(
                            ern_v,
                            v_res2,
                            drain2,
                            c_f=c_f,
                            t_max=spec.t_burst_max_s,
                            t_int=T_INT_S,
                            t_burst_min=T_BURST_MIN_S,
                        )
                        if b2 <= 0.0:
                            rb2 = retry_burst_s(
                                drain2,
                                v_max=v_max,
                                v_min=v_min,
                                c_f=c_f,
                                t_max=spec.t_burst_max_s,
                                t_int=T_INT_S,
                                t_burst_min=T_BURST_MIN_S,
                            )
                            hop2_next_ready = t + derived_recovery_s(drain2, rb2, sur2)
                        else:
                            hop2_end_t = t + b2
                            hop2_budget -= 1.0
                            hop2_next_ready = hop2_end_t + derived_recovery_s(drain2, b2, sur2)
                            hop2_admitted = True

                if t < hop1_end_t:
                    phase = "C1"
                elif t < hop2_end_t:
                    phase = "C2"
                elif t < min(hop1_next_ready, hop2_next_ready):
                    phase = "D"
                hop1_open = phase == "C1"
                hop2_open = phase == "C2"
            elif not quirks.burst_carryover:
                hop1_open = False
                hop2_open = False
        elif not derived:
            if spec.etx_enabled and phase == "C1" and not hop1_open:
                hop1_open = True
                ref_v = ern_v if spec.criticality_reference == "immediate_receiver" else ssn_v
                rec_en = float(energy_soc(ref_v, v_min=v_min, v_max=v_max))
                decision = admission_decision(
                    psn_v,
                    psn_locked,
                    psn_p_in,
                    standby_w,
                    s_loss,
                    p_etx_w,
                    rec_en,
                    spec.policy,
                    spec.theta_res,
                    spec.theta_crit,
                    hop1_dur,
                    c_f=c_f,
                    v_min=v_min,
                    v_max=v_max,
                )
                hop1_admitted = decision.admit
            if phase != "C1":
                hop1_open = False

            if spec.etx_enabled and phase == "C2" and not hop2_open:
                hop2_open = True
                rec_en2 = float(energy_soc(ssn_v, v_min=v_min, v_max=v_max))
                decision2 = admission_decision(
                    ern_v,
                    ern_locked,
                    ern_p_in,
                    standby_w,
                    s_loss,
                    p_etx_w,
                    rec_en2,
                    spec.policy,
                    spec.theta_res,
                    spec.theta_crit,
                    hop2_dur,
                    c_f=c_f,
                    v_min=v_min,
                    v_max=v_max,
                )
                hop2_admitted = decision2.admit
            if phase != "C2":
                hop2_open = False

        # Lockout and ETX TX/RX powers
        if quirks.bill_locked_donor:
            hop1_active = hop1_open and hop1_admitted
            hop2_active = hop2_open and hop2_admitted
            if psn_v <= v_min:
                psn_locked = True
            elif psn_locked and ((psn_v >= v_restart) if strict_hyst else (psn_v > v_min)):
                psn_locked = False
            if ern_v <= v_min:
                ern_locked = True
            elif ern_locked and ((ern_v >= v_restart) if strict_hyst else (ern_v > v_min)):
                ern_locked = False
        else:
            if psn_v <= v_min:
                psn_locked = True
            elif psn_locked and ((psn_v >= v_restart) if strict_hyst else (psn_v > v_min)):
                psn_locked = False
            if ern_v <= v_min:
                ern_locked = True
            elif ern_locked and ((ern_v >= v_restart) if strict_hyst else (ern_v > v_min)):
                ern_locked = False
            hop1_active = hop1_open and hop1_admitted and not psn_locked
            hop2_active = hop2_open and hop2_admitted and not ern_locked

        hop1_tx_w = p_etx_w if hop1_active else 0.0
        hop1_lux_step = hop1_etx_lux if hop1_active else 0.0
        hop2_tx_w = p_etx_w if hop2_active else 0.0
        hop2_lux_step = hop2_etx_lux if hop2_active else 0.0

        # Integrate PSN
        if psn_locked:
            psn_p_local = 0.0
        elif phase == "A":
            psn_p_local = phase_a_w
        elif hop1_active:
            psn_p_local = standby_w
        else:
            psn_p_local = sleep_w
        psn_leak = (
            (psn_v * (psn_v * psn_v * c_tot + i_q) if psn_v > 0.0 else 0.0)
            if quad_leak
            else float(leakage_power(psn_v, age_h, model))
        )
        psn_e = half_c * psn_v * psn_v + (psn_p_in - psn_p_local - hop1_tx_w - psn_leak) * step_dt
        if psn_e > e_max:
            psn_wasted = psn_e - e_max
            psn_e = e_max
        else:
            psn_wasted = 0.0
            if psn_e < 0.0:
                psn_e = 0.0
        psn_v = math.sqrt(two_over_c * psn_e)
        psn_rec.record(
            t=t, dt=step_dt, v_now=psn_v, v_min=v_min, p_harvest=psn_p_in, p_local=psn_p_local,
            p_etx_tx=hop1_tx_w, p_etx_rx=0.0, rx_lux=0.0, e_wasted=psn_wasted,
            outage=psn_locked, phase=phase, data_on=spec.data_enabled, illum=psn_lux,
        )

        # Integrate ERN
        ern_p_rx = ern_p_rx_on if hop1_active else 0.0
        if ern_locked:
            ern_p_local = 0.0
        elif phase == "A":
            ern_p_local = phase_a_w
        elif hop2_active:
            ern_p_local = standby_w
        else:
            ern_p_local = sleep_w
        ern_leak = (
            (ern_v * (ern_v * ern_v * c_tot + i_q) if ern_v > 0.0 else 0.0)
            if quad_leak
            else float(leakage_power(ern_v, age_h, model))
        )
        ern_e = half_c * ern_v * ern_v + (ern_p_in + ern_p_rx - ern_p_local - hop2_tx_w - ern_leak) * step_dt
        if ern_e > e_max:
            ern_wasted = ern_e - e_max
            ern_e = e_max
        else:
            ern_wasted = 0.0
            if ern_e < 0.0:
                ern_e = 0.0
        ern_v = math.sqrt(two_over_c * ern_e)
        ern_rec.record(
            t=t, dt=step_dt, v_now=ern_v, v_min=v_min, p_harvest=ern_p_in, p_local=ern_p_local,
            p_etx_tx=hop2_tx_w, p_etx_rx=ern_p_rx, rx_lux=hop1_lux_step, e_wasted=ern_wasted,
            outage=ern_locked, phase=phase, data_on=spec.data_enabled, illum=ern_lux,
        )

        # Integrate SSN
        if ssn_v <= v_min:
            ssn_locked = True
        elif ssn_locked and ((ssn_v >= v_restart) if strict_hyst else (ssn_v > v_min)):
            ssn_locked = False
        ssn_p_rx = ssn_p_rx_on if hop2_active else 0.0
        if ssn_locked:
            ssn_p_local = 0.0
        elif phase == "A":
            ssn_p_local = phase_a_w
        else:
            ssn_p_local = sleep_w
        ssn_leak = (
            (ssn_v * (ssn_v * ssn_v * c_tot + i_q) if ssn_v > 0.0 else 0.0)
            if quad_leak
            else float(leakage_power(ssn_v, age_h, model))
        )
        ssn_e = half_c * ssn_v * ssn_v + (ssn_p_in + ssn_p_rx - ssn_p_local - ssn_leak) * step_dt
        if ssn_e > e_max:
            ssn_wasted = ssn_e - e_max
            ssn_e = e_max
        else:
            ssn_wasted = 0.0
            if ssn_e < 0.0:
                ssn_e = 0.0
        ssn_v = math.sqrt(two_over_c * ssn_e)
        ssn_rec.record(
            t=t, dt=step_dt, v_now=ssn_v, v_min=v_min, p_harvest=ssn_p_in, p_local=ssn_p_local,
            p_etx_tx=0.0, p_etx_rx=ssn_p_rx, rx_lux=hop2_lux_step, e_wasted=ssn_wasted,
            outage=ssn_locked, phase=phase, data_on=spec.data_enabled, illum=ssn_lux,
        )

        if series_dt > 0.0 and (t - last_series_t >= series_dt):
            last_series_t = t
            series_t_list.append(t)
            series_v_ssn_list.append(ssn_v)
            series_v_psn_list.append(psn_v)
            series_v_ern_list.append(ern_v)

        ern_rx_j += ern_p_rx * step_dt
        if cycle_wrapped:
            ern_rx_in_w = ern_rx_j / cycle_len
            ern_rx_j = 0.0
            hop1_budget = allowance_for(psn_p_in, 0.0, age_h)
            hop2_budget = allowance_for(ern_p_in, ern_rx_in_w, age_h)

        t += step_dt
        cycle_t = (cycle_t + step_dt) % cycle_len

    return ScalarRunResult(
        ssn=ssn_rec.summary(),
        donors=(psn_rec.summary(),),
        series_t=np.asarray(series_t_list, dtype=np.float64),
        series_v_ssn=np.asarray(series_v_ssn_list, dtype=np.float64),
        series_v_donors=np.asarray([series_v_psn_list], dtype=np.float64),
        ern=ern_rec.summary(),
        series_v_ern=np.asarray(series_v_ern_list, dtype=np.float64),
    )


def run_scalar_lane(spec: ScalarLaneSpec) -> ScalarRunResult:
    """Run a single lux-driven lane in pure Python, matching etxPolicySim.js line-for-line."""
    if spec.topology == "two_hop":
        return _run_scalar_two_hop(spec)
    model = spec.node_model
    profile = spec.profile
    quirks = spec.quirks
    k_donors = len(spec.donor_lux)

    standby_w = profile.standby_mw / 1000.0
    uplink_w = profile.data_uplink_mw / 1000.0
    sleep_w = profile.deep_sleep_mw / 1000.0
    p_etx_w = spec.p_etx_w

    v_max = model.v_cap_max
    v_min = model.v_cap_min
    c_f = model.capacitance_f
    v_restart_delta = model.v_restart_delta_v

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
    n_rep = clamp_n(spec.n_etx) if spec.etx_enabled else 0
    rep_dur = dur_c + dur_d
    cycle_len = max(T_INT_S, dur_a + dur_b + n_rep * rep_dur)
    bursts_start = dur_a + dur_b
    hop1_dur = dur_c

    # Precompute constant ambient harvest per node
    donor_p_in = [
        float(harvest_power(spec.donor_lux[k], spec.donor_face[k], model))
        for k in range(k_donors)
    ]
    ssn_p_in = float(harvest_power(spec.ssn_lux, spec.ssn_face, model))

    def allowance_for(k: int, age_h: float | None) -> float:
        if not spec.etx_enabled:
            return 0.0
        if not derived:
            return float(n_rep)
        s_loss = float(leakage_power(v_max, age_h, model))
        drain = net_burst_drain_w(donor_p_in[k], standby_w, s_loss, p_etx_w)
        sur = idle_surplus_w(donor_p_in[k], sleep_w, s_loss, 0.0)
        rb = retry_burst_s(
            drain,
            v_max=v_max,
            v_min=v_min,
            c_f=c_f,
            t_max=spec.t_burst_max_s,
            t_int=T_INT_S,
            t_burst_min=T_BURST_MIN_S,
        )
        return funded_burst_allowance(drain, rb, sur, t_int=T_INT_S)

    # Mutable state per donor and SSN
    donor_v = [v_max] * k_donors
    donor_locked = [False] * k_donors
    donor_next_ready = [bursts_start] * k_donors
    donor_end_t = [-1.0] * k_donors
    donor_budget = [allowance_for(k, None) for k in range(k_donors)]
    donor_open = [False] * k_donors
    donor_admitted = [False] * k_donors

    ssn_v = v_max
    ssn_locked = False

    donor_recs = [_NodeAccumulator() for _ in range(k_donors)]
    ssn_rec = _NodeAccumulator()

    series_t_list: list[float] = []
    series_v_ssn_list: list[float] = []
    series_v_donors_list: list[list[float]] = [[] for _ in range(k_donors)]
    last_series_t = -1e12

    cycle_t = 0.0
    t = 0.0
    steps = math.ceil(total_s / spec.step_s)

    for _ in range(steps):
        step_dt = min(spec.step_s, total_s - t)
        if step_dt <= 0.0:
            break
        age_h = t / 3600.0
        s_loss = float(leakage_power(v_max, age_h, model))
        cycle_wrapped = (cycle_t + step_dt) >= cycle_len

        phase = "IDLE"
        if cycle_t < dur_a:
            phase = "A"
        elif cycle_t < bursts_start:
            phase = "B"
        elif not derived:
            since_bursts = cycle_t - bursts_start
            k_rep = math.floor(since_bursts / rep_dur)
            if k_rep < n_rep:
                offset = since_bursts - k_rep * rep_dur
                phase = "C1" if offset < hop1_dur else "D"

        if derived and spec.etx_enabled:
            if cycle_t >= bursts_start:
                for k in range(k_donors):
                    in_flight = t < donor_end_t[k]
                    if in_flight or t < donor_next_ready[k] or donor_budget[k] <= 0.0:
                        continue
                    if not spec.donors_concurrent:
                        if any(j != k and t < donor_end_t[j] for j in range(k_donors)):
                            continue
                    receiver_en = float(energy_soc(ssn_v, v_min=v_min, v_max=v_max))
                    decision = admission_decision(
                        donor_v[k],
                        donor_locked[k],
                        donor_p_in[k],
                        standby_w,
                        s_loss,
                        p_etx_w,
                        receiver_en,
                        spec.policy,
                        spec.theta_res,
                        spec.theta_crit,
                        T_BURST_MIN_S,
                        c_f=c_f,
                        v_min=v_min,
                        v_max=v_max,
                    )
                    drain = net_burst_drain_w(donor_p_in[k], standby_w, s_loss, p_etx_w)
                    sur = idle_surplus_w(donor_p_in[k], sleep_w, s_loss, 0.0)
                    if not decision.admit:
                        rb = retry_burst_s(
                            drain,
                            v_max=v_max,
                            v_min=v_min,
                            c_f=c_f,
                            t_max=spec.t_burst_max_s,
                            t_int=T_INT_S,
                            t_burst_min=T_BURST_MIN_S,
                        )
                        donor_next_ready[k] = t + derived_recovery_s(drain, rb, sur)
                        continue
                    v_res = reserve_voltage(
                        spec.policy,
                        spec.theta_res,
                        spec.theta_crit,
                        receiver_en,
                        v_min=v_min,
                        v_max=v_max,
                    )
                    b_s = derived_burst_s(
                        donor_v[k],
                        v_res,
                        drain,
                        c_f=c_f,
                        t_max=spec.t_burst_max_s,
                        t_int=T_INT_S,
                        t_burst_min=T_BURST_MIN_S,
                    )
                    if b_s <= 0.0:
                        rb = retry_burst_s(
                            drain,
                            v_max=v_max,
                            v_min=v_min,
                            c_f=c_f,
                            t_max=spec.t_burst_max_s,
                            t_int=T_INT_S,
                            t_burst_min=T_BURST_MIN_S,
                        )
                        donor_next_ready[k] = t + derived_recovery_s(drain, rb, sur)
                        continue
                    donor_end_t[k] = t + b_s
                    donor_budget[k] -= 1.0
                    rec_s = derived_recovery_s(drain, b_s, sur)
                    donor_next_ready[k] = donor_end_t[k] + rec_s
                    donor_admitted[k] = True

                any_open = False
                for k in range(k_donors):
                    donor_open[k] = t < donor_end_t[k]
                    if donor_open[k]:
                        any_open = True
                if any_open:
                    phase = "C1"
            elif not quirks.burst_carryover:
                for k in range(k_donors):
                    donor_open[k] = False
        elif not derived:
            for k in range(k_donors):
                if spec.etx_enabled and phase == "C1" and not donor_open[k]:
                    donor_open[k] = True
                    receiver_en = float(energy_soc(ssn_v, v_min=v_min, v_max=v_max))
                    decision = admission_decision(
                        donor_v[k],
                        donor_locked[k],
                        donor_p_in[k],
                        standby_w,
                        s_loss,
                        p_etx_w,
                        receiver_en,
                        spec.policy,
                        spec.theta_res,
                        spec.theta_crit,
                        hop1_dur,
                        c_f=c_f,
                        v_min=v_min,
                        v_max=v_max,
                    )
                    donor_admitted[k] = decision.admit
                if phase != "C1":
                    donor_open[k] = False

        # Compute donor lockout and ETX transmission
        donor_tx_w = [0.0] * k_donors
        rx_lux_total = 0.0
        donor_outage = [False] * k_donors

        if quirks.bill_locked_donor:
            for k in range(k_donors):
                if donor_open[k] and donor_admitted[k]:
                    donor_tx_w[k] = p_etx_w
                    rx_lux_total += spec.etx_lux_per_donor[k]
            for k in range(k_donors):
                donor_locked[k] = bool(
                    update_lockout(
                        donor_v[k],
                        donor_locked[k],
                        v_min=v_min,
                        v_max=v_max,
                        v_restart_delta_v=v_restart_delta,
                    )
                )
                donor_outage[k] = donor_locked[k]
        else:
            for k in range(k_donors):
                donor_locked[k] = bool(
                    update_lockout(
                        donor_v[k],
                        donor_locked[k],
                        v_min=v_min,
                        v_max=v_max,
                        v_restart_delta_v=v_restart_delta,
                    )
                )
                donor_outage[k] = donor_locked[k]
                if donor_open[k] and donor_admitted[k] and not donor_outage[k]:
                    donor_tx_w[k] = p_etx_w
                    rx_lux_total += spec.etx_lux_per_donor[k]

        # Integrate donors
        for k in range(k_donors):
            outage = donor_outage[k]
            p_tx = donor_tx_w[k]
            if outage:
                p_local = 0.0
            elif phase == "A":
                p_local = standby_w + uplink_w
            elif p_tx > 0.0:
                p_local = standby_w
            else:
                p_local = sleep_w

            p_leak = float(leakage_power(donor_v[k], age_h, model))
            v_next, e_wasted = integrate_capacitor(
                donor_v[k],
                donor_p_in[k],
                p_local,
                p_tx,
                0.0,
                p_leak,
                step_dt,
                c_f=c_f,
                v_max=v_max,
            )
            donor_v[k] = float(v_next)
            donor_recs[k].record(
                t=t,
                dt=step_dt,
                v_now=donor_v[k],
                v_min=v_min,
                p_harvest=donor_p_in[k],
                p_local=p_local,
                p_etx_tx=p_tx,
                p_etx_rx=0.0,
                rx_lux=0.0,
                e_wasted=float(e_wasted),
                outage=outage,
                phase=phase,
                data_on=spec.data_enabled,
                illum=spec.donor_lux[k],
            )

        # Integrate SSN
        ssn_locked = bool(
            update_lockout(
                ssn_v,
                ssn_locked,
                v_min=v_min,
                v_max=v_max,
                v_restart_delta_v=v_restart_delta,
            )
        )
        ssn_outage = ssn_locked
        p_etx_rx = (
            float(harvest_power(spec.ssn_lux + rx_lux_total, spec.ssn_face, model)) - ssn_p_in
            if rx_lux_total > 0.0
            else 0.0
        )
        if ssn_outage:
            ssn_p_local = 0.0
        elif phase == "A":
            ssn_p_local = standby_w + uplink_w
        else:
            ssn_p_local = sleep_w

        ssn_p_leak = float(leakage_power(ssn_v, age_h, model))
        v_next_ssn, e_wasted_ssn = integrate_capacitor(
            ssn_v,
            ssn_p_in,
            ssn_p_local,
            0.0,
            p_etx_rx,
            ssn_p_leak,
            step_dt,
            c_f=c_f,
            v_max=v_max,
        )
        ssn_v = float(v_next_ssn)
        ssn_rec.record(
            t=t,
            dt=step_dt,
            v_now=ssn_v,
            v_min=v_min,
            p_harvest=ssn_p_in,
            p_local=ssn_p_local,
            p_etx_tx=0.0,
            p_etx_rx=p_etx_rx,
            rx_lux=rx_lux_total,
            e_wasted=float(e_wasted_ssn),
            outage=ssn_outage,
            phase=phase,
            data_on=spec.data_enabled,
            illum=spec.ssn_lux,
        )

        # Downsampled series (MetricsRecorder.sample)
        if series_dt > 0.0 and (t - last_series_t >= series_dt):
            last_series_t = t
            series_t_list.append(t)
            series_v_ssn_list.append(ssn_v)
            for k in range(k_donors):
                series_v_donors_list[k].append(donor_v[k])

        if cycle_wrapped:
            for k in range(k_donors):
                donor_budget[k] = allowance_for(k, age_h)

        t += step_dt
        cycle_t = (cycle_t + step_dt) % cycle_len

    return ScalarRunResult(
        ssn=ssn_rec.summary(),
        donors=tuple(rec.summary() for rec in donor_recs),
        series_t=np.asarray(series_t_list, dtype=np.float64),
        series_v_ssn=np.asarray(series_v_ssn_list, dtype=np.float64),
        series_v_donors=np.asarray(series_v_donors_list, dtype=np.float64),
    )


def run_single_hop_scalar(
    *,
    oap_half_angle_deg: float,
    beam_half_angle_deg: float,
    d_m: float,
    r_psn_m: float,
    oap_flux_lm: float = 10500.0,
    psn_face: float = 1.0,
    ssn_face: float = 1.0,
    etx_lumen: float = 2.39,
    p_etx_w: float = 17.48e-3,
    policy: str = "A",
    theta_res: float = 0.0,
    theta_crit: float = 0.2,
    hours: float = 48.0,
    etx_enabled: bool = True,
    timing_mode: str = "derived",
    n_etx: int = DEFAULT_N_ETX,
    t_burst_max_s: float = math.inf,
    step_s: float = STEP_S,
    series_dt_override: float | None = None,
    profile: PowerProfile = ATMEGA328P_PROFILE,
    node_model: NodeModel = DEFAULT_NODE_MODEL,
    quirks: TwinQuirks | None = None,
) -> ScalarRunResult:
    """Resolve canonical OAP geometry and run a single-hop lane with the scalar reference engine."""
    psn_lux = float(illuminance_at(r_psn_m, oap_half_angle_deg, oap_flux_lm=oap_flux_lm))
    ssn_lux = float(illuminance_at(r_psn_m + d_m, oap_half_angle_deg, oap_flux_lm=oap_flux_lm))
    rx_ap = receiver_aperture_m2(ssn_face, node_model.pv_area_cm2, node_model.pv_modules)
    etx_lx = float(etx_lux_at(d_m, beam_half_angle_deg, etx_lumen, rx_aperture_m2=rx_ap))

    spec = ScalarLaneSpec(
        donor_lux=(psn_lux,),
        donor_face=(psn_face,),
        etx_lux_per_donor=(etx_lx,),
        ssn_lux=ssn_lux,
        ssn_face=ssn_face,
        etx_enabled=etx_enabled,
        policy=policy,
        theta_res=theta_res,
        theta_crit=theta_crit,
        timing_mode=timing_mode,
        n_etx=n_etx,
        t_burst_max_s=t_burst_max_s,
        p_etx_w=p_etx_w,
        hours=hours,
        step_s=step_s,
        series_dt_override=series_dt_override,
        profile=profile,
        node_model=node_model,
        quirks=TwinQuirks() if quirks is None else quirks,
    )
    return run_scalar_lane(spec)


def run_two_hop_scalar(
    *,
    oap_half_angle_deg: float,
    beam_half_angle_deg: float,
    d_m: float,
    r_psn_m: float,
    relay_fraction: float = 0.5,
    obstacle_height_m: float | None = None,
    oap_flux_lm: float = 10500.0,
    psn_face: float = 1.0,
    ern_face: float = 1.0,
    ssn_face: float = 1.0,
    etx_lumen: float = 2.39,
    p_etx_w: float = 17.48e-3,
    policy: str = "A",
    theta_res: float = 0.0,
    theta_crit: float = 0.2,
    criticality_reference: str = "ssn",
    hours: float = 48.0,
    etx_enabled: bool = True,
    timing_mode: str = "derived",
    n_etx: int = DEFAULT_N_ETX,
    t_burst_max_s: float = math.inf,
    step_s: float = STEP_S,
    series_dt_override: float | None = None,
    profile: PowerProfile = ATMEGA328P_PROFILE,
    node_model: NodeModel = DEFAULT_NODE_MODEL,
    quirks: TwinQuirks | None = None,
) -> ScalarRunResult:
    """Resolve canonical two-hop (and optional obstacle) geometry and run with the scalar oracle."""
    psn_lux, ern_lux, ssn_lux, hop1_lx, hop2_lx = resolve_two_hop_lux(
        oap_half_angle_deg=oap_half_angle_deg,
        beam_half_angle_deg=beam_half_angle_deg,
        d_m=d_m,
        r_psn_m=r_psn_m,
        relay_fraction=relay_fraction,
        oap_flux_lm=oap_flux_lm,
        etx_lumen=etx_lumen,
        ern_face=ern_face,
        ssn_face=ssn_face,
        pv_area_cm2=node_model.pv_area_cm2,
        pv_modules=node_model.pv_modules,
        obstacle_height_m=obstacle_height_m,
    )
    spec = ScalarLaneSpec(
        donor_lux=(psn_lux,),
        donor_face=(psn_face,),
        etx_lux_per_donor=(hop1_lx,),
        ssn_lux=ssn_lux,
        ssn_face=ssn_face,
        topology="two_hop",
        ern_lux=ern_lux,
        ern_face=ern_face,
        hop2_etx_lux=hop2_lx,
        criticality_reference=criticality_reference,
        etx_enabled=etx_enabled,
        policy=policy,
        theta_res=theta_res,
        theta_crit=theta_crit,
        timing_mode=timing_mode,
        n_etx=n_etx,
        t_burst_max_s=t_burst_max_s,
        p_etx_w=p_etx_w,
        hours=hours,
        step_s=step_s,
        series_dt_override=series_dt_override,
        profile=profile,
        node_model=node_model,
        quirks=TwinQuirks() if quirks is None else quirks,
    )
    return run_scalar_lane(spec)
