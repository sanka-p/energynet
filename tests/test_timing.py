"""Unit tests for derived burst timing, admission policies, and PoC closed forms."""

from __future__ import annotations

import pytest

from energynet.harvest import harvest_power
from energynet.params import ATMEGA328P_PROFILE, DEFAULT_NODE_MODEL
from energynet.storage import leakage_power, usable_energy_window, voltage_at_energy_state
from energynet.timing import (
    admission_decision,
    derived_burst_s,
    derived_recovery_s,
    duty_cycle,
    funded_burst_allowance,
    idle_surplus_w,
    net_burst_drain_w,
    reserve_voltage,
    retry_burst_s,
    t_energy_net,
    t_energy_net_rec,
)


def test_atmega328p_800lx_worked_example() -> None:
    # Re-derived by hand for ATmega328P at 800 lx, Policy A, starting at Vmax (fresh leakage).
    p_harv = harvest_power(800.0, face_factor=1.0)
    p_leak = leakage_power(4.5, age_h=0.0, model=DEFAULT_NODE_MODEL)
    standby_w = ATMEGA328P_PROFILE.standby_mw / 1000.0
    sleep_w = ATMEGA328P_PROFILE.deep_sleep_mw / 1000.0
    p_etx_w = 17.48e-3

    drain = net_burst_drain_w(p_harv, standby_w, p_leak, p_etx_w)
    surplus = idle_surplus_w(p_harv, sleep_w, p_leak)
    de = usable_energy_window(4.5, 3.2, c_f=0.4)

    burst = derived_burst_s(4.5, 3.2, drain)
    rec = derived_recovery_s(drain, burst, surplus)
    r_burst = retry_burst_s(drain)
    allowance = funded_burst_allowance(drain, r_burst, surplus)

    # Hand-derived expected values:
    # P_harv ~ 1.595 mW, P_leak ~ 0.0620 mW, P_drain ~ 16.727 mW, P_sur ~ 1.433 mW
    # t_burst = 2.002 / 0.016727 ~ 119.69 s
    # T_rec   = 2.002 / 0.001433 ~ 1397.1 s
    # N_fund  = 1.433 * 3600 / 2.002 ~ 2.577
    assert drain * 1e3 == pytest.approx(16.727, rel=0.01)
    assert surplus * 1e3 == pytest.approx(1.433, rel=0.01)
    assert burst == pytest.approx(de / drain, rel=1e-12)
    assert burst == pytest.approx(119.7, rel=0.01)
    assert rec == pytest.approx(1397.0, rel=0.01)
    assert allowance == pytest.approx(2.58, rel=0.01)


def test_policy_admission_truth_table() -> None:
    p_harv = harvest_power(800.0, face_factor=1.0)
    p_leak = leakage_power(4.5, age_h=0.0)
    standby_w = ATMEGA328P_PROFILE.standby_mw / 1000.0
    p_etx_w = 17.48e-3
    v_mid = voltage_at_energy_state(0.5)

    # 1. Locked or at Vmin -> starved for all policies
    for pol in ("A", "B", "C"):
        res = admission_decision(3.2, False, p_harv, standby_w, p_leak, p_etx_w, 0.0, pol, 0.5, 0.2, 5.0)
        assert not res.admit and res.starved
        res_lk = admission_decision(4.4, True, p_harv, standby_w, p_leak, p_etx_w, 0.0, pol, 0.5, 0.2, 5.0)
        assert not res_lk.admit and res_lk.starved

    # 2. High V (above theta_res after 5 s probe) -> all policies admit, non-aggressive
    for pol in ("A", "B", "C"):
        res = admission_decision(4.4, False, p_harv, standby_w, p_leak, p_etx_w, 0.8, pol, 0.5, 0.2, 5.0)
        assert res.admit and not res.aggressive and not res.starved

    # 3. Mid V (below theta_res=0.5 after 5 s probe, above Vmin):
    #    Policy A admits; Policy B rejects; Policy C rejects if receiver_en > 0.2, admits aggressively if <= 0.2
    res_a = admission_decision(3.7, False, p_harv, standby_w, p_leak, p_etx_w, 0.8, "A", 0.5, 0.2, 5.0)
    assert res_a.admit and not res_a.aggressive

    res_b = admission_decision(3.7, False, p_harv, standby_w, p_leak, p_etx_w, 0.1, "B", 0.5, 0.2, 5.0)
    assert not res_b.admit and not res_b.starved

    res_c_hi = admission_decision(3.7, False, p_harv, standby_w, p_leak, p_etx_w, 0.5, "C", 0.5, 0.2, 5.0)
    assert not res_c_hi.admit and not res_c_hi.aggressive

    res_c_lo = admission_decision(3.7, False, p_harv, standby_w, p_leak, p_etx_w, 0.2, "C", 0.5, 0.2, 5.0)
    assert res_c_lo.admit and res_c_lo.aggressive

    # Reserve voltage checks
    assert reserve_voltage("A", 0.5, 0.2, 0.8) == 3.2
    assert reserve_voltage("B", 0.5, 0.2, 0.1) == pytest.approx(v_mid, abs=1e-12)
    assert reserve_voltage("C", 0.5, 0.2, 0.5) == pytest.approx(v_mid, abs=1e-12)
    assert reserve_voltage("C", 0.5, 0.2, 0.2) == 3.2


def test_poc_closed_forms() -> None:
    assert duty_cycle(6, overhead="data_net_rec") == pytest.approx(0.1722222222, abs=1e-6)
    assert duty_cycle(6, overhead="sense") == pytest.approx(0.1806861111, abs=1e-6)
    assert duty_cycle(8, overhead="sense") == 0.0

    assert t_energy_net(17.48e-3, 0.78e-3, 1.595e-3) > 0.0
    assert t_energy_net_rec(1.595e-3, 0.10e-3) > 0.0
