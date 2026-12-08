"""Unit tests for supercapacitor storage, leakage, Euler step, and UVLO."""

from __future__ import annotations

import numpy as np
import pytest

from energynet.storage import (
    energy_soc,
    integrate_capacitor,
    leakage_power,
    stored_energy,
    update_lockout,
    voltage_at_energy_state,
)


def test_storage_window_and_soc() -> None:
    assert stored_energy(4.5, c_f=0.4) == pytest.approx(4.050, abs=1e-6)
    assert stored_energy(3.2, c_f=0.4) == pytest.approx(2.048, abs=1e-6)
    assert abs(voltage_at_energy_state(0.5) - 3.904) < 0.001
    assert energy_soc(voltage_at_energy_state(0.5)) == pytest.approx(0.5, abs=1e-12)
    assert energy_soc(3.0) == 0.0
    assert energy_soc(4.8) == 1.0


def test_leakage_power_table() -> None:
    # Fresh (<= 60 h) and settled at 168 h
    assert abs(leakage_power(4.5, age_h=0.0) * 1e6 - 62.0) < 0.1
    assert abs(leakage_power(4.5, age_h=60.0) * 1e6 - 62.0) < 0.1
    assert abs(leakage_power(4.5, age_h=168.0) * 1e6 - 20.5) < 0.1
    assert abs(leakage_power(3.2, age_h=0.0) * 1e6 - 23.8) < 0.1
    assert leakage_power(0.0, age_h=0.0) == 0.0


def test_integrate_capacitor_clamp_and_wasted() -> None:
    # Starting at Vmax with positive net power clamps at Vmax and records exact e_wasted
    v_next, wasted = integrate_capacitor(
        4.5,
        p_in=2e-3,
        p_local=0.5e-3,
        p_etx_tx=0.0,
        p_etx_rx=0.0,
        p_leak=0.0,
        dt=2.0,
    )
    assert v_next == pytest.approx(4.5, abs=1e-12)
    assert wasted == pytest.approx(3e-3, abs=1e-12)

    # Discharging past 0 J floors at 0 V (not Vmin) with zero wasted energy
    v_low, wasted_low = integrate_capacitor(
        0.1,
        p_in=0.0,
        p_local=1.0,
        p_etx_tx=0.0,
        p_etx_rx=0.0,
        p_leak=0.0,
        dt=10.0,
    )
    assert v_low == 0.0
    assert wasted_low == 0.0


def test_uvlo_hysteresis() -> None:
    locked = False
    locked = update_lockout(3.21, locked)
    assert not locked
    locked = update_lockout(3.20, locked)
    assert locked
    # Remains locked between 3.2 and 3.4 V
    locked = update_lockout(3.39, locked)
    assert locked
    # Unlocks at >= Vmin + 0.2 (note IEEE 754: 3.2 + 0.2 = 3.4000000000000004)
    locked = update_lockout(3.2 + 0.2, locked)
    assert not locked

    # Vectorized check
    vs = np.array([3.19, 3.30, 3.2 + 0.2, 3.50])
    lks = np.array([False, True, True, False])
    out = update_lockout(vs, lks)
    np.testing.assert_array_equal(out, np.array([True, True, False, False]))
