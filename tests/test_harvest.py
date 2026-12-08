"""Unit tests for nonlinear Epishine LEH3 PV and AEM10941 PMIC harvest models."""

from __future__ import annotations

import numpy as np
import pytest

from energynet.harvest import (
    eh_efficiency,
    etx_harvest_increment,
    harvest_power,
    pv_module_w,
    pv_power_at_lux,
)


def test_pv_module_at_1000_lux() -> None:
    p_uw = pv_module_w(1000.0) * 1e6
    assert p_uw == pytest.approx(879.48, rel=5e-3)
    assert pv_module_w(0.0) == 0.0
    assert pv_module_w(-5.0) == 0.0


def test_readme_section3_harvest_table() -> None:
    # 800 lx, f=1 -> 1.595 mW
    assert harvest_power(800.0, face_factor=1.0) * 1e3 == pytest.approx(1.595, rel=5e-3)
    # 200 / 100 / 50 lx at f=0.394 -> 128 / 54.3 / 21.1 uW
    for lux, exp_uw in ((200.0, 128.0), (100.0, 54.3), (50.0, 21.1)):
        assert harvest_power(lux, face_factor=0.394) * 1e6 == pytest.approx(exp_uw, rel=5e-3)


def test_harvest_face1_table() -> None:
    # 50 / 100 / 200 / 500 / 800 lx at f=1 -> 67.7 / 157 / 347 / 956 / 1595 uW
    expected_uw = {
        50.0: 67.7,
        100.0: 157.0,
        200.0: 347.0,
        500.0: 956.0,
        800.0: 1595.0,
    }
    for lux, exp_uw in expected_uw.items():
        assert harvest_power(lux, face_factor=1.0) * 1e6 == pytest.approx(exp_uw, rel=5e-3)


def test_etx_increment_nonlinearity_and_vectorization() -> None:
    # Adding ETX onto existing ambient yields strictly more than harvesting ETX in isolation
    inc = etx_harvest_increment(150.0, 200.0, face_factor=1.0)
    solo = harvest_power(200.0, face_factor=1.0)
    assert inc > solo

    lux_arr = np.array([0.0, 50.0, 100.0, 200.0, 800.0])
    vec = harvest_power(lux_arr, face_factor=1.0)
    sca = np.array([harvest_power(float(x), face_factor=1.0) for x in lux_arr])
    np.testing.assert_allclose(vec, sca, rtol=1e-12, atol=1e-12)

    p_pv = pv_power_at_lux(lux_arr, face_factor=1.0)
    assert np.all((eh_efficiency(p_pv) >= 0.0) & (eh_efficiency(p_pv) < 0.863))
