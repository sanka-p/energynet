"""Unit tests for Lambertian OAP optics, PSN placement bisection, and ETX link."""

from __future__ import annotations

import numpy as np
import pytest

from energynet.optics import (
    CAL,
    etx_lux_at,
    illuminance_at,
    lambertian_order,
    oap_led_power_w,
    receiver_aperture_m2,
    solve_offset_for_illum,
)


def test_cal_and_lambertian_order_table() -> None:
    assert abs(CAL - 932.10) < 0.01
    assert abs(lambertian_order(5.0) - 181.81) < 0.01

    # README Section 2 table
    expected_m = {
        5: 181.81,
        10: 45.28,
        15: 19.99,
        20: 11.14,
        25: 7.05,
        30: 4.82,
        40: 2.60,
        45: 2.00,
        55: 1.247,
        60: 1.000,
    }
    for deg, expected in expected_m.items():
        assert abs(lambertian_order(deg) - expected) < 0.01, f"m({deg} deg)"


def test_receiver_aperture() -> None:
    assert abs(receiver_aperture_m2(0.394) * 1e4 - 29.944) < 0.001
    assert abs(receiver_aperture_m2(1.0) * 1e4 - 76.0) < 1e-6


def test_r_psn_12w_reference_table() -> None:
    # README Section 1 table: 11185 lm (12 W) at 800 lx
    expected = {
        10: 0.759,
        15: 0.977,
        20: 1.114,
        25: 1.179,
        30: 1.184,
        35: 1.140,
        40: 1.062,
        45: 0.955,
        50: 0.823,
        55: 0.664,
        60: 0.469,
    }
    for deg, r_exp in expected.items():
        res = solve_offset_for_illum(deg, 800.0, oap_flux_lm=11185.0)
        assert res.converged
        assert abs(res.r - r_exp) < 0.002, f"OAP {deg} deg: got {res.r:.4f}, expected {r_exp}"


def test_r_psn_atmega_10500lm() -> None:
    # ATmega328P run: 10500 lm at 800 lx
    assert abs(oap_led_power_w(10500.0) - 12.0 * 10500.0 / 11185.0) < 1e-12
    expected = {
        10: 0.751,
        15: 0.963,
        20: 1.093,
        30: 1.147,
        45: 0.886,
        60: 0.293,
    }
    for deg, r_exp in expected.items():
        res = solve_offset_for_illum(deg, 800.0, oap_flux_lm=10500.0)
        assert res.converged
        assert abs(res.r - r_exp) < 0.002, f"OAP {deg} deg: got {res.r:.4f}, expected {r_exp}"


def test_solve_offset_unreachable_target_returns_on_axis() -> None:
    # 60 deg at 8000 lm has ~637 lx on-axis, so 800 lx cannot be reached
    res = solve_offset_for_illum(60.0, 800.0, oap_flux_lm=8000.0)
    assert not res.converged
    assert res.r == 0.0
    assert res.illum < 800.0


def test_etx_lux_table() -> None:
    # README Section 6 table: 2.39 lm on 29.944 cm^2 aperture (face = 0.394)
    ap = receiver_aperture_m2(0.394)
    cases = [
        (0.1, 5.0, 6954.0, 798.0),
        (0.3, 5.0, 773.0, 493.0),
        (0.5, 5.0, 278.0, 235.0),
        (1.0, 5.0, 69.5, 66.6),
        (0.1, 30.0, 221.0, 186.0),
        (0.3, 30.0, 24.6, 24.1),
        (0.5, 30.0, 8.9, 8.8),
        (1.0, 30.0, 2.2, 2.2),
    ]
    for d, beam, exp_pt, exp_avg in cases:
        pt = etx_lux_at(d, beam, lumen=2.39, rx_aperture_m2=0.0)
        avg = etx_lux_at(d, beam, lumen=2.39, rx_aperture_m2=ap)
        assert abs(pt - exp_pt) < 1.0, f"point d={d} beam={beam}: {pt} vs {exp_pt}"
        assert abs(avg - exp_avg) < 1.0, f"avg d={d} beam={beam}: {avg} vs {exp_avg}"


def test_vectorized_optics_matches_scalar() -> None:
    rs = np.array([0.0, 0.25, 0.75, 1.5, 3.0])
    vec = illuminance_at(rs, 20.0, oap_flux_lm=10500.0)
    sca = np.array([illuminance_at(float(r), 20.0, oap_flux_lm=10500.0) for r in rs])
    np.testing.assert_allclose(vec, sca, rtol=1e-12, atol=1e-12)

    ds = np.array([0.05, 0.15, 0.5, 1.5])
    ap = receiver_aperture_m2(1.0)
    vec_e = etx_lux_at(ds, 5.0, 2.39, rx_aperture_m2=ap)
    sca_e = np.array([etx_lux_at(float(d), 5.0, 2.39, rx_aperture_m2=ap) for d in ds])
    np.testing.assert_allclose(vec_e, sca_e, rtol=1e-12, atol=1e-12)
