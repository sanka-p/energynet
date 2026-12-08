"""Unit tests for digital-twin CSV I/O and round-tripping."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from energynet.io import read_twin_csv, write_twin_csv

REF_DIR = Path(__file__).resolve().parent / "data" / "reference" / "atmega328p"


def test_read_reference_gain_csv() -> None:
    csv_obj = read_twin_csv(REF_DIR / "gain-vs-d-5deg.csv")
    assert csv_obj.title is not None and "5°" in csv_obj.title
    assert csv_obj.n_rows == 200
    assert csv_obj.columns[0] == "D_m"
    assert len(csv_obj.columns) == 12
    assert csv_obj.top_meta["optimal_D_m_policyA_10deg"] == "0.274"
    assert csv_obj.top_meta["baseline_max_D_m_10deg"] == "0.241"
    assert csv_obj.bottom_meta["power_profile"] == "atmega328p"
    assert csv_obj.bottom_meta["psn_illuminance_lx"] == "800"
    assert csv_obj.meta["p_etx_mw"] == "17.48"
    # Far-field blanks are parsed as NaN, never 0
    assert np.isnan(csv_obj.data["energy_gain_10deg"][-1])
    assert csv_obj.data["energy_gain_10deg"][0] == 1.0


def test_round_trip_twin_csv(tmp_path: Path) -> None:
    orig = read_twin_csv(REF_DIR / "gain-vs-d-5deg.csv")
    dest = tmp_path / "roundtrip.csv"
    write_twin_csv(
        dest,
        columns=orig.columns,
        data=orig.data,
        title=orig.title,
        notes=orig.notes,
        top_meta=orig.top_meta,
        bottom_meta=orig.bottom_meta,
        decimals=4,
    )
    reloaded = read_twin_csv(dest)
    assert reloaded.title == orig.title
    assert reloaded.notes == orig.notes
    assert reloaded.top_meta == orig.top_meta
    assert reloaded.bottom_meta == orig.bottom_meta
    assert reloaded.columns == orig.columns
    for col in orig.columns:
        np.testing.assert_array_equal(np.isnan(reloaded.data[col]), np.isnan(orig.data[col]))
        valid = ~np.isnan(orig.data[col])
        np.testing.assert_allclose(reloaded.data[col][valid], orig.data[col][valid], atol=1e-12)
