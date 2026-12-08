"""NPJ paper Section 5.2 network-level number checks (Figs. 15-18, Table 5)."""

from __future__ import annotations

import numpy as np
import pytest

from energynet.experiments.network import ALL_36_CELLS, NetworkCellResult, run_all_network_cells


@pytest.fixture(scope="module")
def all_cells() -> dict[str, NetworkCellResult]:
    return run_all_network_cells(ALL_36_CELLS, use_cache=True)


@pytest.mark.slow
def test_npj_office_numbers(all_cells: dict[str, NetworkCellResult]) -> None:
    """Office: R_OR ~ 100% (DG-A N36 96.8%), W1% aggressive 36.2/36.8/45.6 (DG) and 35.6/36.8/45.2 (EA-0.4), fixed/crit 20-25%, C == B."""
    dg_a = all_cells["office__narrow__distance_greedy__aggressive"]
    dg_b = all_cells["office__narrow__distance_greedy__fixed_reserve"]
    dg_c = all_cells["office__narrow__distance_greedy__criticality_aware_reserve"]
    ea04_a = all_cells["office__narrow__energy_aware_greedy_alpha_0.4__aggressive"]
    ea04_b = all_cells["office__narrow__energy_aware_greedy_alpha_0.4__fixed_reserve"]
    ea04_c = all_cells["office__narrow__energy_aware_greedy_alpha_0.4__criticality_aware_reserve"]

    # R_OR ~ 100% (DG-A N36 = 96.8%)
    assert abs(dg_a.size(12).metrics.r_or_pct - 100.0) <= 0.5
    assert abs(dg_a.size(24).metrics.r_or_pct - 100.0) <= 0.5
    assert abs(dg_a.size(36).metrics.r_or_pct - 96.8) <= 0.5
    for cell in (dg_b, dg_c, ea04_a, ea04_b, ea04_c):
        for n in (12, 24, 36):
            assert abs(cell.size(n).metrics.r_or_pct - 100.0) <= 0.5

    # W1% aggressive
    for n, exp_dg, exp_ea in ((12, 36.2, 35.6), (24, 36.8, 36.8), (36, 45.6, 45.2)):
        assert abs(dg_a.size(n).metrics.w1_pct - exp_dg) <= 0.5
        assert abs(ea04_a.size(n).metrics.w1_pct - exp_ea) <= 0.5

    # W1% fixed / criticality ~ 20-25%
    for cell in (dg_b, dg_c, ea04_b, ea04_c):
        for n in (12, 24, 36):
            w = cell.size(n).metrics.w1_pct
            assert 19.5 <= w <= 25.5, f"{cell.spec.folder_name} N={n} W1%={w:.2f}"

    # Office C === B (criticality never triggers because no SSN reaches e_n <= 0.1)
    for n in (12, 24, 36):
        np.testing.assert_array_equal(dg_b.size(n).etx_counts, dg_c.size(n).etx_counts)
        np.testing.assert_array_equal(ea04_b.size(n).etx_counts, ea04_c.size(n).etx_counts)


@pytest.mark.slow
def test_npj_storage_numbers(all_cells: dict[str, NetworkCellResult]) -> None:
    """Storage: no-ETX critical 67-68%, N12 R_OR ~ 50.3%, I_NC ~ 102.5% (>100%), W1% 30-40%, N24 DG R_OR ~ 43.3%."""
    dg_a = all_cells["storage__narrow__distance_greedy__aggressive"]
    dg_b = all_cells["storage__narrow__distance_greedy__fixed_reserve"]
    dg_c = all_cells["storage__narrow__distance_greedy__criticality_aware_reserve"]

    for n in (12, 24, 36):
        p0 = dg_a.size(n).metrics.p_crit_noetx_pct
        assert 66.5 <= p0 <= 68.8, f"Storage N={n} no-ETX critical share={p0:.2f}%"

    m12 = dg_a.size(12).metrics
    assert abs(m12.r_or_pct - 50.3) <= 0.5
    assert abs(m12.i_nc_pct - 102.5) <= 0.5
    assert m12.i_nc_pct > 100.0
    for cell in (dg_a, dg_b, dg_c):
        w12 = cell.size(12).metrics.w1_pct
        assert 30.0 <= w12 <= 40.0, f"{cell.spec.folder_name} N=12 W1%={w12:.2f}"

    assert abs(dg_a.size(24).metrics.r_or_pct - 43.3) <= 0.5
    assert abs(dg_b.size(24).metrics.r_or_pct - 43.3) <= 0.5


@pytest.mark.slow
def test_npj_corridor_numbers(all_cells: dict[str, NetworkCellResult]) -> None:
    """Corridor: N12 R_OR 12-18%, N36 R_OR 6.6-8.2%, N24 R_OR 30.7/30.2%, I_NC 155.7 exact / 156.7 script, W1% <= 15.5%."""
    dg_a = all_cells["corridor__narrow__distance_greedy__aggressive"]
    dg_b = all_cells["corridor__narrow__distance_greedy__fixed_reserve"]
    dg_c = all_cells["corridor__narrow__distance_greedy__criticality_aware_reserve"]
    ea04_a = all_cells["corridor__narrow__energy_aware_greedy_alpha_0.4__aggressive"]
    ea08_a = all_cells["corridor__narrow__energy_aware_greedy_alpha_0.8__aggressive"]

    for cell in (dg_a, dg_b, dg_c):
        r12 = cell.size(12).metrics.r_or_pct
        r36 = cell.size(36).metrics.r_or_pct
        assert 11.5 <= r12 <= 18.5, f"{cell.spec.folder_name} N=12 R_OR={r12:.2f}"
        assert 6.1 <= r36 <= 8.7, f"{cell.spec.folder_name} N=36 R_OR={r36:.2f}"

    assert abs(dg_a.size(24).metrics.r_or_pct - 30.7) <= 0.5
    assert abs(dg_c.size(24).metrics.r_or_pct - 30.2) <= 0.5

    m24 = dg_a.size(24).metrics
    assert m24.i_nc_pct > 150.0
    assert abs(m24.i_nc_pct - 155.7) <= 0.5
    assert abs(m24.i_nc_script_pct - 156.7) <= 0.5

    # W1% <= 15.5% across all corridor narrow cells (A at N=24 is 15.3%)
    for key, cell in all_cells.items():
        if key.startswith("corridor__narrow__"):
            for n in (12, 24, 36):
                assert cell.size(n).metrics.w1_pct <= 15.5, f"{key} N={n} W1%={cell.size(n).metrics.w1_pct:.2f}"

    # Corridor EA-0.4 and EA-0.8 pooled bin counts equal DG
    for n in (12, 24, 36):
        np.testing.assert_array_equal(dg_a.size(n).etx_counts, ea04_a.size(n).etx_counts)
        np.testing.assert_array_equal(dg_a.size(n).etx_counts, ea08_a.size(n).etx_counts)
