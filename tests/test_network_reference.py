"""Reference parity tests for Phase 3 network-level routing vs report_paper CSVs."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from energynet.experiments.network import (
    ALL_36_CELLS,
    NetworkCellResult,
    format_pooled_bins_csv,
    format_seed1_per_node_csv,
    format_wide_csv,
    run_all_network_cells,
    run_cell,
)
from energynet.network.metrics import ENERGY_BINS, js_fixed

REF_NET_DIR = Path(__file__).resolve().parent / "data" / "reference" / "network"


def _load_seed1_rows(csv_path: Path) -> dict[int, list[dict[str, str]]]:
    by_n: dict[int, list[dict[str, str]]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            by_n.setdefault(int(r["scenario_nodes"]), []).append(r)
    return by_n


def _load_pooled_counts(csv_path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    by_n: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            n = int(r["scenario_nodes"])
            if n not in by_n:
                by_n[n] = (np.zeros(5, dtype=np.int64), np.zeros(5, dtype=np.int64))
            bi = ENERGY_BINS.index(r["bin"])
            by_n[n][0][bi] = int(r["without_etx_count"])
            by_n[n][1][bi] = int(r["with_etx_count"])
    return by_n


def _assert_seed1_matches(cell: NetworkCellResult, seed1_csv: Path, sizes: tuple[int, ...]) -> None:
    ref_by_n = _load_seed1_rows(seed1_csv)
    for n in sizes:
        sz = cell.size(n)
        ref_rows = ref_by_n[n]
        assert len(ref_rows) == n
        etx_map = {nd.name: nd for nd in sz.seed1_etx_nodes}
        for row, b in zip(ref_rows, sz.seed1_base_nodes):
            x = etx_map[b.name]
            assert b.name == row["node"]
            assert b.role.upper() == row["role"]
            assert str(b.illum) == row["illuminance_lx"]
            assert js_fixed(b.en, 4) == row["e_n_noetx"], f"{cell.spec.folder_name} N={n} {b.name} e_n_noetx"
            assert js_fixed(x.en, 4) == row["e_n_etx"], f"{cell.spec.folder_name} N={n} {b.name} e_n_etx"
            assert js_fixed(b.final_v, 3) == row["final_v_noetx"], f"{cell.spec.folder_name} N={n} {b.name} final_v_noetx"
            assert js_fixed(x.final_v, 3) == row["final_v_etx"], f"{cell.spec.folder_name} N={n} {b.name} final_v_etx"
            assert js_fixed(b.outage_pct * 100.0, 1) == row["outage_noetx_pct"]
            assert js_fixed(x.outage_pct * 100.0, 1) == row["outage_etx_pct"]
            assert js_fixed(x.etx_tx_j, 1) == row["etx_sent_J"]
            assert js_fixed(x.etx_rx_j, 2) == row["etx_received_J"]
            if "aggressive_entries" in row:
                assert str(x.aggressive_entries) == row["aggressive_entries"]


def test_fast_office_n12_dg_a_seeds1_2_parity() -> None:
    """Fast subset: office N=12 DG-A seeds 1-2 vs report_paper seed1_per_node.csv (exact printed digits)."""
    cell = run_cell(
        "office",
        n_nodes=12,
        routing="distanceGreedy",
        alpha=0.5,
        policy="aggressive",
        beam="narrow",
        seeds=(1, 2),
        use_cache=False,
    )
    seed1_csv = (
        REF_NET_DIR
        / "office__narrow__distance_greedy__aggressive"
        / "Office_TaskLit_3D_seed1_per_node.csv"
    )
    _assert_seed1_matches(cell, seed1_csv, sizes=(12,))

    # Verify CSV formatters produce valid output with expected headers
    assert format_pooled_bins_csv(cell).startswith("scenario_nodes,scenario,bin,count,total_nodes,fraction_pct\n")
    assert format_seed1_per_node_csv(cell).startswith("scenario_nodes,seed,node,role,illuminance_lx,")
    assert format_wide_csv(cell).startswith("scenario_nodes,bin,without_etx_count,with_etx_count,")


@pytest.mark.slow
def test_all_36_cells_pooled_bins_and_seed1_parity() -> None:
    """Full Phase 3 parity across all 36 ATmega328P cells in report_paper."""
    results = run_all_network_cells(ALL_36_CELLS, use_cache=True)
    assert len(results) == 36

    ulp_flips: list[str] = []
    for spec in ALL_36_CELLS:
        cell = results[spec.folder_name]
        folder = REF_NET_DIR / spec.folder_name

        # 1. Seed-1 per-node exact printed digits
        seed1_csvs = sorted(folder.glob("*_seed1_per_node.csv"))
        assert len(seed1_csvs) == 1, f"Expected 1 seed1 CSV in {folder}, found {seed1_csvs}"
        _assert_seed1_matches(cell, seed1_csvs[0], sizes=(12, 24, 36))

        # 2. Pooled 20-seed bin counts (exact, or at most +-1 last-ulp boundary flip)
        wide_csv = folder / f"{spec.folder_name}.csv"
        ref_pooled = _load_pooled_counts(wide_csv)
        for n in (12, 24, 36):
            sz = cell.size(n)
            ref_b, ref_e = ref_pooled[n]
            diff_b = sz.base_counts - ref_b
            diff_e = sz.etx_counts - ref_e
            assert np.all(np.abs(diff_b) <= 1), f"{spec.folder_name} N={n} base diff {diff_b.tolist()}"
            assert np.all(np.abs(diff_e) <= 1), f"{spec.folder_name} N={n} etx diff {diff_e.tolist()}"
            if not np.array_equal(sz.base_counts, ref_b):
                ulp_flips.append(f"{spec.folder_name} N={n} base: {sz.base_counts.tolist()} vs {ref_b.tolist()}")
            if not np.array_equal(sz.etx_counts, ref_e):
                ulp_flips.append(f"{spec.folder_name} N={n} etx: {sz.etx_counts.tolist()} vs {ref_e.tolist()}")

    # Report any +-1 boundary flips for VALIDATION.md documentation (expect 0)
    assert len(ulp_flips) <= 5, f"Unexpectedly many bin flips ({len(ulp_flips)}): {ulp_flips[:10]}"
