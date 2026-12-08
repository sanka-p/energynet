"""Layout, role, and illuminance parity tests vs report_paper seed1_per_node.csv."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from energynet.network.deployments import build_deployment

REF_NET_DIR = Path(__file__).resolve().parent / "data" / "reference" / "network"

DEPLOYMENT_SAMPLE_CSV = {
    "office": "office__narrow__distance_greedy__aggressive/Office_TaskLit_3D_seed1_per_node.csv",
    "storage": "storage__narrow__distance_greedy__aggressive/Storage_Clustered_seed1_per_node.csv",
    "corridor": "corridor__narrow__distance_greedy__aggressive/Corridor_seed1_per_node.csv",
}


@pytest.mark.parametrize("deployment", ["office", "storage", "corridor"])
@pytest.mark.parametrize("n_nodes", [12, 24, 36])
def test_seed1_layout_roles_and_illuminance(deployment: str, n_nodes: int) -> None:
    """Seed-1 node names, roles, and integer illuminance match report_paper exactly."""
    csv_path = REF_NET_DIR / DEPLOYMENT_SAMPLE_CSV[deployment]
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["scenario_nodes"]) == n_nodes:
                rows.append(r)
    assert len(rows) == n_nodes

    scene = build_deployment(deployment, n_nodes, seed=1)
    # Sort generated nodes by illuminance ascending (matching JS runner output sort)
    gen_order = sorted(range(n_nodes), key=lambda i: int(scene.illum[i]))
    for row, idx in zip(rows, gen_order):
        assert scene.names[idx] == row["node"], f"{deployment} N={n_nodes} name mismatch"
        assert scene.roles[idx].upper() == row["role"], f"{deployment} N={n_nodes} role mismatch"
        assert int(scene.illum[idx]) == int(row["illuminance_lx"]), (
            f"{deployment} N={n_nodes} {scene.names[idx]} illum {int(scene.illum[idx])} != {row['illuminance_lx']}"
        )
