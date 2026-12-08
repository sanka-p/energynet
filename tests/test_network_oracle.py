"""Step-level oracle parity tests for Phase 3 network scalar and batch engines vs Node.js."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from energynet.network.deployments import build_deployment
from energynet.network.engine import run_network_batch, run_network_scalar

ORACLE_PATH = Path(__file__).resolve().parent / "data" / "oracle" / "network_traces.json"
ORACLE_CASES = json.loads(ORACLE_PATH.read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", ORACLE_CASES, ids=[c["id"] for c in ORACLE_CASES])
def test_network_scalar_matches_js_oracle(case: dict) -> None:
    """Scalar network engine matches JS step-by-step V_Cap (rel 1e-9) and routing decisions."""
    spec = case["spec"]
    scene = build_deployment(spec["deployment"], int(spec["n_nodes"]), int(spec["seed"]))
    beam_deg = 45.0 if spec["beam"] == "wide" else 5.0

    # 1. Verify layout & OAP calibration vs JS oracle
    for py_oap, js_oap in zip(scene.oaps, case["oaps"]):
        assert py_oap[0] == pytest.approx(js_oap["x"], rel=1e-12, abs=1e-12)
        assert py_oap[1] == pytest.approx(js_oap["y"], rel=1e-12, abs=1e-12)
        assert py_oap[2] == pytest.approx(js_oap["z"], rel=1e-12, abs=1e-12)
        assert py_oap[3] == pytest.approx(js_oap["ledPowerW"], rel=1e-12, abs=1e-12)

    for i, js_n in enumerate(case["nodes"]):
        assert scene.names[i] == js_n["name"]
        assert scene.roles[i] == js_n["role"]
        assert int(scene.illum[i]) == int(js_n["illum"])
        assert float(scene.pv_face_factor[i]) == pytest.approx(js_n["pvFaceFactor"], rel=1e-12)
        assert float(scene.coords[i, 0]) == pytest.approx(js_n["x"], abs=1e-12)
        assert float(scene.coords[i, 1]) == pytest.approx(js_n["y"], abs=1e-12)
        assert float(scene.coords[i, 2]) == pytest.approx(js_n["z"], abs=1e-12)

    # 2. Run traced scalar simulation
    res = run_network_scalar(
        scene,
        etx_enabled=bool(spec["etx_enabled"]),
        beam_deg=beam_deg,
        routing=spec["routing"],
        alpha=float(spec["alpha"]),
        policy=spec["policy"],
        hours=float(spec["hours"]),
        record_trace=True,
        sample_every_steps=int(spec.get("sample_every_steps", 300)),
    )

    # 3. Identical routing decisions
    assert res.routing_event_count == case["routing_event_count"]
    assert list(res.routing_events) == case["routing_events"]

    # 4. Step-level voltage & latch samples (rel 1e-9)
    assert len(res.samples) == len(case["samples"])
    for py_s, js_s in zip(res.samples, case["samples"]):
        assert py_s["step"] == js_s["step"]
        assert py_s["locked"] == js_s["locked"]
        assert py_s["armed"] == js_s["armed"]
        for v_py, v_js in zip(py_s["vcap"], js_s["vcap"]):
            assert v_py == pytest.approx(v_js, rel=1e-9, abs=1e-12)

    # 5. Per-node summary metrics
    for py_n, js_n in zip(res.nodes, case["nodes"]):
        assert py_n.final_v == pytest.approx(js_n["finalV"], rel=1e-9, abs=1e-12)
        assert py_n.v_mean == pytest.approx(js_n["vMean"], rel=1e-9, abs=1e-12)
        assert py_n.v_std == pytest.approx(js_n["vStd"], rel=1e-9, abs=1e-9)
        assert py_n.en == pytest.approx(js_n["en"], rel=1e-9, abs=1e-12)
        assert py_n.outage_pct == pytest.approx(js_n["outagePct"], abs=1e-12)
        assert py_n.etx_tx_j == pytest.approx(js_n["eEtxSent"], rel=1e-9, abs=1e-12)
        assert py_n.etx_rx_j == pytest.approx(js_n["eEtxReceived"], rel=1e-9, abs=1e-12)
        assert py_n.aggressive_entries == int(js_n["aggressiveEntries"])


def test_network_batch_matches_scalar_exact() -> None:
    """Vectorized batch engine matches scalar engine to machine precision across policies/routings."""
    sc_off = build_deployment("office", 12, seed=1)
    sc_st = build_deployment("storage", 12, seed=1)
    for routing, alpha, policy in (
        ("distanceGreedy", 0.5, "aggressive"),
        ("energyAware", 0.4, "criticality"),
    ):
        batch = run_network_batch(
            [sc_off, sc_off, sc_st, sc_st],
            etx_enabled=[False, True, False, True],
            beam_deg=5.0,
            routing=routing,
            alpha=alpha,
            policy=policy,
            hours=4.0,
        )
        for lane_res in batch:
            ref = run_network_scalar(
                lane_res.scene,
                etx_enabled=lane_res.etx_enabled,
                beam_deg=5.0,
                routing=routing,
                alpha=alpha,
                policy=policy,
                hours=4.0,
            )
            for bn, rn in zip(lane_res.nodes, ref.nodes):
                assert bn.final_v == pytest.approx(rn.final_v, rel=1e-12, abs=1e-12)
                assert bn.en == pytest.approx(rn.en, rel=1e-12, abs=1e-12)
                assert bn.outage_pct == pytest.approx(rn.outage_pct, abs=1e-12)
                assert bn.etx_tx_j == pytest.approx(rn.etx_tx_j, rel=1e-12, abs=1e-12)
                assert bn.etx_rx_j == pytest.approx(rn.etx_rx_j, rel=1e-12, abs=1e-12)
                assert bn.aggressive_entries == rn.aggressive_entries
