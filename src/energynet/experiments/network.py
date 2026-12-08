"""Phase 3 network-level multi-hop ETX experiments (Sec. 5.2, Figs. 15-18, Table 5).

Provides `run_cell`, `run_all_network_cells` (with multiprocessing and `.cache/`
persistence), and CSV/JSON formatters matching `studies/hardware_matrix/csvgen.py`.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .. import __version__
from ..io import default_cache_dir
from ..network.deployments import build_deployment
from ..network.engine import NetworkNodeResult, NetworkRunResult, run_network_batch
from ..network.metrics import (
    ENERGY_BINS,
    DistributionMetrics,
    bin_counts,
    compute_distribution_metrics,
    js_fixed,
)

DEPLOYMENTS: tuple[str, ...] = ("office", "storage", "corridor")
DEFAULT_NODE_SIZES: tuple[int, ...] = (12, 24, 36)
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(1, 21))

FILE_PREFIX_BY_DEPLOYMENT: dict[str, str] = {
    "office": "Office_TaskLit_3D",
    "storage": "Storage_Clustered",
    "corridor": "Corridor",
}

POLICY_FOLDER_TOKEN: dict[str, str] = {
    "aggressive": "aggressive",
    "fixedReserve": "fixed_reserve",
    "criticality": "criticality_aware_reserve",
}

POLICY_FROM_TOKEN: dict[str, str] = {v: k for k, v in POLICY_FOLDER_TOKEN.items()}


@dataclass(frozen=True)
class NetworkCellSpec:
    """Specification of one cell in the 36-cell ATmega328P network study matrix."""

    deployment: str  # "office" | "storage" | "corridor"
    beam: str  # "narrow" | "wide"
    routing: str  # "distanceGreedy" | "energyAware"
    alpha: float  # 0.5 for DG, 0.4 or 0.8 for EA
    policy: str  # "aggressive" | "fixedReserve" | "criticality"

    @property
    def beam_deg(self) -> float:
        return 45.0 if self.beam == "wide" else 5.0

    @property
    def routing_token(self) -> str:
        if self.routing == "distanceGreedy":
            return "distance_greedy"
        return f"energy_aware_greedy_alpha_{self.alpha:g}"

    @property
    def policy_token(self) -> str:
        return POLICY_FOLDER_TOKEN[self.policy]

    @property
    def folder_name(self) -> str:
        return f"{self.deployment}__{self.beam}__{self.routing_token}__{self.policy_token}"

    @property
    def file_prefix(self) -> str:
        return FILE_PREFIX_BY_DEPLOYMENT[self.deployment]


def _build_all_36_cells() -> tuple[NetworkCellSpec, ...]:
    cells: list[NetworkCellSpec] = []
    configs = (
        ("narrow", "distanceGreedy", 0.5),
        ("narrow", "energyAware", 0.4),
        ("narrow", "energyAware", 0.8),
        ("wide", "distanceGreedy", 0.5),
    )
    policies = ("aggressive", "fixedReserve", "criticality")
    for dep in DEPLOYMENTS:
        for beam, routing, alpha in configs:
            for pol in policies:
                cells.append(
                    NetworkCellSpec(
                        deployment=dep,
                        beam=beam,
                        routing=routing,
                        alpha=alpha,
                        policy=pol,
                    )
                )
    return tuple(cells)


ALL_36_CELLS: tuple[NetworkCellSpec, ...] = _build_all_36_cells()


@dataclass(frozen=True)
class NetworkSizeResult:
    """Pooled 20-seed and seed-1 per-node results for one (cell, N) group."""

    n_nodes: int
    hours: float
    n_seeds: int
    total_nodes: int
    base_counts: np.ndarray  # (5,) int64
    etx_counts: np.ndarray  # (5,) int64
    metrics: DistributionMetrics
    # Seed-1 per-node results sorted by illuminance ascending (matching JS runners)
    seed1_base_nodes: tuple[NetworkNodeResult, ...]
    seed1_etx_nodes: tuple[NetworkNodeResult, ...]


@dataclass(frozen=True)
class NetworkCellResult:
    """Complete result for one cell across node sizes (default N = 12, 24, 36)."""

    spec: NetworkCellSpec
    sizes: tuple[NetworkSizeResult, ...]

    def size(self, n_nodes: int) -> NetworkSizeResult:
        for s in self.sizes:
            if s.n_nodes == n_nodes:
                return s
        raise KeyError(f"Node size {n_nodes} not present in {self.spec.folder_name}")


def _sort_by_illum(nodes: Sequence[NetworkNodeResult]) -> tuple[NetworkNodeResult, ...]:
    return tuple(sorted(nodes, key=lambda x: x.illum))


def _serialize_node(n: NetworkNodeResult) -> dict:
    return {
        "idx": n.idx,
        "seed": n.seed,
        "name": n.name,
        "role": n.role,
        "illum": n.illum,
        "en": n.en,
        "finalV": n.final_v,
        "vMean": n.v_mean,
        "vStd": n.v_std,
        "outagePct": n.outage_pct,
        "etxTx": n.etx_tx_j,
        "etxRx": n.etx_rx_j,
        "aggressiveEntries": n.aggressive_entries,
    }


def _deserialize_node(d: dict) -> NetworkNodeResult:
    return NetworkNodeResult(
        idx=int(d["idx"]),
        seed=int(d["seed"]),
        name=str(d["name"]),
        role=str(d["role"]),
        illum=int(d["illum"]),
        en=float(d["en"]),
        final_v=float(d["finalV"]),
        v_mean=float(d["vMean"]),
        v_std=float(d["vStd"]),
        outage_pct=float(d["outagePct"]),
        etx_tx_j=float(d["etxTx"]),
        etx_rx_j=float(d["etxRx"]),
        aggressive_entries=int(d.get("aggressiveEntries", 0)),
    )


def _cell_cache_path(spec: NetworkCellSpec, cache_dir: Path | None = None) -> Path:
    root = default_cache_dir() if cache_dir is None else Path(cache_dir)
    return root / f"network_{spec.folder_name}_{__version__}.json"


def _base_cache_path(deployment: str, n_nodes: int, cache_dir: Path | None = None) -> Path:
    root = default_cache_dir() if cache_dir is None else Path(cache_dir)
    return root / f"network_base_{deployment}_N{n_nodes}_{__version__}.json"


def _load_or_run_baseline(
    deployment: str,
    n_nodes: int,
    seeds: tuple[int, ...],
    hours: float,
    use_cache: bool,
    cache_dir: Path | None,
) -> tuple[np.ndarray, tuple[NetworkNodeResult, ...]]:
    """Run (or load cached) no-ETX baseline for (deployment, n_nodes, seeds)."""
    is_default = seeds == DEFAULT_SEEDS and abs(hours - 48.0) < 1e-9
    cpath = _base_cache_path(deployment, n_nodes, cache_dir)
    if use_cache and is_default and cpath.exists():
        raw = json.loads(cpath.read_text(encoding="utf-8"))
        return (
            np.array(raw["counts"], dtype=np.int64),
            tuple(_deserialize_node(x) for x in raw["seed1_nodes"]),
        )

    scenes = [build_deployment(deployment, n_nodes, s) for s in seeds]
    runs = run_network_batch(scenes, etx_enabled=False, hours=hours)
    all_en = [nd.en for r in runs for nd in r.nodes]
    counts = bin_counts(all_en)
    s1_idx = seeds.index(1) if 1 in seeds else 0
    s1_nodes = _sort_by_illum(runs[s1_idx].nodes)

    if use_cache and is_default:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "deployment": deployment,
                    "n_nodes": n_nodes,
                    "hours": hours,
                    "seeds": list(seeds),
                    "counts": counts.tolist(),
                    "seed1_nodes": [_serialize_node(x) for x in s1_nodes],
                }
            ),
            encoding="utf-8",
        )
        os.replace(tmp, cpath)

    return counts, s1_nodes


def to_full_results_dict(cell: NetworkCellResult) -> dict:
    """Serialize a NetworkCellResult in the JS runner `*_full_results.json` schema."""

    def _mk_bins(counts: np.ndarray, total: int) -> list[dict]:
        return [
            {"label": label, "count": int(counts[i]), "frac": float(counts[i]) / total}
            for i, label in enumerate(ENERGY_BINS)
        ]

    seed1_list = []
    pooled_list = []
    for sz in cell.sizes:
        s1_b_counts = bin_counts([x.en for x in sz.seed1_base_nodes])
        s1_e_counts = bin_counts([x.en for x in sz.seed1_etx_nodes])
        seed1_list.append(
            {
                "nodeCount": sz.n_nodes,
                "hours": sz.hours,
                "seed": 1,
                "ssnCount": sum(1 for x in sz.seed1_base_nodes if x.role == "ssn"),
                "base": {
                    "nodes": [_serialize_node(x) for x in sz.seed1_base_nodes],
                    "bins": _mk_bins(s1_b_counts, sz.n_nodes),
                },
                "etx": {
                    "nodes": [_serialize_node(x) for x in sz.seed1_etx_nodes],
                    "bins": _mk_bins(s1_e_counts, sz.n_nodes),
                },
            }
        )
        pooled_list.append(
            {
                "nodeCount": sz.n_nodes,
                "hours": sz.hours,
                "seeds": sz.n_seeds,
                "total": sz.total_nodes,
                "base": {"bins": _mk_bins(sz.base_counts, sz.total_nodes)},
                "etx": {"bins": _mk_bins(sz.etx_counts, sz.total_nodes)},
            }
        )
    return {
        "seed1": seed1_list,
        "pooled": pooled_list,
        "config": {
            "deployment": cell.spec.deployment,
            "beam": cell.spec.beam,
            "beamDeg": cell.spec.beam_deg,
            "routing": cell.spec.routing,
            "alpha": cell.spec.alpha,
            "policy": cell.spec.policy,
            "hardware": "atmega328p",
        },
    }


def _from_full_results_dict(spec: NetworkCellSpec, data: dict) -> NetworkCellResult:
    sizes: list[NetworkSizeResult] = []
    for p_grp, s1_grp in zip(data["pooled"], data["seed1"]):
        b_cnt = np.array([b["count"] for b in p_grp["base"]["bins"]], dtype=np.int64)
        e_cnt = np.array([b["count"] for b in p_grp["etx"]["bins"]], dtype=np.int64)
        sizes.append(
            NetworkSizeResult(
                n_nodes=int(p_grp["nodeCount"]),
                hours=float(p_grp["hours"]),
                n_seeds=int(p_grp["seeds"]),
                total_nodes=int(p_grp["total"]),
                base_counts=b_cnt,
                etx_counts=e_cnt,
                metrics=compute_distribution_metrics(b_cnt, e_cnt),
                seed1_base_nodes=tuple(_deserialize_node(x) for x in s1_grp["base"]["nodes"]),
                seed1_etx_nodes=tuple(_deserialize_node(x) for x in s1_grp["etx"]["nodes"]),
            )
        )
    return NetworkCellResult(spec=spec, sizes=tuple(sizes))


def format_pooled_bins_csv(
    cell: NetworkCellResult,
    *,
    base_label: str = "without_etx",
    etx_label: str = "with_etx",
) -> str:
    """Format `*_pooled_bins.csv` matching `csvgen.py pooled_bins_csv`."""
    lines = ["scenario_nodes,scenario,bin,count,total_nodes,fraction_pct"]
    for sz in cell.sizes:
        for label_s, counts in ((base_label, sz.base_counts), (etx_label, sz.etx_counts)):
            for i, bname in enumerate(ENERGY_BINS):
                frac = float(counts[i]) / sz.total_nodes
                lines.append(
                    f"{sz.n_nodes},{label_s},{bname},{int(counts[i])},{sz.total_nodes},{js_fixed(frac * 100.0, 1)}"
                )
    return "\n".join(lines) + "\n"


def format_seed1_per_node_csv(
    cell: NetworkCellResult,
    *,
    include_aggressive_col: bool = False,
) -> str:
    """Format `*_seed1_per_node.csv` matching `csvgen.py seed1_csv`."""
    header = (
        "scenario_nodes,seed,node,role,illuminance_lx,e_n_noetx,e_n_etx,final_v_noetx,"
        "final_v_etx,outage_noetx_pct,outage_etx_pct,etx_sent_J,etx_received_J"
        + (",aggressive_entries" if include_aggressive_col else "")
    )
    lines = [header]
    for sz in cell.sizes:
        etx_map = {n.name: n for n in sz.seed1_etx_nodes}
        for b in sz.seed1_base_nodes:
            x = etx_map[b.name]
            fields = [
                str(sz.n_nodes),
                "1",
                b.name,
                b.role.upper(),
                str(b.illum),
                js_fixed(b.en, 4),
                js_fixed(x.en, 4),
                js_fixed(b.final_v, 3),
                js_fixed(x.final_v, 3),
                js_fixed(b.outage_pct * 100.0, 1),
                js_fixed(x.outage_pct * 100.0, 1),
                js_fixed(x.etx_tx_j, 1),
                js_fixed(x.etx_rx_j, 2),
            ]
            if include_aggressive_col:
                fields.append(str(x.aggressive_entries))
            lines.append(",".join(fields))
    return "\n".join(lines) + "\n"


def format_wide_csv(cell: NetworkCellResult) -> str:
    """Format `<folder>.csv` matching `csvgen.py wide_csv`."""
    lines = [
        "scenario_nodes,bin,without_etx_count,with_etx_count,total_nodes,"
        "without_etx_pct,with_etx_pct,delta_pct"
    ]
    for sz in cell.sizes:
        t = sz.total_nodes
        for i, bname in enumerate(ENERGY_BINS):
            c0, c1 = int(sz.base_counts[i]), int(sz.etx_counts[i])
            p0, p1 = 100.0 * c0 / t, 100.0 * c1 / t
            lines.append(f"{sz.n_nodes},{bname},{c0},{c1},{t},{p0:.1f},{p1:.1f},{p1 - p0:+.1f}")
    return "\n".join(lines) + "\n"


def write_cell_outputs(
    cell: NetworkCellResult,
    out_dir: Path,
    *,
    include_aggressive_col: bool = False,
) -> dict[str, Path]:
    """Write the 4 data files (full_results.json, pooled_bins.csv, seed1_per_node.csv, wide csv)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = cell.spec.file_prefix
    paths = {
        "json": out_dir / f"{prefix}_full_results.json",
        "pooled_bins": out_dir / f"{prefix}_pooled_bins.csv",
        "seed1_per_node": out_dir / f"{prefix}_seed1_per_node.csv",
        "wide": out_dir / f"{cell.spec.folder_name}.csv",
    }
    paths["json"].write_text(json.dumps(to_full_results_dict(cell), indent=2), encoding="utf-8")
    paths["pooled_bins"].write_text(format_pooled_bins_csv(cell), encoding="utf-8")
    paths["seed1_per_node"].write_text(
        format_seed1_per_node_csv(cell, include_aggressive_col=include_aggressive_col),
        encoding="utf-8",
    )
    paths["wide"].write_text(format_wide_csv(cell), encoding="utf-8")
    return paths


def run_cell(
    deployment: str,
    n_nodes: int | Sequence[int] = DEFAULT_NODE_SIZES,
    routing: str = "distanceGreedy",
    alpha: float = 0.5,
    policy: str = "aggressive",
    beam: str = "narrow",
    seeds: Sequence[int] = DEFAULT_SEEDS,
    *,
    hours: float = 48.0,
    use_cache: bool = True,
    cache_dir: Path | None = None,
) -> NetworkCellResult:
    """Run one network study cell across requested node counts and seeds."""
    sizes_tup = (int(n_nodes),) if isinstance(n_nodes, int) else tuple(int(x) for x in n_nodes)
    seeds_tup = tuple(int(s) for s in seeds)
    spec = NetworkCellSpec(
        deployment=deployment,
        beam=beam,
        routing=routing,
        alpha=float(alpha),
        policy=policy,
    )

    is_full_cell = (
        sizes_tup == DEFAULT_NODE_SIZES
        and seeds_tup == DEFAULT_SEEDS
        and abs(hours - 48.0) < 1e-9
    )
    cpath = _cell_cache_path(spec, cache_dir)
    if use_cache and is_full_cell and cpath.exists():
        return _from_full_results_dict(spec, json.loads(cpath.read_text(encoding="utf-8")))

    size_results: list[NetworkSizeResult] = []
    s1_idx = seeds_tup.index(1) if 1 in seeds_tup else 0
    for n in sizes_tup:
        base_counts, s1_base = _load_or_run_baseline(
            deployment, n, seeds_tup, hours, use_cache=use_cache, cache_dir=cache_dir
        )
        scenes = [build_deployment(deployment, n, s) for s in seeds_tup]
        etx_runs: list[NetworkRunResult] = run_network_batch(
            scenes,
            etx_enabled=True,
            beam_deg=spec.beam_deg,
            routing=spec.routing,
            alpha=spec.alpha,
            policy=spec.policy,
            hours=hours,
        )
        etx_counts = bin_counts([nd.en for r in etx_runs for nd in r.nodes])
        s1_etx = _sort_by_illum(etx_runs[s1_idx].nodes)
        total = n * len(seeds_tup)
        size_results.append(
            NetworkSizeResult(
                n_nodes=n,
                hours=hours,
                n_seeds=len(seeds_tup),
                total_nodes=total,
                base_counts=base_counts,
                etx_counts=etx_counts,
                metrics=compute_distribution_metrics(base_counts, etx_counts),
                seed1_base_nodes=s1_base,
                seed1_etx_nodes=s1_etx,
            )
        )

    result = NetworkCellResult(spec=spec, sizes=tuple(size_results))
    if use_cache and is_full_cell:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_suffix(".tmp")
        tmp.write_text(json.dumps(to_full_results_dict(result)), encoding="utf-8")
        os.replace(tmp, cpath)
    return result


def _worker_run_cell(args: tuple[NetworkCellSpec, bool, str | None]) -> tuple[str, NetworkCellResult]:
    spec, use_cache, cache_dir_str = args
    cdir = Path(cache_dir_str) if cache_dir_str is not None else None
    res = run_cell(
        spec.deployment,
        DEFAULT_NODE_SIZES,
        routing=spec.routing,
        alpha=spec.alpha,
        policy=spec.policy,
        beam=spec.beam,
        seeds=DEFAULT_SEEDS,
        hours=48.0,
        use_cache=use_cache,
        cache_dir=cdir,
    )
    return spec.folder_name, res


def run_all_network_cells(
    cells: Sequence[NetworkCellSpec] = ALL_36_CELLS,
    *,
    max_workers: int | None = None,
    use_cache: bool = True,
    cache_dir: Path | None = None,
) -> dict[str, NetworkCellResult]:
    """Run all requested network cells in parallel across CPU cores with shared baseline caching."""
    # Pre-populate the 9 shared no-ETX baselines first (3 deployments x 3 sizes) so workers reuse them
    deps_needed = sorted({c.deployment for c in cells})
    if use_cache:
        for dep in deps_needed:
            for n in DEFAULT_NODE_SIZES:
                _load_or_run_baseline(
                    dep, n, DEFAULT_SEEDS, 48.0, use_cache=True, cache_dir=cache_dir
                )

    results: dict[str, NetworkCellResult] = {}
    pending: list[NetworkCellSpec] = []
    for c in cells:
        cpath = _cell_cache_path(c, cache_dir)
        if use_cache and cpath.exists():
            results[c.folder_name] = _from_full_results_dict(
                c, json.loads(cpath.read_text(encoding="utf-8"))
            )
        else:
            pending.append(c)

    if not pending:
        return results

    workers = max_workers or min(len(pending), os.cpu_count() or 1)
    cdir_str = str(cache_dir) if cache_dir is not None else None
    if workers <= 1:
        for c in pending:
            k, res = _worker_run_cell((c, use_cache, cdir_str))
            results[k] = res
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker_run_cell, (c, use_cache, cdir_str)) for c in pending]
            for fut in as_completed(futs):
                k, res = fut.result()
                results[k] = res
    return results
