import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import csv
    from pathlib import Path

    import marimo as mo
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from energynet.experiments.network import (
        ALL_36_CELLS,
        DEFAULT_NODE_SIZES,
        DEPLOYMENTS,
        run_all_network_cells,
    )
    from energynet.network.metrics import (
        BIN_LABELS_PAPER,
        ENERGY_BINS,
        compute_distribution_metrics,
    )

    return (
        ALL_36_CELLS,
        BIN_LABELS_PAPER,
        DEFAULT_NODE_SIZES,
        DEPLOYMENTS,
        ENERGY_BINS,
        Path,
        compute_distribution_metrics,
        csv,
        mo,
        np,
        plt,
        run_all_network_cells,
    )


@app.cell
def _(DEPLOYMENTS, mo):
    _header = mo.md(
        """
        # DE-LIoT Network-Level Multi-Hop ETX Study (ATmega328P)

        Reproduces NPJ paper Section 5.2 (Figs. 15-18 and Table 5) across the 36-cell ATmega328P
        study matrix (`{office, storage, corridor} x {narrow DG, narrow EA-0.4, narrow EA-0.8, wide DG} x {A, B, C}`),
        ported verbatim from `feature/deployment_nrf`, with parity checks against `report_paper/`.

        | Deployment | Room / Geometry | OAP Calibration (50 W cap) | ETX Range | PV Area |
        |---|---|---|---|---|
        | **Office** | 4.8 x 2.2 x 3.6 m chained 3D random | darkest node = 150 lx | 0.50 m | 76 cm^2 |
        | **Storage** | 8 x 4 x 3 m, 3 racks x 2 rows x 2 faces | mean = 150 lx | 0.50 m | 100 cm^2 |
        | **Corridor** | 4 x 1 m LINE2 wall-mounted | mean = 150 lx | 0.40 m | 100 cm^2 |
        """
    )

    dep_selector = mo.ui.dropdown(
        options={_d.capitalize(): _d for _d in DEPLOYMENTS},
        value="Office",
        label="Deployment (3x3 combined figure)",
    )
    mode_switch = mo.ui.radio(
        options={
            "Quick (reference CSV preview)": "quick",
            "Full (simulated + cached 36-cell matrix)": "full",
        },
        value="Quick (reference CSV preview)",
        label="Data source",
    )
    recompute_btn = mo.ui.run_button(label="Recompute (bypass cache)")
    mo.vstack([_header, mo.hstack([mode_switch, dep_selector, recompute_btn])])
    return dep_selector, mode_switch, recompute_btn


@app.cell
def _(
    ALL_36_CELLS,
    ENERGY_BINS,
    Path,
    compute_distribution_metrics,
    csv,
    mode_switch,
    np,
    recompute_btn,
    run_all_network_cells,
):
    is_full = mode_switch.value == "full"
    _force = bool(recompute_btn.value)
    ref_net_dir = Path(__file__).resolve().parents[1] / "tests" / "data" / "reference" / "network"
    sim_cells = run_all_network_cells(ALL_36_CELLS, use_cache=not _force) if is_full else None

    # Load reference pooled counts from report_paper/ for all 36 cells
    ref_counts = {}
    for _spec in ALL_36_CELLS:
        _p = ref_net_dir / _spec.folder_name / f"{_spec.folder_name}.csv"
        _by_n = {}
        with _p.open("r", encoding="utf-8", newline="") as _fh:
            for _row in csv.DictReader(_fh):
                _n = int(_row["scenario_nodes"])
                if _n not in _by_n:
                    _by_n[_n] = (np.zeros(5, dtype=np.int64), np.zeros(5, dtype=np.int64))
                _bi = ENERGY_BINS.index(_row["bin"])
                _by_n[_n][0][_bi] = int(_row["without_etx_count"])
                _by_n[_n][1][_bi] = int(_row["with_etx_count"])
        ref_counts[_spec.folder_name] = _by_n

    # Active counts lookup: simulated if full mode, else reference CSV
    active_counts = {}
    active_metrics = {}
    for _spec in ALL_36_CELLS:
        _fn = _spec.folder_name
        active_counts[_fn] = {}
        active_metrics[_fn] = {}
        for _n in (12, 24, 36):
            if sim_cells is not None:
                _sz = sim_cells[_fn].size(_n)
                _b, _e = _sz.base_counts, _sz.etx_counts
                _m = _sz.metrics
            else:
                _b, _e = ref_counts[_fn][_n]
                _m = compute_distribution_metrics(_b, _e)
            active_counts[_fn][_n] = (_b, _e)
            active_metrics[_fn][_n] = _m

    return active_counts, active_metrics, is_full, ref_counts, ref_net_dir, sim_cells


@app.cell
def _(
    BIN_LABELS_PAPER,
    DEFAULT_NODE_SIZES,
    active_counts,
    active_metrics,
    dep_selector,
    is_full,
    mo,
    np,
    plt,
):
    # Section 1: 3x3 combined scenario figure (Figs. 15-17 layout)
    _dep = dep_selector.value
    _policies = [
        ("aggressive", "Aggressive"),
        ("fixed_reserve", "Fixed"),
        ("criticality_aware_reserve", "Criticality-aware"),
    ]
    _colors = [
        "#0072BD",
        "#D95319",
        "#EDB120",
        "#7E2F8E",
        "#77AC30",
        "#4DBEEE",
        "#A2142F",
    ]

    _fig, _axes = plt.subplots(3, 3, figsize=(13.5, 10.2))
    for _col, _n in enumerate(DEFAULT_NODE_SIZES):
        # Row 0: Energy-state distribution (No ETX + DG x 3 + EA-0.4 x 3)
        _ax0 = _axes[0, _col]
        _keys = [
            f"{_dep}__narrow__distance_greedy__aggressive",
            f"{_dep}__narrow__distance_greedy__fixed_reserve",
            f"{_dep}__narrow__distance_greedy__criticality_aware_reserve",
            f"{_dep}__narrow__energy_aware_greedy_alpha_0.4__aggressive",
            f"{_dep}__narrow__energy_aware_greedy_alpha_0.4__fixed_reserve",
            f"{_dep}__narrow__energy_aware_greedy_alpha_0.4__criticality_aware_reserve",
        ]
        _b0, _ = active_counts[_keys[0]][_n]
        _tot = float(np.sum(_b0))
        _series = [100.0 * _b0 / _tot]
        for _k in _keys:
            _, _e = active_counts[_k][_n]
            _series.append(100.0 * _e / _tot)
        _x = np.arange(5)
        _w = 0.11
        _labels0 = ["No ETX", "DG-A", "DG-B", "DG-C", "EA0.4-A", "EA0.4-B", "EA0.4-C"]
        for _si, (_vals, _lab) in enumerate(zip(_series, _labels0)):
            _off = (_si - 3.0) * _w
            _kw = {"hatch": "//", "alpha": 0.65} if _si == 0 else {}
            _ax0.bar(
                _x + _off,
                _vals,
                _w,
                color=_colors[_si],
                edgecolor="k",
                linewidth=0.4,
                label=_lab if _col == 0 else None,
                **_kw,
            )
        _ax0.set_xticks(_x)
        _ax0.set_xticklabels(BIN_LABELS_PAPER, rotation=18, ha="right", fontsize=8)
        _ax0.set_ylim(0, 100)
        _ax0.set_title(f"{_dep.capitalize()} N = {_n}")
        if _col == 0:
            _ax0.set_ylabel("Nodes (%)")
            _ax0.legend(fontsize=6.8, ncol=2, loc="upper right")
        _ax0.grid(True, axis="y", alpha=0.25)

        # Row 1: R_OR and I_NC bars
        _ax1 = _axes[1, _col]
        _xp = np.arange(3)
        _wp = 0.18
        _dg_ror, _ea_ror, _dg_inc, _ea_inc = [], [], [], []
        for _ptok, _ in _policies:
            _md = active_metrics[f"{_dep}__narrow__distance_greedy__{_ptok}"][_n]
            _me = active_metrics[f"{_dep}__narrow__energy_aware_greedy_alpha_0.4__{_ptok}"][_n]
            _dg_ror.append(_md.r_or_display_pct)
            _ea_ror.append(_me.r_or_display_pct)
            _dg_inc.append(0.0 if np.isnan(_md.i_nc_pct) else _md.i_nc_pct)
            _ea_inc.append(0.0 if np.isnan(_me.i_nc_pct) else _me.i_nc_pct)
        _ax1.bar(_xp - 1.5 * _wp, _dg_ror, _wp, color=_colors[0], edgecolor="k", lw=0.4, label="DG R_OR" if _col == 0 else None)
        _ax1.bar(_xp - 0.5 * _wp, _ea_ror, _wp, color=_colors[1], edgecolor="k", lw=0.4, label="EA0.4 R_OR" if _col == 0 else None)
        _ax1.bar(_xp + 0.5 * _wp, _dg_inc, _wp, color=_colors[2], edgecolor="k", lw=0.4, label="DG I_NC" if _col == 0 else None)
        _ax1.bar(_xp + 1.5 * _wp, _ea_inc, _wp, color=_colors[3], edgecolor="k", lw=0.4, label="EA0.4 I_NC" if _col == 0 else None)
        _ax1.set_xticks(_xp)
        _ax1.set_xticklabels([_p[1] for _p in _policies], rotation=12, ha="right", fontsize=8)
        _ax1.set_ylim(0, 175)
        if _col == 0:
            _ax1.set_ylabel("Relative change (%)")
            _ax1.legend(fontsize=7, ncol=2, loc="upper right")
        _ax1.grid(True, axis="y", alpha=0.25)

        # Row 2: Normalized Wasserstein redistribution W1%
        _ax2 = _axes[2, _col]
        _ww = 0.28
        _dg_w = [active_metrics[f"{_dep}__narrow__distance_greedy__{_ptok}"][_n].w1_pct for _ptok, _ in _policies]
        _ea_w = [active_metrics[f"{_dep}__narrow__energy_aware_greedy_alpha_0.4__{_ptok}"][_n].w1_pct for _ptok, _ in _policies]
        _ax2.bar(_xp - 0.5 * _ww, _dg_w, _ww, color=_colors[0], edgecolor="k", lw=0.4, label="Distance-Greedy" if _col == 0 else None)
        _ax2.bar(_xp + 0.5 * _ww, _ea_w, _ww, color=_colors[1], edgecolor="k", lw=0.4, label="Energy-Aware (a=0.4)" if _col == 0 else None)
        _ax2.set_xticks(_xp)
        _ax2.set_xticklabels([_p[1] for _p in _policies], rotation=12, ha="right", fontsize=8)
        _ax2.set_ylim(0, 60)
        if _col == 0:
            _ax2.set_ylabel("W1% redistribution (%)")
            _ax2.legend(fontsize=7.5, loc="upper right")
        _ax2.grid(True, axis="y", alpha=0.25)

    _src_tag = "Simulated 20-seed 48 h" if is_full else "Reference report_paper CSV"
    _fig.suptitle(f"{_dep.capitalize()} deployment ({_src_tag}) — Energy states, R_OR/I_NC, and W1%", fontsize=12)
    _fig.tight_layout()
    mo.vstack([mo.md("## 1. Per-Deployment Energy Distribution, R_OR / I_NC, and W1% (Figs. 15-17)"), _fig])
    return


@app.cell
def _(DEFAULT_NODE_SIZES, DEPLOYMENTS, active_metrics, mo, np, plt):
    # Section 2: Cross-deployment comparison (Fig. 18 style) & narrow vs wide beam
    _fig, _axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    _x = np.arange(len(DEFAULT_NODE_SIZES))
    _styles = [
        ("narrow__distance_greedy__aggressive", "Narrow DG-A", "-o"),
        ("narrow__distance_greedy__fixed_reserve", "Narrow DG-B", "--s"),
        ("narrow__distance_greedy__criticality_aware_reserve", "Narrow DG-C", ":^"),
        ("narrow__energy_aware_greedy_alpha_0.4__aggressive", "Narrow EA0.4-A", "-d"),
        ("wide__distance_greedy__aggressive", "Wide 45 deg DG-A", "-.x"),
    ]
    for _ax, _dep in zip(_axes, DEPLOYMENTS):
        for _suffix, _label, _fmt in _styles:
            _vals = [active_metrics[f"{_dep}__{_suffix}"][_n].r_or_display_pct for _n in DEFAULT_NODE_SIZES]
            _ax.plot(_x, _vals, _fmt, label=_label, linewidth=1.6, markersize=5)
        _ax.set_xticks(_x)
        _ax.set_xticklabels([f"N={_n}" for _n in DEFAULT_NODE_SIZES])
        _ax.set_ylim(0, 108)
        _ax.set_title(f"{_dep.capitalize()}: Outage-risk recovery R_OR (%)")
        _ax.grid(True, alpha=0.25)
    _axes[0].set_ylabel("R_OR (%)")
    _axes[2].legend(fontsize=7.5, loc="upper right")
    _fig.tight_layout()
    mo.vstack([mo.md("## 2. Outage-Risk Recovery Across Scale, Policy, Routing, and Beamwidth (Fig. 18)"), _fig])
    return


@app.cell
def _(DEFAULT_NODE_SIZES, DEPLOYMENTS, active_metrics, mo):
    # Section 3: Table 5 — Summary table across deployments, sizes, routings, policies
    _rows = [
        "| Deployment | N | Routing | Policy | P_crit NoETX (%) | P_crit ETX (%) | R_OR (%) | I_NC exact (%) | I_NC script (%) | W1% |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _dep in DEPLOYMENTS:
        for _n in DEFAULT_NODE_SIZES:
            for _rtok, _rlabel in (
                ("distance_greedy", "DG"),
                ("energy_aware_greedy_alpha_0.4", "EA-0.4"),
            ):
                for _ptok, _plabel in (
                    ("aggressive", "A (Agg.)"),
                    ("fixed_reserve", "B (Fixed)"),
                    ("criticality_aware_reserve", "C (Crit.)"),
                ):
                    _m = active_metrics[f"{_dep}__narrow__{_rtok}__{_ptok}"][_n]
                    _rows.append(
                        f"| {_dep.capitalize()} | {_n} | {_rlabel} | {_plabel} "
                        f"| {_m.p_crit_noetx_pct:.1f} | {_m.p_crit_etx_pct:.1f} "
                        f"| {_m.r_or_pct:.1f} | {_m.i_nc_pct:.1f} | {_m.i_nc_script_pct:.1f} | {_m.w1_pct:.1f} |"
                    )
    mo.vstack([mo.md("## 3. Table 5 — Network-Level Redistribution Metrics (Narrow 5 deg ETX)"), mo.md("\n".join(_rows))])
    return


@app.cell
def _(ALL_36_CELLS, DEFAULT_NODE_SIZES, is_full, mo, np, ref_counts, sim_cells):
    # Section 4: Parity panel against report_paper (all 36 cells)
    if not is_full or sim_cells is None:
        _msg = mo.md(
            "## 4. Parity Panel against `report_paper/` (36 cells)\n\n"
            "_Switch **Data source** to **Full (simulated + cached 36-cell matrix)** to run live bin-count parity checks against all 36 `report_paper/` reference folders._"
        )
    else:
        _n_exact = 0
        _n_total = 0
        _max_diff = 0
        _rows = [
            "| Cell | Max base bin diff | Max ETX bin diff | Status |",
            "|---|---:|---:|---|",
        ]
        for _spec in ALL_36_CELLS:
            _fn = _spec.folder_name
            _cell = sim_cells[_fn]
            _mb = 0
            _me = 0
            for _n in DEFAULT_NODE_SIZES:
                _sz = _cell.size(_n)
                _rb, _re = ref_counts[_fn][_n]
                _db = int(np.max(np.abs(_sz.base_counts - _rb)))
                _de = int(np.max(np.abs(_sz.etx_counts - _re)))
                _mb = max(_mb, _db)
                _me = max(_me, _de)
                _n_total += 2
                if _db == 0:
                    _n_exact += 1
                if _de == 0:
                    _n_exact += 1
            _max_diff = max(_max_diff, _mb, _me)
            _st = "EXACT" if (_mb == 0 and _me == 0) else ("PASS (+-1 ulp)" if max(_mb, _me) <= 1 else "FAIL")
            _rows.append(f"| `{_fn}` | {_mb} | {_me} | **{_st}** |")
        _msg = mo.md(
            f"## 4. Parity Panel against `report_paper/` (36 cells)\n\n"
            f"Exact histogram matches: **{_n_exact} / {_n_total}** (max bin count diff = **{_max_diff}**).\n\n"
            + "\n".join(_rows)
        )
    _msg
    return


if __name__ == "__main__":
    app.run()
