import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from dataclasses import replace
    from pathlib import Path

    import marimo as mo
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from energynet.experiments.single_hop import compute_geometry, run_all
    from energynet.harvest import harvest_power, pv_module_w
    from energynet.io import read_twin_csv
    from energynet.optics import (
        CAL,
        etx_lux_at,
        illuminance_at,
        lambertian_order,
        receiver_aperture_m2,
        solve_offset_for_illum,
    )
    from energynet.params import ATMEGA328P_STUDY
    from energynet.storage import leakage_power, voltage_at_energy_state

    return (
        ATMEGA328P_STUDY,
        CAL,
        Path,
        compute_geometry,
        etx_lux_at,
        harvest_power,
        illuminance_at,
        lambertian_order,
        leakage_power,
        mo,
        np,
        plt,
        pv_module_w,
        read_twin_csv,
        receiver_aperture_m2,
        replace,
        run_all,
        solve_offset_for_illum,
        voltage_at_energy_state,
    )


@app.cell
def _(ATMEGA328P_STUDY, mo):
    _cfg = ATMEGA328P_STUDY
    _header = mo.md(
        f"""
        # DE-LIoT Single-Hop Energy Networking (ATmega328P)

        Reproduces NPJ paper Section 5.1.1 (Figs. 10-12) and validates parity against the digital-twin reference CSVs.

        | Parameter | Value |
        |---|---|
        | Power profile | **{_cfg.profile.label}** (standby {_cfg.profile.standby_mw} mW, uplink {_cfg.profile.data_uplink_mw} mW, sleep {_cfg.profile.deep_sleep_mw} mW) |
        | PSN target / OAP flux | **{_cfg.psn_lux:.0f} lx** / **{_cfg.oap_flux_lm:.0f} lm** (2.0 m drop) |
        | ETX emitter | **{_cfg.etx_lumen:.2f} lm**, P_ETX = **{_cfg.p_etx_mw:.2f} mW**, SSN face factor = **{_cfg.ssn_face:.1f}** |
        | Policies | A (aggressive), B (theta_res = {_cfg.theta_res}), C (theta_crit = {_cfg.theta_crit}) |
        """
    )

    beam_selector = mo.ui.dropdown(
        options={f"{_b} deg": _b for _b in _cfg.etx_beams_deg},
        value="5 deg",
        label="ETX beam half-angle",
    )
    oap_selector = mo.ui.dropdown(
        options={f"{_a} deg": _a for _a in _cfg.oap_angles_deg},
        value="10 deg",
        label="OAP angle (Fig. 10b panel)",
    )
    mode_switch = mo.ui.radio(
        options={
            "Quick (40 D pts, no reach solves)": "quick",
            "Full (200 D pts + 168 h reaches, cached)": "full",
        },
        value="Quick (40 D pts, no reach solves)",
        label="Simulation resolution",
    )
    recompute_btn = mo.ui.run_button(label="Recompute (bypass cache)")

    mo.vstack([_header, mo.hstack([mode_switch, beam_selector, oap_selector, recompute_btn])])
    return beam_selector, mode_switch, oap_selector, recompute_btn


@app.cell
def _(ATMEGA328P_STUDY, Path, mode_switch, recompute_btn, replace, run_all):
    is_full = mode_switch.value == "full"
    _force = bool(recompute_btn.value)
    _run_cfg = ATMEGA328P_STUDY if is_full else replace(ATMEGA328P_STUDY, d_points=40)
    results = run_all(
        _run_cfg,
        use_cache=not _force,
        include_reach=is_full,
        include_vcap=is_full,
    )
    ref_dir = Path(__file__).resolve().parents[1] / "tests" / "data" / "reference" / "atmega328p"
    return is_full, ref_dir, results


@app.cell
def _(
    CAL,
    etx_lux_at,
    harvest_power,
    lambertian_order,
    leakage_power,
    mo,
    pv_module_w,
    receiver_aperture_m2,
    solve_offset_for_illum,
    voltage_at_energy_state,
):
    # Section 1: Model self-checks
    _ap_poc = receiver_aperture_m2(0.394)
    _checks = [
        ("CAL constant", CAL, 932.10, 0.01, "lx*m^2/W"),
        ("Lambertian m(5 deg)", lambertian_order(5.0), 181.81, 0.01, "-"),
        ("Aperture (f=0.394)", _ap_poc * 1e4, 29.944, 0.001, "cm^2"),
        ("r_PSN (10 deg, 10500 lm)", solve_offset_for_illum(10, 800.0, 10500.0).r, 0.751, 0.002, "m"),
        ("r_PSN (60 deg, 10500 lm)", solve_offset_for_illum(60, 800.0, 10500.0).r, 0.293, 0.002, "m"),
        ("ETX avg lux (5 deg, 0.1 m, f=0.394)", etx_lux_at(0.1, 5.0, 2.39, rx_aperture_m2=_ap_poc), 798.0, 1.0, "lx"),
        ("P_mod(1000 lx)", float(pv_module_w(1000.0)) * 1e6, 879.48, 0.5, "uW"),
        ("Harvest(800 lx, f=1)", float(harvest_power(800.0, 1.0)) * 1e3, 1.595, 0.008, "mW"),
        ("V(e_n = 0.5)", float(voltage_at_energy_state(0.5)), 3.904, 0.001, "V"),
        ("P_leak(4.5 V, fresh)", float(leakage_power(4.5, 0.0)) * 1e6, 62.0, 0.1, "uW"),
        ("P_leak(4.5 V, 168 h)", float(leakage_power(4.5, 168.0)) * 1e6, 20.5, 0.1, "uW"),
    ]
    _rows = "\n".join(
        f"| {_name} | {_val:.4f} {_unit} | {_exp:.4f} {_unit} | {'✓' if abs(_val - _exp) <= _tol else '✗'} |"
        for _name, _val, _exp, _tol, _unit in _checks
    )
    mo.md(
        "## 1. Model Self-Checks\n\n"
        "| Check | Computed | Expected | Status |\n"
        "|---|---|---|---|\n"
        + _rows
    )
    return


@app.cell
def _(ATMEGA328P_STUDY, compute_geometry, illuminance_at, mo, np, plt):
    # Section 2: Geometry (r_PSN table + SSN ambient lux vs D)
    _geom = compute_geometry(ATMEGA328P_STUDY)
    _d_plot = np.linspace(0.05, 5.0, 200)

    _fig, _ax = plt.subplots(figsize=(7.5, 4.0))
    _lines = []
    for _deg, _sol in _geom.items():
        _on_axis = float(illuminance_at(0.0, _deg, oap_flux_lm=ATMEGA328P_STUDY.oap_flux_lm))
        _lines.append(
            f"| {_deg} deg | {_on_axis:.0f} lx | {_sol.r:.3f} m | {_sol.illum:.1f} lx | {'✓' if _sol.converged else '✗'} |"
        )
        _ssn_lx = illuminance_at(_sol.r + _d_plot, _deg, oap_flux_lm=ATMEGA328P_STUDY.oap_flux_lm)
        _ax.plot(_d_plot, _ssn_lx, label=f"{_deg} deg")

    _ax.set_xlabel("PSN-SSN separation D (m)")
    _ax.set_ylabel("SSN ambient illuminance (lx)")
    _ax.set_title("SSN Ambient Illuminance vs Separation (PSN @ 800 lx, OAP 10,500 lm)")
    _ax.set_yscale("log")
    _ax.set_ylim(1.0, 1000.0)
    _ax.grid(True, alpha=0.3)
    _ax.legend(ncol=3, fontsize=8)
    _fig.tight_layout()

    _md = mo.md(
        "## 2. Geometry\n\n"
        "| OAP angle | On-axis lux | r_PSN | Achieved PSN lux | Converged |\n"
        "|---|---|---|---|---|\n"
        + "\n".join(_lines)
    )
    mo.vstack([_md, _fig])
    return


@app.cell
def _(mo, plt, results):
    # Section 3: NPJ Fig. 10(a) — SSN OAP harvest vs D
    _fig, _ax = plt.subplots(figsize=(7.5, 4.2))
    for _ai, _deg in enumerate(results.oap_angles_deg):
        _ax.plot(results.d_grid, results.harvest_j[_ai], label=f"{_deg} deg")
    _ax.set_xlabel("PSN-SSN separation D (m)")
    _ax.set_ylabel("48 h gross OAP harvest (J)")
    _ax.set_title("NPJ Fig. 10(a): SSN OAP-Based Energy Harvesting vs Separation")
    _ax.set_xlim(0.0, 5.0)
    _ax.grid(True, alpha=0.3)
    _ax.legend(ncol=3, fontsize=8)
    _fig.tight_layout()
    mo.vstack([mo.md("## 3. NPJ Fig. 10(a) — SSN OAP Harvest vs D"), _fig])
    return


@app.cell
def _(mo, oap_selector, plt, results):
    # Section 4: NPJ Fig. 10(b) — SSN ETX energy vs D + etx_used_pct panel
    _sel_oap = int(oap_selector.value)
    _oap_i = results.oap_angles_deg.index(_sel_oap)

    _fig, (_ax_etx, _ax_used) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for _bi, _beam in enumerate(results.beams_deg):
        _ax_etx.plot(results.d_grid, results.etx_j[_bi, _oap_i], label=f"{_beam} deg ETX")
        _ax_used.plot(results.d_grid, results.etx_used_pct[_bi, _oap_i], label=f"{_beam} deg ETX")

    _ax_etx.set_xlabel("PSN-SSN separation D (m)")
    _ax_etx.set_ylabel("48 h ETX received energy (J)")
    _ax_etx.set_title(f"NPJ Fig. 10(b): ETX Energy ({_sel_oap} deg OAP)")
    _ax_etx.set_xlim(0.0, 2.0)
    _ax_etx.grid(True, alpha=0.3)
    _ax_etx.legend(fontsize=8)

    _ax_used.set_xlabel("PSN-SSN separation D (m)")
    _ax_used.set_ylabel("ETX energy utilized (%)")
    _ax_used.set_title(f"Share of Delivered ETX Banked ({_sel_oap} deg OAP)")
    _ax_used.set_xlim(0.0, 2.0)
    _ax_used.set_ylim(-5.0, 105.0)
    _ax_used.grid(True, alpha=0.3)
    _ax_used.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack([mo.md(f"## 4. NPJ Fig. 10(b) — ETX Energy & Utilization ({_sel_oap} deg OAP)"), _fig])
    return


@app.cell
def _(is_full, mo, np, plt, read_twin_csv, ref_dir, results):
    # Section 5: NPJ Fig. 11 — G_E vs D for 5 deg beam (D <= D1A)
    _b5 = results.beams_deg.index(5)
    _ref_gain5 = read_twin_csv(ref_dir / "gain-vs-d-5deg.csv")

    _fig, _ax = plt.subplots(figsize=(8.5, 4.6))
    for _deg in (10, 15, 20, 25, 30, 40, 60):
        _ai = results.oap_angles_deg.index(_deg)
        if results.reaches is not None:
            _d0 = float(results.reaches.d0[_ai])
            _d1a = float(results.reaches.d1a[_b5, _ai])
            _gd = float(results.reaches.g_d_pct[_b5, _ai])
        else:
            _d0 = float(_ref_gain5.top_meta[f"baseline_max_D_m_{_deg}deg"])
            _d1a = float(_ref_gain5.top_meta[f"optimal_D_m_policyA_{_deg}deg"])
            _gd = 100.0 * (_d1a - _d0) / _d0

        _mask = (results.d_grid <= _d1a) & (~np.isnan(results.energy_gain[_b5, _ai]))
        _d_sub = results.d_grid[_mask]
        _g_sub = results.energy_gain[_b5, _ai, _mask]
        (_line,) = _ax.plot(_d_sub, _g_sub, label=f"{_deg} deg OAP")
        _color = _line.get_color()
        _ax.axvline(_d0, color=_color, linestyle=":", alpha=0.5, linewidth=1.0)
        _ax.axvline(_d1a, color=_color, linestyle="--", alpha=0.6, linewidth=1.0)
        _ax.axvspan(_d0, _d1a, color=_color, alpha=0.08)
        if len(_d_sub) > 0:
            _ax.annotate(
                f"+{_gd:.1f}%",
                xy=(_d_sub[-1], _g_sub[-1]),
                xytext=(4, 2),
                textcoords="offset points",
                fontsize=7.5,
                color=_color,
            )

    _ax.axhline(1.0, color="gray", linestyle="-", linewidth=0.8, alpha=0.6)
    _ax.set_xlabel("PSN-SSN separation D (m)")
    _ax.set_ylabel("Energy gain G_E = E_acc(ETX) / E_acc(no ETX)")
    _subtitle = "" if is_full else " (quick mode: D0/D1A bounds from reference footers)"
    _ax.set_title(f"NPJ Fig. 11: Single-Hop Energy Gain (5 deg ETX, D <= D1A){_subtitle}")
    _ax.grid(True, alpha=0.3)
    _ax.legend(ncol=3, fontsize=8)
    _fig.tight_layout()
    mo.vstack([mo.md("## 5. NPJ Fig. 11 — Energy Gain G_E vs D (5 deg ETX)"), _fig])
    return


@app.cell
def _(mo, np, plt, read_twin_csv, ref_dir, results):
    # Section 6: NPJ Fig. 12 — G_D vs OAP angle (max over policies A/B/C)
    _paper_gd = {
        10: {5: 13.7, 10: 7.5, 15: 4.1, 20: 2.5, 30: 1.7},
        15: {5: 8.2, 10: 2.8, 15: 1.4, 20: 0.9, 30: 0.2},
        20: {5: 4.8, 10: 1.4, 15: 0.8, 20: 0.3, 30: 0.2},
        25: {5: 2.8, 10: 0.8, 15: 0.2, 20: 0.1, 30: 0.0},
        30: {5: 2.0, 10: 0.5, 15: 0.2, 20: 0.1, 30: 0.1},
        40: {5: 0.9, 10: 0.2, 15: 0.1, 20: 0.1, 30: 0.0},
        60: {5: 0.4, 10: 0.1, 15: 0.0, 20: 0.0, 30: 0.0},
    }

    _fig, _ax = plt.subplots(figsize=(7.5, 4.2))
    _angles = list(results.oap_angles_deg)

    if results.reaches is not None:
        _gd_mat = results.reaches.g_d_pct
        _note = "Computed from 168 h steady-state bisections (best of policies A/B/C)."
    else:
        _gd_mat = np.zeros((len(results.beams_deg), len(_angles)), dtype=np.float64)
        for _bi, _beam in enumerate(results.beams_deg):
            _csv_g = read_twin_csv(ref_dir / f"gain-vs-d-{_beam}deg.csv")
            for _ai, _deg in enumerate(_angles):
                _d0_ref = float(_csv_g.top_meta[f"baseline_max_D_m_{_deg}deg"])
                _d1_ref = max(
                    float(_csv_g.top_meta[f"optimal_D_m_policy{_pol}_{_deg}deg"]) for _pol in ("A", "B", "C")
                )
                _gd_mat[_bi, _ai] = 100.0 * (_d1_ref - _d0_ref) / _d0_ref
        _note = "Quick mode: displaying G_D from reference CSV reach footers (switch to Full mode to re-solve)."

    for _bi, _beam in enumerate(results.beams_deg):
        _ax.plot(_angles, _gd_mat[_bi], marker="o", markersize=4, label=f"{_beam} deg ETX")
    _ax.set_xlabel("OAP half-angle (deg)")
    _ax.set_ylabel("Autonomous range gain G_D (%)")
    _ax.set_title("NPJ Fig. 12: Autonomous Range Gain vs OAP Half-Angle")
    _ax.grid(True, alpha=0.3)
    _ax.legend(fontsize=8)
    _fig.tight_layout()

    _rows = []
    for _deg, _by_b in _paper_gd.items():
        _ai = _angles.index(_deg)
        _cells = [f"{_gd_mat[_bi, _ai]:.1f} ({_by_b[_b]:.1f})" for _bi, _b in enumerate(results.beams_deg)]
        _rows.append(f"| {_deg} deg | " + " | ".join(_cells) + " |")

    _md = mo.md(
        f"## 6. NPJ Fig. 12 — Autonomous Range Gain G_D\n\n{_note}\n\n"
        "Table shows `model (atmega-paper-numbers.md)` in %:\n\n"
        "| OAP \\ ETX | 5 deg | 10 deg | 15 deg | 20 deg | 30 deg |\n"
        "|---|---|---|---|---|---|\n"
        + "\n".join(_rows)
    )
    mo.vstack([_md, _fig])
    return


@app.cell
def _(beam_selector, mo, plt, read_twin_csv, ref_dir, results):
    # Section 7: V_Cap 4 h trace at D1A
    _sel_beam = int(beam_selector.value)
    _bi = results.beams_deg.index(_sel_beam)

    _fig, _ax = plt.subplots(figsize=(8.0, 4.2))
    if results.vcap_v is not None and results.vcap_t_h is not None:
        _t_h = results.vcap_t_h
        for _ai, _deg in enumerate(results.oap_angles_deg):
            if _deg in (10, 20, 30, 45, 60):
                _ax.plot(_t_h, results.vcap_v[_bi, _ai], label=f"{_deg} deg OAP", linewidth=0.9)
        _note = f"Simulated 4 h steady-edge trace (hours 2-6 of 6 h run) for {_sel_beam} deg ETX."
    else:
        _ref_vc = read_twin_csv(ref_dir / f"vcap-4h-{_sel_beam}deg.csv")
        _t_h = _ref_vc.data["t_h"]
        for _deg in (10, 20, 30, 45, 60):
            _col = [c for c in _ref_vc.columns if c.startswith(f"vcap_V_{_deg}deg_at_")][0]
            _ax.plot(_t_h, _ref_vc.data[_col], label=f"{_deg} deg OAP", linewidth=0.9)
        _note = f"Quick mode: displaying reference V_Cap trace for {_sel_beam} deg ETX (switch to Full mode to simulate)."

    _ax.axhline(3.2, color="red", linestyle=":", linewidth=0.8, label="V_min = 3.2 V")
    _ax.set_xlabel("Time (h)")
    _ax.set_ylabel("SSN V_Cap (V)")
    _ax.set_title(f"4-Hour SSN Capacitor Voltage Trace at D1A ({_sel_beam} deg ETX)")
    _ax.grid(True, alpha=0.3)
    _ax.legend(ncol=3, fontsize=8)
    _fig.tight_layout()
    mo.vstack([mo.md(f"## 7. V_Cap 4 h Trace at D1A\n\n{_note}"), _fig])
    return


@app.cell
def _(beam_selector, is_full, mo, np, plt, read_twin_csv, ref_dir, results):
    # Section 8: Parity panel against ATmega328P reference CSVs
    _sel_beam = int(beam_selector.value)
    _bi = results.beams_deg.index(_sel_beam)

    _ref_harv = read_twin_csv(ref_dir / "harvest-vs-d.csv")
    _ref_etx = read_twin_csv(ref_dir / "etx-vs-d.csv")
    _ref_used = read_twin_csv(ref_dir / "etx-used-vs-d.csv")
    _ref_gain = read_twin_csv(ref_dir / f"gain-vs-d-{_sel_beam}deg.csv")

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))
    for _deg in (10, 30):
        _ai = results.oap_angles_deg.index(_deg)
        _ax1.plot(_ref_etx.data["D_m"], _ref_etx.data[f"etx_J_{_deg}oap_{_sel_beam}beam"], "-", label=f"Ref {_deg} deg")
        _ax1.plot(results.d_grid, results.etx_j[_bi, _ai], "--", label=f"Sim {_deg} deg")
        _ax2.plot(_ref_gain.data["D_m"], _ref_gain.data[f"energy_gain_{_deg}deg"], "-", label=f"Ref {_deg} deg")
        _ax2.plot(results.d_grid, results.energy_gain[_bi, _ai], "--", label=f"Sim {_deg} deg")

    _ax1.set_title(f"Parity Overlay: ETX Energy ({_sel_beam} deg beam)")
    _ax1.set_xlabel("D (m)")
    _ax1.set_ylabel("ETX energy (J)")
    _ax1.set_xlim(0.0, 2.0)
    _ax1.grid(True, alpha=0.3)
    _ax1.legend(fontsize=8)

    _ax2.set_title(f"Parity Overlay: Energy Gain ({_sel_beam} deg beam)")
    _ax2.set_xlabel("D (m)")
    _ax2.set_ylabel("G_E")
    _ax2.set_xlim(0.0, 2.0)
    _ax2.set_ylim(0.95, 2.5)
    _ax2.grid(True, alpha=0.3)
    _ax2.legend(fontsize=8)
    _fig.tight_layout()

    if is_full:
        def _err_row(_name, _sim_arr, _ref_arr, _tol_abs, _tol_rel=None):
            _s_nan = np.isnan(_sim_arr)
            _r_nan = np.isnan(_ref_arr)
            _n_mis = int(np.sum(_s_nan != _r_nan))
            _both = (~_s_nan) & (~_r_nan)
            _diff = np.abs(_sim_arr[_both] - _ref_arr[_both]) if np.any(_both) else np.array([0.0])
            _max_abs = float(np.max(_diff))
            _denom = np.maximum(np.abs(_ref_arr[_both]), 1e-12) if np.any(_both) else np.array([1.0])
            _max_rel = float(np.max(_diff / _denom))
            if _tol_rel is not None:
                _ok = bool(np.all(_diff <= np.maximum(_tol_abs, _tol_rel * np.abs(_ref_arr[_both]))))
            else:
                _ok = _max_abs <= _tol_abs
            return f"| {_name} | {_max_abs:.5f} | {_max_rel:.2e} | {_n_mis} | {'PASS' if _ok else 'FAIL'} |"

        _harv_ref_mat = np.stack([_ref_harv.data[f"harvest_J_{_d}deg"] for _d in results.oap_angles_deg])
        _etx_ref_mat = np.stack([_ref_etx.data[f"etx_J_{_d}oap_{_sel_beam}beam"] for _d in results.oap_angles_deg])
        _used_ref_mat = np.stack([_ref_used.data[f"etx_used_pct_{_d}oap_{_sel_beam}beam"] for _d in results.oap_angles_deg])
        _gain_ref_mat = np.stack([_ref_gain.data[f"energy_gain_{_d}deg"] for _d in results.oap_angles_deg])

        _err_rows = [
            _err_row("harvest-vs-d.csv", results.harvest_j, _harv_ref_mat, 1e-3, 1e-4),
            _err_row(f"etx-vs-d.csv ({_sel_beam} deg)", results.etx_j[_bi], _etx_ref_mat, 0.01, 5e-3),
            _err_row(f"etx-used-vs-d.csv ({_sel_beam} deg)", results.etx_used_pct[_bi], _used_ref_mat, 0.5),
            _err_row(f"gain-vs-d-{_sel_beam}deg.csv", results.energy_gain[_bi], _gain_ref_mat, 1e-3),
        ]

        if results.vcap_v is not None:
            _ref_vc = read_twin_csv(ref_dir / f"vcap-4h-{_sel_beam}deg.csv")
            _v_diffs = []
            for _ai, _deg in enumerate(results.oap_angles_deg):
                _col = [c for c in _ref_vc.columns if c.startswith(f"vcap_V_{_deg}deg_at_")][0]
                _v_diffs.append(np.abs(results.vcap_v[_bi, _ai] - _ref_vc.data[_col]))
            _v_all = np.concatenate(_v_diffs)
            _rms_mv = float(np.sqrt(np.mean(_v_all * _v_all)) * 1e3)
            _max_mv = float(np.max(_v_all) * 1e3)
            _ok_vc = (_rms_mv <= 5.0) and (_max_mv <= 20.0)
            _err_rows.append(
                f"| vcap-4h-{_sel_beam}deg.csv | {_max_mv:.3f} mV (RMS {_rms_mv:.3f} mV) | - | 0 | {'PASS' if _ok_vc else 'FAIL'} |"
            )

        _reach_rows = []
        if results.reaches is not None:
            for _ai, _deg in enumerate(results.oap_angles_deg):
                _d0_s = results.reaches.format_reach("D0", _ai)
                _d0_r = _ref_gain.top_meta[f"baseline_max_D_m_{_deg}deg"]
                _da_s = results.reaches.format_reach("A", _ai, _bi)
                _da_r = _ref_gain.top_meta[f"optimal_D_m_policyA_{_deg}deg"]
                _db_s = results.reaches.format_reach("B", _ai, _bi)
                _db_r = _ref_gain.top_meta[f"optimal_D_m_policyB_{_deg}deg"]
                _dc_s = results.reaches.format_reach("C", _ai, _bi)
                _dc_r = _ref_gain.top_meta[f"optimal_D_m_policyC_{_deg}deg"]
                _reach_rows.append(
                    f"| {_deg} deg | {_d0_s} ({_d0_r}) | {_da_s} ({_da_r}) | {_db_s} ({_db_r}) | {_dc_s} ({_dc_r}) |"
                )

        _md = mo.md(
            "## 8. Parity Panel\n\n"
            "| File | Max Abs Error | Max Rel Error | NaN Mismatches | Verdict |\n"
            "|---|---|---|---|---|\n"
            + "\n".join(_err_rows)
            + "\n\n### Reach Footer Comparison (Sim vs Ref CSV, m)\n\n"
            "| OAP | D0 | Policy A | Policy B | Policy C |\n"
            "|---|---|---|---|---|\n"
            + "\n".join(_reach_rows)
        )
    else:
        _md = mo.md(
            "## 8. Parity Panel\n\n"
            "Quick mode (40 D points) overlays simulated curves onto the 200-point reference CSVs. "
            "Switch to **Full** mode to evaluate the full-grid error table and reach footer comparison."
        )

    mo.vstack([_md, _fig])
    return


@app.cell
def _(ATMEGA328P_STUDY, mo):
    # Section 9: Notes — code vs paper differences and quirk flags
    _q = ATMEGA328P_STUDY.quirks
    mo.md(
        f"""
        ## 9. Notes: Code vs. Paper Differences & Quirk Flags

        - **Storage lower clamp:** The engine floors stored energy at 0 J (not E_min) and disconnects the node load via a +0.2 V UVLO latch.
        - **ETX optical link:** Aperture-averaged, flux-conserving Lambertian model with PoC-calibrated flux 2.39 lm at P_ETX = 17.48 mW (paper quotes 17.5 mW).
        - **Derived burst timing:** Burst length, recovery interval, and fractional per-interval allowance are computed from each donor's own ambient surplus (no fixed burst length is stated in the NPJ draft).
        - **SSN face factor:** 1.0 in this single-hop study (0.394 is reserved for the shadowed PoC prototype validation).
        - **G_D definition:** Takes `max(D1A, D1B, D1C)` over policies A, B, and C.
        - **Active digital-twin quirk flags (`TwinQuirks`):** `burst_carryover={_q.burst_carryover}`, `bill_locked_donor={_q.bill_locked_donor}`. Setting both to `False` disables burst carry-over across interval wraps and stops billing locked donors mid-burst.
        """
    )
    return


if __name__ == "__main__":
    app.run()
