import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from energynet.experiments.two_hop import (
        OBSTACLE_HEIGHTS_M,
        REACH_XI,
        run_all_two_hop,
    )
    from energynet.io import read_twin_csv
    from energynet.params import ATMEGA328P_STUDY

    return (
        ATMEGA328P_STUDY,
        OBSTACLE_HEIGHTS_M,
        Path,
        REACH_XI,
        mo,
        np,
        plt,
        read_twin_csv,
        run_all_two_hop,
    )


@app.cell
def _(ATMEGA328P_STUDY, mo):
    _cfg = ATMEGA328P_STUDY
    _header = mo.md(
        f"""
        # DE-LIoT Two-Hop Relay & Obstacle Study (ATmega328P)

        Reproduces NPJ paper Sections 5.1.2-5.1.3 (Figs. 13-14) and the legacy relay-gain metric `G_MH(xi)`,
        with full parity checks against the 25 Phase-2 ATmega328P reference CSVs.

        | Parameter | Value |
        |---|---|
        | Power profile | **{_cfg.profile.label}** |
        | PSN target / OAP flux | **{_cfg.psn_lux:.0f} lx** / **{_cfg.oap_flux_lm:.0f} lm** (2.0 m drop) |
        | ETX emitter | **{_cfg.etx_lumen:.2f} lm**, P_ETX = **{_cfg.p_etx_mw:.2f} mW**, Policy A |
        | Steady-state window | **{_cfg.ss_hours:.0f} h**, settled tol {_cfg.settle_eps_v*1e3:.0f} mV, bisection tol {_cfg.eps_d_m*1e3:.0f} mm |
        """
    )

    beam_selector = mo.ui.dropdown(
        options={f"{_b} deg": _b for _b in _cfg.etx_beams_deg},
        value="5 deg",
        label="ETX beam (G_MH & parity panel)",
    )
    mode_switch = mo.ui.radio(
        options={
            "Quick (reference CSV preview)": "quick",
            "Full (simulated + cached two-hop grid)": "full",
        },
        value="Quick (reference CSV preview)",
        label="Data source",
    )
    recompute_btn = mo.ui.run_button(label="Recompute (bypass cache)")
    mo.vstack([_header, mo.hstack([mode_switch, beam_selector, recompute_btn])])
    return beam_selector, mode_switch, recompute_btn


@app.cell
def _(ATMEGA328P_STUDY, Path, mode_switch, recompute_btn, run_all_two_hop):
    is_full = mode_switch.value == "full"
    _force = bool(recompute_btn.value)
    two_hop_res = run_all_two_hop(ATMEGA328P_STUDY, use_cache=not _force) if is_full else None
    ref_dir = Path(__file__).resolve().parents[1] / "tests" / "data" / "reference" / "atmega328p"
    return is_full, ref_dir, two_hop_res


@app.cell
def _(ATMEGA328P_STUDY, REACH_XI, mo, np, plt, read_twin_csv, ref_dir, two_hop_res):
    # Section 1: NPJ Fig. 13 — Reach ratio rho(xi) = D2(xi) / D1
    _angles = ATMEGA328P_STUDY.oap_angles_deg
    _beams = ATMEGA328P_STUDY.etx_beams_deg
    _xi = np.asarray(REACH_XI, dtype=np.float64)

    if two_hop_res is not None:
        _rho = two_hop_res.reach_ratio.rho
        _best_rho = two_hop_res.reach_ratio.best_rho
        _src = "Simulated 168 h steady-state bisections."
    else:
        _rho = np.empty((len(_beams), len(_angles), len(_xi)), dtype=np.float64)
        for _bi, _b in enumerate(_beams):
            _csv = read_twin_csv(ref_dir / f"relay-reach-ratio-{_b}deg.csv")
            for _ai, _deg in enumerate(_angles):
                _rho[_bi, _ai] = _csv.data[f"reach_ratio_{_deg}deg"]
        _best_rho = np.max(_rho, axis=-1)
        _src = "Quick mode: loaded from reference CSVs (switch to Full mode to simulate)."

    _b5 = _beams.index(5)
    _b30 = _beams.index(30)
    _fig, (_ax1, _ax2, _ax3) = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for _deg in (10, 15, 20, 30, 40, 60):
        _ai = _angles.index(_deg)
        _ax1.plot(_xi, _rho[_b5, _ai], marker="o", markersize=3, label=f"{_deg} deg")
        _ax2.plot(_xi, _rho[_b30, _ai], marker="o", markersize=3, label=f"{_deg} deg")

    for _ax, _title in ((_ax1, "Fig. 13(a): 5 deg ETX"), (_ax2, "Fig. 13(b): 30 deg ETX")):
        _ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
        _ax.set_xlabel("Relay position xi = d(PSN, ERN) / D")
        _ax.set_ylabel("Reach ratio rho(xi) = D2 / D1")
        _ax.set_title(_title)
        _ax.set_ylim(0.88, 1.006)
        _ax.grid(True, alpha=0.3)
        _ax.legend(fontsize=7.5, ncol=2)

    for _bi, _b in enumerate(_beams):
        _ax3.plot(_angles, _best_rho[_bi], marker="o", markersize=3, label=f"{_b} deg ETX")
    _ax3.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    _ax3.set_xlabel("OAP half-angle (deg)")
    _ax3.set_ylabel("Best reach ratio max_xi rho(xi)")
    _ax3.set_title("Fig. 13(c): Best Relay Reach Ratio")
    _ax3.set_ylim(0.97, 1.006)
    _ax3.grid(True, alpha=0.3)
    _ax3.legend(fontsize=7.5)
    _fig.tight_layout()

    mo.vstack([mo.md(f"## 1. NPJ Fig. 13 — Relay Reach Ratio rho(xi)\n\n{_src}"), _fig])
    return


@app.cell
def _(ATMEGA328P_STUDY, OBSTACLE_HEIGHTS_M, mo, np, plt, read_twin_csv, ref_dir, two_hop_res):
    # Section 2: NPJ Fig. 14 — Obstacle gain G_obs (solid 0.3 m, dashed 0.6 m) & peak outage drop
    _angles = ATMEGA328P_STUDY.oap_angles_deg
    _beams = ATMEGA328P_STUDY.etx_beams_deg

    if two_hop_res is not None:
        _g_obs = two_hop_res.obstacle.g_obs_at_d1_pct
        _peak_drop = two_hop_res.obstacle.peak_outage_drop_pp
    else:
        _g_obs = np.full((len(OBSTACLE_HEIGHTS_M), len(_beams), len(_angles)), np.nan)
        _peak_drop = np.full((len(OBSTACLE_HEIGHTS_M), len(_beams), len(_angles)), np.nan)
        for _bi, _b in enumerate(_beams):
            _csv = read_twin_csv(ref_dir / f"obstacle-summary-{_b}deg.csv")
            for _ri in range(_csv.n_rows):
                _hi = OBSTACLE_HEIGHTS_M.index(float(_csv.data["obstacle_height_m"][_ri]))
                _ai = _angles.index(int(round(float(_csv.data["oap_deg"][_ri]))))
                _g_obs[_hi, _bi, _ai] = float(_csv.data["gain_2hop_vs_none_pct_at_D1"][_ri])
                _peak_drop[_hi, _bi, _ai] = float(_csv.data["peak_outage_drop_pp"][_ri])

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for _bi, _b in enumerate(_beams):
        (_line,) = _ax1.plot(_angles, _g_obs[0, _bi], marker="o", markersize=3.5, label=f"{_b} deg (0.3 m)")
        _ax1.plot(_angles, _g_obs[1, _bi], linestyle="--", color=_line.get_color(), alpha=0.75, label=f"{_b} deg (0.6 m)")
        _ax2.plot(_angles, _peak_drop[0, _bi], marker="s", markersize=3.5, color=_line.get_color(), label=f"{_b} deg (0.3 m)")

    _ax1.set_xlabel("OAP half-angle (deg)")
    _ax1.set_ylabel("Obstacle energy gain G_obs at D1 (%)")
    _ax1.set_title("NPJ Fig. 14: Two-Hop Gain Around Partition (solid 0.3 m, dashed 0.6 m)")
    _ax1.grid(True, alpha=0.3)
    _ax1.legend(fontsize=7.5, ncol=2)

    _ax2.set_xlabel("OAP half-angle (deg)")
    _ax2.set_ylabel("Peak outage reduction (pp)")
    _ax2.set_title("Peak Outage Drop (0.3 m partition)")
    _ax2.grid(True, alpha=0.3)
    _ax2.legend(fontsize=8)
    _fig.tight_layout()

    mo.vstack([mo.md("## 2. NPJ Fig. 14 — Line-of-Sight Obstacle Study"), _fig])
    return


@app.cell
def _(ATMEGA328P_STUDY, beam_selector, mo, plt, read_twin_csv, ref_dir, two_hop_res):
    # Section 3: Legacy G_MH(xi) curves at pin D2
    _sel_beam = int(beam_selector.value)
    _angles = ATMEGA328P_STUDY.oap_angles_deg
    _beams = ATMEGA328P_STUDY.etx_beams_deg
    _bi = _beams.index(_sel_beam)

    _fig, _ax = plt.subplots(figsize=(8.0, 4.2))
    if two_hop_res is not None:
        _xi = two_hop_res.relay_gain.xi_grid
        for _deg in (10, 15, 20, 30, 40, 60):
            _ai = _angles.index(_deg)
            _ax.plot(_xi, two_hop_res.relay_gain.g_mh[_bi, _ai], label=f"{_deg} deg OAP")
    else:
        _csv = read_twin_csv(ref_dir / f"relay-gain-{_sel_beam}deg.csv")
        _xi = _csv.data["xi"]
        for _deg in (10, 15, 20, 30, 40, 60):
            _ax.plot(_xi, _csv.data[f"energy_improvement_{_deg}deg"], label=f"{_deg} deg OAP")

    _ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    _ax.set_xlabel("Relay position xi = d(PSN, ERN) / D")
    _ax.set_ylabel("G_MH(xi) = E_acc(2-hop) / E_acc(1-hop)")
    _ax.set_title(f"Two-Hop vs Single-Hop Energy Improvement G_MH(xi) ({_sel_beam} deg ETX)")
    _ax.grid(True, alpha=0.3)
    _ax.legend(ncol=3, fontsize=8)
    _fig.tight_layout()
    mo.vstack([mo.md(f"## 3. Relay Energy Gain G_MH(xi) ({_sel_beam} deg ETX)"), _fig])
    return


@app.cell
def _(ATMEGA328P_STUDY, OBSTACLE_HEIGHTS_M, beam_selector, is_full, mo, np, read_twin_csv, ref_dir, two_hop_res):
    # Section 4: Parity panel & known issues
    _sel_beam = int(beam_selector.value)
    _angles = ATMEGA328P_STUDY.oap_angles_deg
    _beams = ATMEGA328P_STUDY.etx_beams_deg
    _bi = _beams.index(_sel_beam)

    if is_full and two_hop_res is not None:
        _rr = two_hop_res.reach_ratio
        _obs = two_hop_res.obstacle
        _rg = two_hop_res.relay_gain

        _csv_rr = read_twin_csv(ref_dir / f"relay-reach-ratio-{_sel_beam}deg.csv")
        _d2_ref = np.stack([_csv_rr.data[f"D2_m_{_d}deg"] for _d in _angles])
        _rho_ref = np.stack([_csv_rr.data[f"reach_ratio_{_d}deg"] for _d in _angles])
        _d2_err = float(np.max(np.abs(_rr.d2[_bi] - _d2_ref)))
        _rho_err = float(np.max(np.abs(_rr.rho[_bi] - _rho_ref)))

        _csv_rg = read_twin_csv(ref_dir / f"relay-gain-{_sel_beam}deg.csv")
        _gmh_ref = np.stack([_csv_rg.data[f"energy_improvement_{_d}deg"] for _d in _angles])
        _gmh_err = float(np.max(np.abs(_rg.g_mh[_bi] - _gmh_ref)))

        _csv_s = read_twin_csv(ref_dir / f"obstacle-summary-{_sel_beam}deg.csv")
        _gobs_diffs = []
        for _ri in range(_csv_s.n_rows):
            _hi = OBSTACLE_HEIGHTS_M.index(float(_csv_s.data["obstacle_height_m"][_ri]))
            _ai = _angles.index(int(round(float(_csv_s.data["oap_deg"][_ri]))))
            _rv = float(_csv_s.data["gain_2hop_vs_none_pct_at_D1"][_ri])
            _sv = float(_obs.g_obs_at_d1_pct[_hi, _bi, _ai])
            if np.isfinite(_rv) and np.isfinite(_sv):
                _gobs_diffs.append(abs(_sv - _rv))
        _gobs_err = max(_gobs_diffs) if _gobs_diffs else 0.0

        _md = mo.md(
            f"## 4. Parity Panel ({_sel_beam} deg ETX)\n\n"
            "| Metric | Max Abs Error | Tolerance | Verdict |\n"
            "|---|---|---|---|\n"
            f"| D2(xi) (`relay-reach-ratio`) | {_d2_err*1e3:.3f} mm | 2.0 mm | {'PASS' if _d2_err <= 0.002 else 'FAIL'} |\n"
            f"| rho(xi) (`relay-reach-ratio`) | {_rho_err:.5f} | 0.002 | {'PASS' if _rho_err <= 0.002 else 'FAIL'} |\n"
            f"| G_obs at D1 (`obstacle-summary`) | {_gobs_err:.4f} pp | 0.05 pp | {'PASS' if _gobs_err <= 0.05 else 'FAIL'} |\n"
            f"| G_MH(xi) (`relay-gain`) | {_gmh_err:.5f} | 0.001 | {'PASS' if _gmh_err <= 1e-3 else 'FAIL'} |\n"
        )
    else:
        _md = mo.md(
            "## 4. Parity Panel\n\n"
            "Switch to **Full** mode to evaluate the full simulated Phase 2 grid against all 25 reference CSVs."
        )

    _notes = mo.md(
        """
        ### Known Issues (Section 10.4)
        - **Relay-gain pin vs. rho:** `relay-gain` pins `D2` to `max(D2(0.5..0.8))`, whereas narrow OAPs peak at `xi = 0.1` (e.g., 5 deg ETX / 10 deg OAP: pin 0.2494 m vs. true max 0.2675 m).
        - **Obstacle `xi*` grid edge:** At `D = D1`, `xi* = 0.3` in 105 of 110 cells (edge of `{0.3, 0.5, 0.7}`), and `xi*` is chosen by lowest outage rather than highest `G_obs`.
        - **`E_acc` saturation:** Over 168 h, `E_acc` saturates near the SSN's own load (~102 J), capping `G_obs`.
        - **Fig. 13(a) M2x discrepancy:** Paper prints `0.993` at 15 deg OAP, `xi = 0.1`, while its generating code and `atmega-paper-numbers.md` give `0.9948` / `0.995`.
        """
    )
    mo.vstack([_md, _notes])
    return


if __name__ == "__main__":
    app.run()
