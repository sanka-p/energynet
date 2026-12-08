# PLAN — `energynet` Python library: single-hop, two-hop and network-level experiments, PoC validation

> Implementation plan for another agent. Paths are relative to `/home/sanka/projects/energynet/`
> unless they start with `src/`, `tests/`, `nbs/`, `DOCS/` (relative to `energynet-python/`).
> Planning-session scratch checks referenced in Section 6 were run outside the repo; re-confirm with the real engine.

---

## 0. Context

**Why.** The DE-LIoT energy-networking results (an LED OAP lights PV-powered IoT nodes, and a bright
"PSN" donates energy to a dim "SSN" over an LED link called ETX) currently exist only as a JavaScript
digital twin (`archive/Energy-Net-sivasthigan/digital-twin/src/`) plus exported CSVs. We want:

1. A tested, reusable Python simulation library `energynet` (under `energynet-python/src/energynet`).
2. The **single-hop experiments** of the NPJ paper (`archive/Energy-Net-sivasthigan/NPJ_wireless_tech__fin_.pdf`, Section 5.1.1,
   Figs. 10–12) re-implemented and verified in a marimo notebook `nbs/single-hop.py`.
3. A `tests/` suite that also **re-runs the experiments of the PoC paper**
   (`archive/Perera et al. - 2026 - Energy networking in Light-based IoT …pdf`, Optical Switching and
   Networking 61 (2026) 100868, cited as [9] in the NPJ draft). These tests expect the paper's values
   within stated tolerances.

**Note:** `NPJ_wireless_tech__fin___Preprint_.pdf` at the repo root is a **0-byte file**. Use
`archive/Energy-Net-sivasthigan/NPJ_wireless_tech__fin_.pdf`.

**Scope decision (user): ATmega328P only.** Implement only the ATmega328P PoC power profile and the
ATmega328P study configuration: PSN 800 lx, OAP 10 500 lm. That is the run behind the NPJ figures. The
nRF52840 profile, its 500 lx / 8000 lm configuration and the `nrf52840_results/` reference data are
**out of scope**. Do not port, test or plot them. Keep `PowerProfile` a dataclass so another profile can
be added later, but ship only the ATmega328P preset. Any nRF52840 mention below is context only.

**Style rule (user): never write or use the section sign character (U+00A7) anywhere in the new
library.** That covers `src/`, `tests/`, `nbs/`, `DOCS/`, code, comments, docstrings, plot labels,
test names, CSV/metadata output and `VALIDATION.md`. Write "Section 5.1.1" or "Sec. 5.1.1" instead,
including when quoting the JS sources, the export README or the papers, which use it heavily. An
automated test enforces this (see `tests/test_no_section_sign.py` in Section 4).

**Phases (user decision: all three are in scope, delivered in order).**

| Phase | What | Preprint | Source branch | Plan sections |
|---|---|---|---|---|
| 1 | Single-hop link level + PoC validation | Sec. 5.1.1, Figs. 10–12; PoC paper | `sanka` (working tree) | Sections 1–8 |
| 2 | Two-hop link level: relay position and obstacle | Sec. 5.1.2–5.1.3, Figs. 13–14 | `sanka` (working tree) | Section 10 |
| 3 | Network-level multi-hop routing | Sec. 5.2, Figs. 15–18, Table 5 | `feature/deployment_nrf` | Section 11 |

A JS reference harness (Section 9) serves all three phases. Section 12 lists what each phase is
expected to reproduce from the paper, and what it cannot.

**Intended outcome.**
- `uv run pytest` is green; slow full-grid parity tests run under `-m slow`.
- `uv run marimo edit nbs/single-hop.py` reproduces NPJ Figs. 10–12 and shows a parity table against
  the twin's exported CSVs.
- `DOCS/VALIDATION.md` records every paper value, our value, the tolerance, and pass / xfail with the reason.
- Phase 2 adds `nbs/two-hop.py` (Figs. 13–14) and Phase 3 adds `nbs/network.py` (Figs. 15–18, Table 5).

---

## 1. Sources of truth (read these first)

### 1.1 Three different physics models exist; only one produced the paper's results

| Model | Where | Used for the paper? |
|---|---|---|
| A. Authors' MATLAB reference | `archive/Energy-Net-sivasthigan/matlab_simulation/Generalized_sim.m (1).txt` | No. Linear PV, η = 0.9, 7.5 lm / 48 mW LED, 1 s step. Don't port. |
| B. Live 3D twin | `digital-twin/src/cycle.js`, `energy.js`, `world.js` | No. Linear PV, η = 0.8, flat 2 µA leakage. Don't port. |
| **C. Link-level policy-study engine** | **`digital-twin/src/etxPolicySim.js`** (+ `physics.js`, `cycle.js:integrateCapacitor`, `store.js`, `metrics.js`, `multiHopGeometry.js`, `researchMultiHop.js`) | **Yes. Port this one, line-faithfully.** |

`digital-twin/` here means `archive/Energy-Net-sivasthigan/digital-twin/`.

### 1.2 The written spec is outdated; the JS is authoritative

`archive/Energy-Net-sivasthigan/scripts/export/README.md` (984 lines) is an excellent line-by-line
walkthrough of model C with Python snippets. **Read it in full.** Its configuration is stale, however.
Where it disagrees with the current JS, **the JS wins**:

| Item | README says | Current JS (use this) | JS location |
|---|---|---|---|
| OAP power | fixed 12 W | `ledPowerW = 12 * flux_lm / 11185`; ATmega328P run: **10 500 lm** (JS default 8000 lm is the out-of-scope nRF run) | `multiHopGeometry.js:37-64`, `researchMultiHop.js:931-943` |
| PSN placement | 800 lx | ATmega328P: **800 lx** (JS `PLACEMENT_PSN_LX=[500]` is the nRF run; the ATmega export overrides it) | `researchMultiHop.js:311-313, 938-942` |
| Power profile | nRF52840 | **ATmega328P** (`POWER_PROFILES.atmega328p`) | `etxPolicySim.js:63-73` |
| SSN face factor | 0.394 | **1.0** (0.394 is the PoC value; see Section 6) | `etxPolicySim.js:96-112` |
| D grid / reach bracket | 0.05→4.0 m | **0.05→5.0 m**, 200 points; bisection on [0.05, 5.0], ε = 2 mm | `researchMultiHop.js` `PLACEMENT_*` (~297-445) |
| θ_crit | mixed | take from the ATmega CSV footers (0.2 in the current exports, 0.15 in older ones) | CSV `# key,value` lines |
| ETX flux / power | 2.39 lm / 17.48 mW | same | `etxPolicySim.js:113-120, 403` |

Before coding, the implementer must reread these JS sections. Line numbers are approximate, so re-grep.

| File | Sections |
|---|---|
| `physics.js` | `lambertianOrder` 20, `CAL` 27-37, `illuminanceAt` 39-56, `etxLuxAt` 84-118, `pvModuleW`/`pvPowerAtLux`/`ehEfficiency`/`harvestPower` 130-154, `leakagePower`/`excessLeakDecay` 167-183, `receiverApertureM2` 224, `updateLockout` 231 |
| `cycle.js` | `integrateCapacitor` 193-224 |
| `store.js` | `NODE_MODEL_DS` 74-106, `ETX_CONFIG_DEFAULTS` 133-160, `MODEL` 165-169, `NODE_DEFAULTS` 171+, `energySoC`/`voltageAtEnergyState` 218-231, `dutyCycle` 233-244 |
| `etxPolicySim.js` | `POWER_PROFILES` 63-86, constants 95-120, `buildChain` 154-200, `reserveVoltage`/derived timing/`admissionDecision` ~176-335, **`runPolicyStudy` 337-809**, **`findMaxSurvivableD` ~850-1021**, `sweepSingleHopL` ~1015+ |
| `metrics.js` | `energyGain` 54-69, `MetricsRecorder.record` + `summaryFor` ~100-351. **Series sampling matters:** the "settled" reach test uses the recorded series. |
| `multiHopGeometry.js` | `makeOap`, `nodeAt`, `bisectOffset`, `solveOffsetForIllum` 36-114 |
| `researchMultiHop.js` | `PLACEMENT_*` / `CSV_*` constants 297-583; `paperFileJobs` 770-943; `ensurePlacementOptima` ~802; `ensurePlacementInterval` ~835; `sectionSourceCsvSet` ~1362-1474; `placementSweepCsvSet` ~1531-1667; `placementIntervalTraceCsv` ~1674-1704 |
| `csvExport.js` | `buildCsv` (file format) |

### 1.3 Reference outputs (ground truth for parity)

Produced by model C. All are **simulation exports, not hardware measurements**.

- **The only reference set:** `archive/Energy-Net-sivasthigan/atmega328p/results/atmega328p__*.csv`.
  - ATmega328P profile, PSN 800 lx, OAP 10 500 lm, face 1.0, `p_etx_mw,17.48`.
  - The NPJ figures were made from this run; see `archive/Energy-Net-sivasthigan/atmega328p/atmega-paper-numbers.md`
    and `paper-rewrite-suggestions.md`.
  - Read the footer of each file for θ_crit and the other settings.
- **Not used (out of scope):** `nrf52840_results/` (nRF52840, 500 lx / 8000 lm).
- **Single-hop files (prefix `atmega328p__`):**

  | File | Columns |
  |---|---|
  | `harvest-vs-d.csv` | `D_m, harvest_J_{10..60}deg` |
  | `etx-vs-d.csv` | `D_m, etx_J_{oap}oap_{beam}beam`: 55 columns, beam-major |
  | `etx-used-vs-d.csv` | `D_m, etx_used_pct_{oap}oap_{beam}beam` |
  | `gain-vs-d-{5,10,15,20,30}deg.csv` | `D_m, energy_gain_{oap}deg`, plus `# key,value` lines `optimal_D_m_policy{A,B,C}_{oap}deg` and `baseline_max_D_m_{oap}deg` |
  | `vcap-4h-{beam}deg.csv` | `t_h, vcap_V_{oap}deg_at_{D1}m` |
- **Ignore:** `scripts/data`, `scripts/export/two-hop`, `scripts/DE_LIoT_ALL_OAP_ALL_ETX_beams`,
  `DE_LIoT_Multihop_Summary`. These are older configurations (800 lx / 0.394 / 17.5 mW footers).
- **CSV format:**
  - an optional first `# title` line;
  - `# prose` lines;
  - `# key,value` metadata, either above the header or after a blank line at the end;
  - then the header and the rows;
  - an empty cell means undefined (NaN), never 0.

---

## 2. The model to implement (summary; port the exact code from the JS)

### 2.1 Optics

- **Lambertian order:** `m(Φ½) = clamp(ln 0.5 / ln cos Φ½, 0.1, 200)`; if cos ≤ 0, m = 0.1.
- **Calibration:** `CAL = 1000 / ((12·(m(55)+1))/(2π)/2.0²) ≈ 932.10`.
- **Geometry:** OAP at y = 2.8 m, node plane at y = 0.8 m, OAP pointing down, PV facing up.
- **OAP illuminance:** `E(r) = CAL·P·(m+1)/(2π)·cos^(m+1)φ/d²`, where `P = 12·flux/11185` and `cosφ = 2.0/d`.
- **PSN placement:** bisection on r ∈ [0, 20] to within **1 lx** (60 iterations). If the target exceeds the
  on-axis illuminance, return r = 0 with `converged=False`.
- **ETX lux:** Φ = 2.39 lm, receiver aperture A = 3·face·(76/3) cm².
  - Aperture-averaged form (used by the study): `Ē = Φ(1−cos^(m+1)θ)/A`, with `cosθ = d/√(d²+a²)` and `a = √(A/π)`.
  - Point form: `Φ(m+1)/(2π·max(0.01, d²))`.

### 2.2 PV and PMIC

- **Module output:** `P_mod = 0.52605·E^1.0744 µW`.
- **Node output:** `P_PV = 3·face·0.9·P_mod`.
- **Harvest-path efficiency:** `η = 0.863·P_µW/(P_µW+20)`.
- **Harvested power:** `h(E, face) = η·P_PV`.
- **ETX increment:** ETX light is added to ambient light before harvesting:
  `P_rx = h(E_amb + E_etx) − h(E_amb)`.

### 2.3 Storage

- **Capacitor:** C = 0.4 F, window 4.5 / 3.2 V.
- **Normalised energy:** `e_n = (V²−Vmin²)/(Vmax²−Vmin²)`.
- **Step:** forward Euler in energy, clamped to [0, E_max]. The clipped excess accumulates as `eWasted`.
- **Leakage:** `P_leak = V·[1e-6(V/5)² + 12e-6·δ(t)(V/4.5)² + 0.96e-6]`,
  where δ = 1 for t ≤ 60 h and `exp(−(t−60)/74)` after. Age t is measured from the start of the run.
- **Under-voltage lockout (UVLO):** lock at V ≤ Vmin; unlock at V ≥ Vmin + 0.2. While locked the load is 0
  and the time counts as outage.

### 2.4 Timing and load

- **Steps:** STEP = 2 s, T_int = 3600 s. Phase A lasts 9.53 s and phase B runs to 49.53 s; ETX is allowed only after 49.53 s.
- **Load:**
  - 0 if locked;
  - in phase A, standby + uplink;
  - while the node's own LED is lit, standby;
  - otherwise deep sleep.
- **Power profile (mW), ATmega328P only:** standby 0.78, uplink 7.77 (phase A, added to standby),
  internode 7.56 (defined but unused in single-hop), deep sleep 0.10.

- **ETX power:** P_ETX = 17.48 mW.

### 2.5 Derived burst timing (default) and policies A/B/C

Use the JS `derivedBurstS`, `derivedRecoveryS`, `fundedBurstAllowance`, `retryBurstS`,
`admissionDecision` (5 s probe), and `reserveVoltage` (A: Vmin; B: V(θ_res = 0.5); C: Vmin if the
receiver's e_n ≤ θ_crit, else V(θ_res)).
- Budgets are refilled at each interval wrap.
- `nextReadyT` is absolute time.
- `leakagePower` inside these helpers uses the node's current `leakAgeH`. The README's snippets omit this; follow the JS.

**Fixed timing** (`timingMode="fixed"`): N × (C = 40 s, D = 450 s) after phase B. It is needed for the PoC diagnostics (Section 6).

### 2.6 Metrics

- **Energy terms:**
  - `E_harv = ∫P_in dt` (before the clamp);
  - `E_etx = ∫P_rx dt`;
  - `E_util = max(0, E_harv − E_wasted)`;
  - **`E_acc = E_util + E_etx`**.
- **Gain:**
  - `G_E = E_acc(ETX)/E_acc(noETX)`;
  - blank where the baseline is under 1 % of the sweep's maximum baseline.
- **ETX used:**
  - `etx_used_pct = 100·(E_acc^ETX − E_acc^noETX)/E_etx`;
  - blank if E_etx < 0.1 J.
- **Reach D_aut:**
  - bisection over [0.05, 5.0] m, ε = 2 mm, `maxIter = min(30, ceil(log2((hi−lo)/ε))+2)`, 168 h runs;
  - a probe "survives" if outage = 0 **and** it is settled: mean V of the last quarter of the
    recorded series ≥ mean of the third quarter − 5 mV (verify the window definition in JS);
  - returns `"none"` if it dies at d_min, and `">=X"` if it is still alive at d_max.
- **Series sampling:** `seriesDt = max(5, total/1400)`, or an override such as 4 s for the V_Cap trace.
  Replicate exactly *when* samples are taken (see `MetricsRecorder.record`).
- **Range gain:** `G_D = 100·(max(D1A, D1B, D1C) − D0)/D0`.

### 2.7 JS quirks to reproduce (behind flags, default ON for CSV parity)

1. **Burst carry-over across interval wrap.** `hop1Open` is not refreshed during phases A/B, so a burst lit
   at the wrap keeps transmitting up to 49.53 s past `endT` (`etxPolicySim.js` ~535-632).
2. **A donor that locks out mid-burst is still billed P_ETX** (~667).

Expose them as `TwinQuirks(burst_carryover=True, bill_locked_donor=True)`. Setting them to False gives the "corrected" model. Record in `DOCS/VALIDATION.md` whether turning them off changes any published number.

---

## 3. Package layout (`energynet-python/`)

```
energynet-python/
├── pyproject.toml          # add [build-system] (uv_build) + src layout, deps, pytest config
├── DOCS/PLAN.md            # this file
├── DOCS/VALIDATION.md      # generated/maintained by implementer: paper vs model table
├── src/energynet/
│   ├── __init__.py         # public API re-exports
│   ├── params.py           # frozen dataclasses: NodeModel (NODE_MODEL_DS), PowerProfile,
│   │                       #   StudyConfig (profile, psn_lux, oap_flux_lm, ssn_face, etx_lumen,
│   │                       #   p_etx_w, step_s, hours, policy, theta_res, theta_crit, timing_mode,
│   │                       #   quirks); presets ATMEGA328P_STUDY (800 lx, 10 500 lm), POC_PROTOTYPE
│   │                       #   — ATmega328P profile only
│   ├── optics.py           # lambertian_order, CAL, oap_led_power_w, illuminance_at,
│   │                       #   solve_offset_for_illum, etx_lux_at, receiver_aperture_m2
│   ├── harvest.py          # pv_module_w, pv_power_at_lux, eh_efficiency, harvest_power (numpy-vectorised)
│   ├── storage.py          # energy_soc, voltage_at_energy_state, leakage_power, integrate_capacitor, lockout
│   ├── timing.py           # derived burst/recovery/allowance, reserve_voltage, admission;
│   │                       #   PoC closed forms: Eq.2/5 duty_cycle (two variants, Section 6), Eq.6 t_energy_net,
│   │                       #   Eq.7 t_energy_net_rec
│   ├── scalar.py           # REFERENCE engine: pure-Python, line-by-line port of runPolicyStudy
│   │                       #   (single lane, readable, slow) — the oracle for the vector engine
│   ├── engine.py           # VECTOR engine: same algorithm over a batch of independent "lanes"
│   │                       #   (numpy arrays, masks instead of branches). Lane = one run
│   │                       #   (D, OAP angle, beam, policy, etx on/off). Supports K donors -> 1 SSN
│   │                       #   (K=1 single-hop; K=2 PoC), donors concurrent or serialized.
│   │                       #   Phase 2 adds the two-hop chain (PSN -> ERN -> SSN) and obstacle (Section 10).
│   ├── metrics.py          # RunSummary dataclass (per lane arrays), e_acc, energy_gain, etx_used_pct,
│   │                       #   gain mask, settled test, outage stats, first_outage_t, series
│   ├── reach.py            # find_max_survivable_d: lane-parallel bisection (each lane its own lo/hi,
│   │                       #   identical probe sequence to JS), returns value + status (none/>=/converged)
│   ├── io.py               # read_twin_csv / write_twin_csv (title, notes, metadata above+below, NaN
│   │                       #   blanks); npz result cache keyed by config hash
│   └── experiments/
│       ├── __init__.py
│       ├── single_hop.py   # harvest_vs_d, etx_vs_d, etx_used_vs_d, gain_vs_d (+ reach solves
│       │                   #   A/B/C/D0), range_gain_table (G_D), vcap_trace, run_all(config)
│       ├── poc.py          # PoC scenarios & experiments (Section 6)
│       └── two_hop.py      # Phase 2: reach ratio rho(xi), obstacle G_obs, relay gain G_MH (Section 10)
│   └── network/            # Phase 3: SEPARATE network-level engine, ported from feature/deployment_nrf
│       ├── __init__.py     #   (its node physics differ from the link-level engine; Section 11)
│       ├── rng.py          # mulberry32, bit-exact with the JS
│       ├── physics.py      # branch variants: point-capped ETX lux, constant excess leakage, ...
│       ├── deployments.py  # office / storage / corridor builders, published OAP calibration
│       ├── routing.py      # greedyRoute (DG, EA alpha), etxFloorV, ssnCriticalNow, arming
│       ├── engine.py       # stepSimulation + computeEtxPairs, vectorised over seeds x {noETX, ETX}
│       └── metrics.py      # time-averaged e_n, bins, R_OR, P_NC, I_NC, W1, W1%
├── nbs/single-hop.py       # marimo notebook (Section 5)
├── nbs/two-hop.py          # Phase 2 notebook (Section 10)
├── nbs/network.py          # Phase 3 notebook (Section 11)
├── oracle/                 # JS reference harness (Section 9): *.mjs drivers + README; never imported
└── tests/                  # Sections 4, 6, 10, 11
```

**Dependencies.**
- Install with `uv add matplotlib`, `uv add --dev pytest pytest-xdist`, and **no numba**. The `numpy>=2.5.4` pin rules out numba.
- Add a `[build-system]` section (`uv_build`) so `import energynet` works from `nbs/` and `tests/`.
- Remove the empty `libs/` directory only if the user agrees; otherwise leave it.

### 3.1 Engine design notes

- **The engine is lux-driven.** Geometry is resolved *before* simulation into per-lane constants:
  donor ambient lux, SSN ambient lux, ETX lux per donor (fixed, since distances are static), face
  factors and profile powers. The same engine therefore runs the canonical OAP geometry (NPJ) and the
  lux-specified PoC set-ups.
- **Step loop.** A Python `for` over time steps, with each step doing numpy operations across all lanes.
  Branches in `runPolicyStudy` (`tryOpen`, phase, lockout, load) become boolean masks and `np.where`.
  Keep the operation order identical to the JS.
- **Performance targets** (document actual numbers in `VALIDATION.md`):

  | Job | Lanes | Steps | Target |
  |---|---|---|---|
  | One 48 h sweep, all 11 OAP × 200 D × ETX on/off | 4400 | 86 400 | under ~60 s |
  | Reach solves, all beams × 11 OAP × {A, B, C, noETX} | 220 | 13 bisection iterations × 302 400 (168 h at 2 s) | under ~20 min |

  The reach solves run all lanes in one batch.
- **Fallback if too slow:** profile first. Hoist constants, precompute `h(E_amb)` per lane, and use
  in-place ops. Do not change the bisection probe sequence, because reach values must match to 3 dp.
- **Cache** full-grid results as `.npz` under `energynet-python/.cache/` (git-ignored), keyed by
  `StudyConfig` hash plus package version.

---

## 4. Tests — NPJ single-hop verification (`tests/`)

Copy the ATmega328P reference CSVs listed in Section 1.3 into `tests/data/reference/atmega328p/` (single-hop
files only, `atmega328p__` prefix stripped). The tests then don't depend
on `archive/`. Register the pytest marker `slow`. The default run must finish in about 2 min.

| File | What it checks | Tolerance |
|---|---|---|
| `test_optics.py` | README Section 11 self-checks: `CAL≈932.10`, `m(5°)≈181.81`, `m` table (README Section 2); `receiver_aperture_m2(0.394)=29.944 cm²`; r_PSN with **11185 lm (12 W)** at 800 lx: 0.759 m (10°), 0.469 m (60°) plus the README Section 1 table; r_PSN at 10 500 lm/800 lx (ATmega run): 10° 0.751, 15° 0.963, 20° 1.093, 30° 1.147, 45° 0.886, 60° 0.293; ETX lux table README Section 6 (5° beam at 0.1 m: 6954 point → 798 averaged on 29.94 cm²) | 0.01 abs for constants; 2 mm for r (the bisection tolerance is 1 lx); 1 lx for lux |
| `test_harvest.py` | `P_mod(1000)=879.48 µW`; README Section 3 table (800 lx f=1 → 1.595 mW; 200/100/50 lx at f=0.394 → 128/54.3/21.1 µW); harvest 50/100/200/500/800 lx at f=1 → 67.7/157/347/956/1595 µW | 0.5 % rel |
| `test_storage.py` | E_max 4.050 J, E_min 2.048 J; `voltage_at_energy_state(0.5)=3.904`; leakage @4.5 V 62.0 µW fresh / 20.5 µW at 168 h; @3.2 V 23.8 µW; clamp/eWasted bookkeeping; UVLO hysteresis | 0.1 µW / 1 mV |
| `test_timing.py` | README Section 7 worked example, re-derived by hand for the ATmega328P profile at 800 lx (the README's numbers t_burst≈125 s, T_rec≈1312 s, N_funded≈2.74 are for nRF and only a sanity reference); policy admission truth table | 1 % |
| `test_io.py` | round-trip of twin CSVs; metadata above + below; blanks → NaN | exact |
| `test_no_section_sign.py` | Walk `src/`, `tests/`, `nbs/`, `DOCS/` and `pyproject.toml` (skip `.cache/`, `.venv/`, `__marimo__/`, binary files); fail listing file:line for any occurrence of U+00A7. Build the character as `chr(0xA7)` so the test file itself contains no section sign | zero occurrences |
| `test_engine_equivalence.py` | `engine` vs `scalar` on ~12 random lanes (ATmega328P profile; PoC lux-specified lanes too; policies A/B/C, ETX on/off, fixed and derived timing, quirks on/off): every summary field and the series | rel 1e-9 (same float ops) |
| `test_single_hop_reference.py` (fast) | ATmega328P, 5° beam, OAP ∈ {10°, 30°, 60°}, 12 D points from the CSV grid: harvest, etx, etx_used, gain; reach D0 and D1A for the 10° OAP only (0.241 / 0.274 m) | see below |
| `test_single_hop_reference.py::slow` | full ATmega328P grids: 3 source CSVs, 5 gain CSVs incl. all `# key,value` reach footers, 5 vcap traces | see below |
| `test_npj_paper_numbers.py` (slow) | G_D table from `atmega-paper-numbers.md` (all 5 beams × the OAP angles listed there, e.g. 5° beam: 10° 13.7, 15° 8.2, 20° 4.8, 25° 2.8, 30° 2.0, 40° 0.9, 60° 0.4 %; NPJ Fig. 12 readouts for 35/45/50/55°: 1.3/0.7/0.6/0.5 %). The authoritative G_D is recomputed from the CSV reach footers.; D0/D1A (10° 0.241→0.274, 30° 1.127→1.149, 60° 2.514→2.524 m); NPJ Fig. 11 shape: G_E = 1 for D ≲ D0, rising after (10° OAP: ≈1.35 at 0.249 m); NPJ Fig. 10 readouts: harvest ≈255–270 J near D = 0 for every OAP, 5° ETX peak ≈9.3 J | reach ±2 mm (target exact to 3 dp); G_D ±0.3 pp; figure readouts ±5 % |

**Parity tolerances against reference CSVs:**

| Quantity | Tolerance |
|---|---|
| `harvest_J` | rel 1e-4. It is a closed form: P_in is constant, so it equals 48 h × h(E). |
| `etx_J` | rel 5e-3 or abs 0.01 J |
| `etx_used_pct` | abs 0.5 pp |
| `energy_gain` | abs 1e-3 where both are defined. The NaN masks must agree except within one grid point of the 1 % threshold. |
| Reach footers | abs 2 mm; values like `none` and `>=` must match exactly |
| `vcap` traces | RMS 5 mV, max 20 mV |

**Rule for failures:** if a parity test fails, fix the port; don't loosen the tolerance. The only
allowed exceptions are differences proven to come from floating-point order. Document those.

---

## 5. Notebook `nbs/single-hop.py` (marimo)

A marimo app with pure-function cells. The heavy work lives in `energynet.experiments.single_hop`, which uses the cache.

**Controls**
- No profile selector: the notebook is fixed to `ATMEGA328P_STUDY` (800 lx PSN, 10 500 lm OAP). Show
  the configuration in a header card.
- ETX beam selector.
- "quick / full" switch. Quick is 40 D points with no reach solves. Full is the 200-point grid with reach solves and is cached.
- `mo.ui.run_button` to recompute.

**Sections**
1. **Model self-checks.** The table of constants from Section 4, each with a ✓/✗ badge.
2. **Geometry.** The r_PSN table, and the SSN ambient lux against D for each OAP angle.
3. **NPJ Fig. 10(a).** SSN OAP-harvest against D, one curve per OAP angle.
4. **NPJ Fig. 10(b).** SSN ETX energy against D, one curve per beam, for a selectable OAP angle. Also the `etx_used_pct` panel.
5. **NPJ Fig. 11.** G_E against D for the 5° beam:
   - plot only D ≤ D1A;
   - dotted line at D0, dashed line at D1A, with the gap shaded;
   - a "+G_D %" label at each endpoint.
6. **NPJ Fig. 12.** G_D against OAP angle, one curve per beam, taking the maximum over policies A/B/C. Show the G_D table next to the `atmega-paper-numbers.md` values.
7. **V_Cap 4 h trace** at D1A for each OAP angle.
8. **Parity panel.**
   - Overlay sim and reference CSV curves.
   - Error table per file: max abs, max rel, NaN-mask mismatches, PASS/FAIL against the Section 4 tolerances.
   - Reach footer comparison.
9. **Notes.** Code vs paper differences (README Section 12) and the quirk flags.

**Checks:** `uv run marimo check nbs/single-hop.py` must be clean, and `uv run python nbs/single-hop.py` must run headless in quick mode.

---

## 6. PoC paper experiments, re-run as tests (`tests/test_poc_validation.py`)

### 6.1 PoC scenario: `experiments/poc.py`, preset `POC_PROTOTYPE`

**Configuration**
- Lux-specified nodes, with no OAP geometry.
- Two PSNs at **1000 lx**, face 1.0.
- One SSN at **150 lx**, face **0.394**. This factor was fitted to the PoC's shadowed SSN; see `store.js:81`, `etxPolicySim.js:102`.
- ATmega328P profile (Fig. 9a), P_ETX = 17.48 mW.
- ETX lux per donor at the SSN = point form at **0.15 m, 15° beam, 2.39 lm = 354.9 lx**. This is the PoC Fig. 14b calibration, `etxPolicySim.js:113-120`.
- Donors transmit concurrently, and their lux adds at the SSN.
- Timing: **derived** (PoC Algorithm 2: "transmit energy until low energy detected").
- All nodes start at 4.5 V, with leakage age 0.

**Findings from the planning investigation**

These came from an independent scratch re-implementation, so the implementer must re-confirm them with the real engine:

| Check | Paper | Model |
|---|---|---|
| No-ETX SSN first outage | ≈ 8 h (Fig. 13a, Table 4); NPJ Table 3 simulated 7.64 h | **7.42 h**. Hourly V: 4.32, 4.14, 3.96, 3.79, 3.63, 3.47, 3.31 |
| ETX on, derived timing: average SSN lux | 225 lx (+50 %) | **223.4 lx (+49 %)** |
| ETX on: survival | sustained > 48 h; NPJ sim > 500 h | **no outage through 500 h** |
| ETX on: V trajectory | Fig. 14a: ≈3.5 V at 20 h, min ≈3.4 V around 35 h, ≈3.45 V at 60 h | 3.72 V at 20 h, 3.485 V at 35 h, 3.39 V at 60 h, then recovers to 4.49 V once excess leakage decays |
| ETX on, **fixed** 40 s/450 s, N = 6 | SSN sustained | SSN dies at **10–16 h**, depending on point/aperture form and 0.15/0.20 m. Fixed timing does **not** reproduce the PoC network experiment. |

### 6.2 Tests (paper value → assertion)

| ID | PoC source | Experiment | Expected | Tolerance |
|---|---|---|---|---|
| P1 | Section 4.3.1 | LEH3 module output at 1000 lx | 0.9 mW (model 0.8795) | 5 % |
| P2 | Fig. 14b, `etxPolicySim.js:113` | ETX point lux, 15 cm, 15° LED, 2.39 lm | +355 lx | ±1 lx |
| P3 | Fig. 9a | ATmega profile constants (standby 0.78, uplink 7.77, internode 7.56, sleep 0.10, ETX 17.48 mW) | exact | 0.05 mW (figure-reading accuracy) |
| P4a | Fig. 9c | duty r(N) = 1 − (t_Sense + N(t_EN + t_ENR))/T_int, with Table 3 values (9.53, 40, 450, 3600) | r(6) = 0.1812 (model 0.1807); r(1) ≈ 0.86; r(7) ≈ 0.045; r(8) → 0 (clamped); N_max = 7 | 1e-3 at N = 6; 0.01 elsewhere |
| P4b | Eq. 5 as printed | literal Eq. 5 subtracts t_DataNetRec = 40 s | 0.1722 (≠ 0.1812, see Section 6.3) | exact; documents the paper's internal inconsistency |
| P5 | Fig. 13a, Table 4, NPJ Table 3 | SSN lifetime without ETX (N = 0) | ≈ 8 h measured; NPJ sim 7.64 h | first outage in [7.0, 9.0] h **and** within ±0.5 h of 7.64 |
| P5b | Fig. 13a | hourly SSN V_Cap, no ETX (read: 4.4, 4.2, 4.2, 4.0, 3.8, 3.7, 3.6, 3.4, 3.2 at 0…8 h) | trajectory | ±0.2 V per hour |
| P5c | NPJ Table 3 | successful SSN transmissions before outage | 8 | exact (count of phase-A executions while unlocked) |
| P6 | Fig. 13b, 14a, Table 4, NPJ Table 3 | SSN with ETX, 2 PSNs, derived timing | no outage over 48 h, 64 h **and** 500 h | exact |
| P6b | Fig. 14b, Table 4, NPJ Table 3 | average SSN illuminance with ETX | 225 lx; +50 % | ±5 % (213.8–236.3 lx); +50 ± 5 pp |
| P6c | Fig. 14a | V_Cap with ETX | ≈3.5 V at 20 h; minimum over 20–60 h ≈3.4 V; "stable after initial 20 h" | V(20 h) ∈ [3.3, 3.8]; min(20–60 h) ∈ [3.3, 3.6] and > 3.2; \|V(60 h) − V(35 h)\| ≤ 0.15 V |
| P7 | diagnostic | same as P6 but **fixed** 40 s/450 s timing | SSN does **not** survive 48 h | regression lock for finding Section 6.3-3; not a paper value |
| P8a | Fig. 10a | "1000 mJ" recharge window 3.3 → 4.0 V | ½C(4.0² − 3.3²) = 1.022 J | exact |
| P8b | Fig. 10a/b | qualitative ETX recharge effect (setup per Section 6.3-2) | ETX shortens recharge at 150, 250 and 350 lx; % improvement decreases monotonically with lux | qualitative |
| P8c | Fig. 10b | absolute net EH rates VL only 78 / 165 / 320 µW and with ETX 89 / 177 / 325 µW; improvements 12.8 % and 6.7 % | **`xfail(strict=True)`**: proven infeasible for any harvester model, Section 6.3-2 | — |
| P9 | Fig. 11 | linear K-PSN extrapolation from the 2-PSN result | 6.4 / 12.8 / 19.2 / 25.6 / 32.0 % at 150 lx; 3.35 / 6.7 / 10.05 / 13.4 / 16.75 % at 250 lx | 0.05 pp |
| — | Fig. 9b (FDR), Fig. 10c (spectrum), Fig. 9a "PV/storage/temperature check" bars | communication, spectral and firmware measurements | **not simulable**; list in `VALIDATION.md` as out of scope | — |

### 6.3 Investigation: are the PoC discrepancies caused by a framework error?

The user asked for this check. Conclusion: **no bug in model C explains them.** Each discrepancy traces
to a specific cause, and the implementer must document each in `DOCS/VALIDATION.md`.

1. **Fig. 9c duty cycle (0.1812).** The paper's Eqs. 2 and 4 imply Eq. 5, which subtracts t_DataNetRec = 40 s.
   That gives 0.1722, and the twin's `store.js:dutyCycle` implements Eq. 5 correctly. The plotted curve
   instead fits `1 − (t_Sense + N·490)/3600` with t_Sense = 9.53 s at every point: 0.997, 0.861, …,
   0.1807, 0.045. The printed 0.1812 matches to 5e-4. So the paper's figure and its Eq. 5 disagree, and
   the framework is right on both. The library provides `duty_cycle(N, ..., overhead="data_net_rec" | "sense")`.

2. **Fig. 10b EH rates (78 / 165 / 320 µW).** My first comparison was wrong: Fig. 10b's "EH rate" is
   1.022 J divided by the 3.3 → 4.0 V recharge time. It is a **net** capacitor charging rate, not gross
   harvest. Even so, the three points cannot be reproduced by **any** harvester model.
   - The measured curvature (rate(350) − rate(250)) / (rate(250) − rate(150)) = **1.78**.
   - The LEH3 power law with the PMIC curve gives 1.03.
   - Even a purely quadratic harvester (η ∝ P) only reaches **1.59**.
   - A constant load or a face factor shifts or scales the curve but cannot change this ratio.
   - So the nominal 150 / 250 / 350 lx labels cannot be the actual PV-face illuminances. This is a
     measurement-side inconsistency, so P8c is `xfail` with this proof.
   - A test `test_fig10b_curvature_infeasible` asserts model ratio < 1.6 < 1.78 to lock the argument in.
   - The absolute ETX increment (+11 µW at 150 lx, +12 µW at 250 lx, measured) is of the same order as the
     model's fixed-timing single-donor 20 cm increment (≈ 9 µW). Report it but don't assert it.

3. **Fixed vs derived timing.** The twin's `timingMode="fixed"` claims to reproduce the PoC
   bit-for-bit (`etxPolicySim.js:392-395`). It cannot sustain the PoC SSN (P7). Derived timing does
   (P6), and it matches PoC Algorithm 2 ("transmit energy until low energy detected") and Fig. 14b's
   long bursts. This is a **mislabelled mode in the twin, not a physics bug**. Record it.

4. **NPJ Table 3 lifetime 7.64 h vs model 7.42 h (measured ≈8 h).** The NPJ validation run came from
   the network-level (Section 5.2) code, which is not in this archive. The 0.22 h gap is inside tolerance.
   Note it.

5. **Twin quirks (Section 2.7)** and the **MATLAB model** charging PSNs the full `Pload` while its comments
   say sleep-only. Neither affects the PoC tests. List them.

**Rule:** never tune model parameters to make a PoC test pass. P8c (and M2x in Phase 2, Section 10.3) are the only planned `xfail`s. Any
other PoC test that fails must be investigated and either fixed in the port or written up in
`VALIDATION.md` with evidence, then raised with the user before marking it `xfail`.

---

## 7. Implementation order (each step ends green)

1. **pyproject.** Add build-system and src layout, add matplotlib and pytest, register the pytest
   marker. Create `src/energynet/__init__.py` and confirm `uv run python -c "import energynet"`.
2. **Pure-function modules.** `params.py`, `optics.py`, `harvest.py`, `storage.py`, `timing.py`, plus
   `test_optics`, `test_harvest`, `test_storage`, `test_timing`.
3. **I/O.** `io.py` and `test_io.py`. Copy the reference CSVs into `tests/data/reference/`.
4. **Scalar engine.** `scalar.py`, a line-faithful port of `runPolicyStudy` and the recorder. Validate
   single lanes directly against CSV rows: a few `gain-vs-d` points and one `vcap` trace.
5. **Vector engine.** `engine.py`, `metrics.py`, `test_engine_equivalence.py`.
6. **Reach and experiments.** `reach.py` and `experiments/single_hop.py`; the fast and then the slow
   ATmega328P reference tests.
7. **PoC.** `experiments/poc.py` and `test_poc_validation.py`.
8. **Notebook.** `nbs/single-hop.py`.
9. **Validation report.** `DOCS/VALIDATION.md`: per-test paper value / model value / tolerance /
   status / notes; runtime numbers; the quirk-flag sensitivity (Section 2.7).

---

## 8. Verification (end-to-end)

```bash
cd /home/sanka/projects/energynet/energynet-python
uv sync
uv run pytest -q                       # fast suite (< ~2 min), all green except P8c xfail
uv run pytest -q -m slow -n auto       # full ATmega328P single-hop parity + NPJ paper numbers
uv run marimo check nbs/single-hop.py
uv run python nbs/single-hop.py        # headless quick-mode run
uv run marimo edit nbs/single-hop.py   # visual check: Figs. 10–12 match NPJ figures; parity panel all PASS
```

Done means:
- every Section 4 parity tolerance is met for the ATmega328P reference set;
- the G_D tables match `atmega-paper-numbers.md`;
- PoC tests P1–P7, P8a/b and P9 pass, and P8c is xfail with its proof;
- `VALIDATION.md` is complete.
- `grep -rn $'\xc2\xa7' src tests nbs DOCS pyproject.toml` prints nothing, and `test_no_section_sign.py` passes.

---

## 9. JS reference harness (`oracle/`, all phases)

Node v24 is installed (`~/.nvm/versions/node/v24.19.0`). The original JS can therefore produce
golden outputs for any configuration, not only the exported CSVs. Use it to localise porting bugs
step by step instead of guessing from end results.

- **Never touch the user's archive checkout.** The `sanka` working tree has uncommitted changes that
  the ATmega results depend on. Never check out, stash, reset or `git worktree add` in
  `archive/Energy-Net-sivasthigan`.
- **Getting the sources:**
  - **Link-level (`sanka`, including uncommitted changes):** copy `digital-twin/src/` from the
    working tree into a scratch directory with `cp -r`. A copy is required because the ATmega switch
    exists only uncommitted.
  - **Network-level:** extract with
    `git -C archive/Energy-Net-sivasthigan archive feature/deployment_nrf digital-twin | tar -x -C <scratch>`.
    This reads the branch without changing the repo.
  - Run `npm ci` in the scratch copy if a module needs `node_modules`.
- **Drivers:**
  - `oracle/linklevel.mjs` imports the copied `etxPolicySim.js` headlessly. It runs `runPolicyStudy`
    / `findMaxSurvivableD` for a JSON list of configurations and writes JSON with the summaries plus
    an optional per-step trace (V, phase, lit flags, P_in, P_rx, P_tx per node).
  - `oracle/network.mjs` runs one network cell through the branch's own runners
    (`studies/hardware_matrix/run_cell.sh` semantics, `NODE_HW=atmega328p`). It can be limited to
    given seeds and hours, and can emit a per-step trace.
  - If a JS module touches the DOM on import, stub only what is needed in the driver. Never edit the
    copied JS. Record any stub in `oracle/README.md`.
- **Golden files:** committed under `tests/data/oracle/` as small JSON files: short runs (a few
  hours), a few lanes, and traces decimated where needed. Tests never run Node; regenerating goldens
  is a documented manual step (`oracle/README.md`).
- **Phase 1 use:** step-level comparison of `scalar.py` against the JS for about 10 configurations,
  covering policies A/B/C, fixed and derived timing, near-UVLO cases, and a burst that crosses an
  interval wrap.

---

## 10. Phase 2 — two-hop link level: relay position (Fig. 13) and obstacle (Fig. 14)

### 10.1 What the JS does (on `sanka`; line numbers are working tree / committed)

**`etxPolicySim.js`** (no uncommitted changes)
- **`buildChain` 154-195.** Places the ERN at `x = rPsn + xi*L` as a full node with role "psn",
  face 1.0, its own capacitor and its own ambient lux.
- **Obstacle (`buildChain` + `oapShaded`, 143-152).** A thin partition of height h stands at the
  relay position. The ERN sits on top of it (`y += h + 0.0365`, so h_e = h + 3.65 cm). ETX distances
  are therefore the 3D distances `d1 = sqrt((xi D)^2 + h_e^2)` and `d2 = sqrt(((1-xi) D)^2 + h_e^2)`
  (Eq. 11). Any node beyond the partition whose ray to the OAP passes below the partition top gets
  ambient lux 0 (no diffuse light).
- **Direct beam blocked by convention only.** `buildChain` does not block a single-hop link. The
  studies compare two-hop against the no-ETX baseline with the same partition and xi. Port this as-is.
- **`runPolicyStudy` two-hop logic:**
  - hops serialised (`tryOpen` refuses while the other hop is in flight; hop1 tried first);
  - ERN store-and-forward: the ERN banks hop-1 energy, and the previous interval's average intake
    `ernRxInW = ernRxJ/3600` is added to its surplus for allowance and recovery (469-477, 745-758);
  - hop flux at 681-689;
  - the burst carry-over and locked-donor quirks of Section 2.7 apply to both hops.
- **`sweepTwoHopFraction` ~1139** gives `gainAcc21` = G_MH.

**`researchMultiHop.js`**
- **Constants 4832-4839** [4790-4797]: `REACH_XI = 0.1..0.9` (step 0.1), `OBSTACLE_HEIGHTS_M = [0.3, 0.6]`,
  `OBSTACLE_D_FACTORS = [0.5, 0.75, 1, 1.25, 1.5]`, `OBSTACLE_XI = [0.3, 0.5, 0.7]`.
- **Reach ratio** (`reachRatioCellsFor` 4878, `reachRatioCsv` 4906):
  - D1 = single-hop policy-A reach;
  - D2(xi) = two-hop reach with the ERN at xi;
  - rho = D2/D1;
  - all with policy A, derived timing, 168 h, settled test (5 mV), bisection [0.05, 5.0], eps 2 mm.
- **Obstacle** (`obstacleCellsFor` 4951, `obstacleCsv` 4989, `obstacleSummaryCsv` 5049):
  - D = k·D1 (D1 from the unobstructed single-hop reach cache);
  - for each xi in {0.3, 0.5, 0.7}, run two-hop with the partition plus a no-ETX baseline with the same partition;
  - xi* = lowest two-hop outage, ties broken by highest E_acc;
  - also an unobstructed 1-hop reference;
  - G_obs = `100*(two.e/none.e - 1)` at k = 1, blank when none.e = 0 (fully shaded SSN).
- **Relay gain** (older metric, `solveUpliftCell` 2421, `upliftRelayCsv` 2533):
  - D2 pin = maximum two-hop reach over xi in {0.5, 0.6, 0.7, 0.8};
  - degenerate test `D2 - D0 < 0.02` gives stretch pins;
  - 100-point xi sweep, 48 h, at the pin.

**ATmega run settings** (working tree only): `initPaperExport` 928-944 — ATmega328P, PSN 800 lx,
OAP 10 500 lm, file prefix `atmega328p__`.

### 10.2 Implementation

1. **Generalise the engine.** Extend `scalar.py` and `engine.py` with `topology="two_hop"`: a third
   node per lane, two hop clocks, serialisation, ERN rx-in funding, and obstacle geometry/shading
   resolved into per-lane constants. Add each new lane type to `test_engine_equivalence.py`
   (single-hop lanes must stay bit-identical).
2. **`experiments/two_hop.py`:**
   - `reach_ratio(beam)`: rho(xi) table plus D1, best_xi, best_rho;
   - `obstacle(height, beam)`: the per-k rows with all columns of the JS CSV, and the summary;
   - `relay_gain(beam)`: G_MH(xi) with the JS pin logic.
3. **Extra outputs.** Also export D0 and the bisection status per rho cell. The JS drops them, which
   hides degenerate cells where ETX adds 1–4 mm of reach and rho ≈ 1 by construction.
4. **Performance.** Reach-ratio solves are 5 beams × 11 OAP × (1 + 9) = 550 bisections of 168 h. Run
   them as one lane-parallel bisection batch (target under ~45 min). Run the obstacle study (5 beams ×
   11 OAP × 2 heights × 5 k × 3 xi × 3 runs of 168 h) as batched lanes too. Cache both.

### 10.3 Reference data and tests

- **Reference data.** Copy into `tests/data/reference/atmega328p/` (prefix stripped), from
  `archive/Energy-Net-sivasthigan/atmega328p/results/atmega328p__*`:
  - `relay-reach-ratio-{5,10,15,20,30}deg.csv`
  - `obstacle-0p3m-{b}deg.csv`, `obstacle-0p6m-{b}deg.csv`
  - `obstacle-summary-{b}deg.csv`
  - `relay-gain-{b}deg.csv`

**Parity tests** (`test_two_hop_reference.py`; fast subset: 5° beam, 10° OAP, xi in {0.1, 0.5, 0.9}, h = 0.3 m at k = 1; everything else `slow`)

| Quantity | Tolerance |
|---|---|
| D2(xi), D1, footers | ±2 mm (target: exact to the printed digits) |
| rho | ±0.002 |
| Obstacle `eAcc_*_J` | rel 5e-3 |
| Outage % | ±0.5 pp |
| xi* | exact |
| G_obs | ±0.05 pp |
| G_MH | ±1e-3 |

**Paper tests** (`test_npj_two_hop_numbers.py`, slow)

| ID | Preprint | Expected | Tolerance |
|---|---|---|---|
| M1 | Fig. 13a: rho, 5° ETX, 10° OAP, xi 0.1 → 0.9 | 0.978 → 0.889 | ±0.002 |
| M2 | Fig. 13a: 15° OAP, xi = 0.9 | 0.932 | ±0.002 |
| M2x | Fig. 13a: 15° OAP, xi = 0.1 | paper 0.993; the code that made the paper's CSV gives 0.9948 | **`xfail(strict=True)`**: the paper value is not reproduced by its own generating code (`atmega-paper-numbers.md` also says 0.995) |
| M3 | Fig. 13b: 30° ETX, every cell | rho within [0.995, 1.003] | as stated |
| M4 | Fig. 13c: max over xi of rho, all beams | ≤ 1.004; smallest best-rho 0.978 at (5° ETX, 10° OAP) | ±0.001 |
| M5 | Fig. 14: G_obs, 5° ETX, h = 0.3 m, OAP 10..60° | 3.2, 4.45, 4.4, 3.8, 3.15, 2.65, 2.25, 1.97, 1.78, 1.63, 1.55; maximum at 15° | ±0.05 pp. The code gives 1.650 / 1.560 at 55° / 60°: inside tolerance, but note it |
| M6 | Fig. 14: other beams at h = 0.3 m | max G_obs ≈ 1.3 / 0.6 / 0.4 / 0.2 % (10° / 15° / 20° / 30° ETX) | compare after rounding to one decimal (the code gives 1.328 / 0.618 / 0.361 / 0.171) |
| M7 | Fig. 14: h = 0.6 m | SSN fully shaded (G_obs blank, outage ≈ 98 %) at 10–20° OAP for every beam; elsewhere G_obs ≤ 1.7 % | as stated |
| M8 | Sec. 5.1.2 conclusion | the relay never out-reaches a feasible direct link: rho_max − 1 ≤ 0.004, which is 1–4 bisection steps | as stated |

### 10.4 Known issues to document in `VALIDATION.md` (port as-is, do not fix in parity mode)

- The burst carry-over and locked-donor quirks (Section 2.7) affect both hops.
- **Relay-gain pin is inconsistent with rho.** The pin searches only xi in {0.5, …, 0.8}, while the
  best reach is at xi = 0.1 for narrow OAPs (5° ETX, 10° OAP: pin 0.2494 m vs true max D2 0.2675 m).
  The degenerate test compares D2 with D0, not D1, and its comment says 0.01 m where the code uses 0.002 m.
- **xi* sits on the grid edge.** At D1 it is 0.3 in 105 of 110 obstacle cells, so the optimum is
  probably below 0.3. Offer a finer-xi sensitivity run as an optional extra, never as parity.
- **Choice of xi*.** It is chosen by outage, not by G_obs.
- **E_acc saturation.** E_acc saturates near the SSN's own 168 h load (~102 J), which caps G_obs.

### 10.5 Notebook `nbs/two-hop.py`

- Fig. 13 (a) 5° ETX, (b) 30° ETX, (c) max over xi against OAP angle.
- Fig. 14 G_obs against OAP angle (solid 0.3 m, dashed 0.6 m) and peak outage drop.
- The G_MH curves.
- A parity panel, as in Section 5.

---

## 11. Phase 3 — network-level multi-hop routing (Sec. 5.2, Figs. 15–18, Table 5)

### 11.1 Port what was run, not what the paper says

The preprint's numbers were produced by the runners on `feature/deployment_nrf`, and they deviate
from the preprint's own text. The **parity mode** must port the runners exactly, including these
deviations:

| Item | Preprint text | As run (port this) |
|---|---|---|
| θ_crit | 0.2, receiver-based | **0.1**; Policy C triggers if **any** SSN in the network has e_n ≤ θ_crit (`energy.js` `ssnCriticalNow` 69-74). In the office C ≡ B (byte-identical JSON) |
| F_r (Eq. 12) | relay ETX-feasible and reserve met | relay not full: `vcap < needV` (4.5 V) (`energy.js` 381); relays must be PSNs (368) |
| EA d_max | constant | largest donor→target distance in the current round (349-358) |
| Paths | explicit P, hop count H | emergent store-and-forward; no ERN role, no H; `maxHops = 0` |
| Office | ~10×8 m random | 4.8 × 2.2 × 3.6 m, seeded chained random growth (`run_office_param.mjs` `build` 61-105) |
| Storage | ~9×6×4 m clustered 3D | 8 × 4 × 3 m, 3 racks × 2 rows × 2 faces, seeds only jitter (`run_storage10.mjs` + `_storage_common.sh`) |
| Corridor | ~15×4 m directional | 4 × 1 m LINE2 layout, seeds only jitter (`run_corridor.mjs` + `_cor_common.sh`) |
| Light | warm-white 3200 K | 3200 K unused; OAP power calibrated per layout (office: darkest node 150 lx; storage/corridor: average 150 lx; 50 W cap), "published" CALMODE |
| e_n for binning | state | **time-averaged** over 48 h from mean V² (`enOf`) |
| Node | — | ATmega328P profile; SSN face 0.394, PSN 1.0; PV K scaled by area/63.6; ETX 7.5 lm, beam 5° narrow / 45° wide, aperture on a 63.6 cm² basis; constant 12 µA excess leakage (no ageing); "dynamic" bursts up to 160 s × 6 per interval; arming at startV 4.0 V with floor per policy (`etxFloorV` 48-64) |

The JS sources to port (all read through `git show feature/deployment_nrf:<path>`):
- `digital-twin/src/`: `cycle.js` `stepSimulation` 167-333; `energy.js` `computeEtxPairs` 180-268,
  `greedyRoute` 302-407, `etxFloorV`, `ssnCriticalNow`, arming 200-202; `physics.js` (branch version);
  `comms.js` (roles, data relaying cost); `store.js` `ETX_CONFIG_DEFAULTS` 208-316 and
  `NODE_HW_PROFILES` 136-163; `metrics.js` 224-231 and 268-319; `experiment.js` `runScenario` 72-135.
- `digital-twin/studies/hardware_matrix/`: `run_office_param.mjs`, `run_storage10.mjs`,
  `run_corridor.mjs`, `_storage_common.sh`, `_cor_common.sh`, `run_cell.sh`, `hw_preload.mjs`,
  `csvgen.py`, `postprocess.py`, and `README.md`. The README states that these runners reproduced
  the published ATmega results bin-for-bin.
- `digital-twin/reports/report_paper_nrf52840_same_oap_30lx/network_level_plots_nrf_method1/network_level_energy.py`:
  the metric definitions (Eqs. 24–29).

**Optional "as-specified" mode (Phase 3b).** Only after parity is green, and only if the user asks:
- θ_crit = 0.2, receiver-based;
- F_r including the relay's reserve;
- explicit paths with H;
- larger rooms.

The paper under-specifies these layouts, so this would be a new study. Its results are expected to
differ, and it must never be used to claim reproduction.

### 11.2 Implementation (`src/energynet/network/`)

1. **`rng.py`.** `mulberry32(seed)`, bit-exact: emulate `Math.imul` and `>>>`/`|0` with 32-bit
   masking. Test against vectors printed by Node.
2. **`physics.py`.** The branch's variants:
   - point-form ETX lux capped at `lumen/aperture`, aperture on the 63.6 cm² basis;
   - constant excess leakage;
   - PV K scaled by area;
   - `vpvFromIllum` role rule.

   Reuse Phase-1 functions where the formulas are identical, and parametrise rather than fork.
3. **`deployments.py`.** The three `build(n, seed)` functions with the exact env values of the
   published cells, OAP calibration, and `roleMutate`.
4. **`routing.py` + `engine.py`.** A line-faithful scalar port first (one seed, one N, ETX on/off).
   Then vectorise: lanes are seeds × {noETX, ETX} and the node axis is N. Routing becomes per-lane
   N × N distance and mask matrices with argmin, keeping the JS tie-breaking order (first index wins
   — verify). Use `multiprocessing` across cells. Target: the 36 narrow-beam paper cells × 3 sizes ×
   20 seeds in under ~1 h on 8 cores (the JS takes ~20 min).
5. **`metrics.py`.**
   - `enOf` (time-averaged e_n), and `binCounts` over all nodes as `min(4, floor(e_n/0.2))`;
   - R_OR, P_NC, I_NC, W1, W1%;
   - both P_NC variants: exact `100 − P_C`, and the script's sum of one-decimal rounded bins (the
     paper's corridor N24 I_NC 156.7 % comes from the latter; the exact value is 155.7 %);
   - R_OR = NaN when P_C^NoETX = 0 (the script draws it as 0; report both).
6. **`experiments/network.py`.** `run_cell(deployment, N, routing, alpha, policy, beam, seeds=1..20)`,
   writing the same five file formats as `csvgen.py` (`pooled_bins.csv`, `seed1_per_node.csv`, the
   cell CSV, and JSON).

### 11.3 Reference data and tests

- **Reference data.** Extract `digital-twin/reports/report_paper/` (ATmega, 36 cells: {office,
  storage, corridor} × {narrow DG, narrow EA 0.4, narrow EA 0.8, wide DG} × {A, B, C}) from the branch
  with `git archive`. Copy `*_pooled_bins.csv`, `*_seed1_per_node.csv` and the cell CSVs into
  `tests/data/reference/network/`. `report_paper_nrf52840*` is out of scope (ATmega only).

**Tests**

| Test | Check | Tolerance |
|---|---|---|
| `test_network_rng.py` | mulberry32 sequences for several seeds | exact |
| `test_network_layout.py` | seed-1 node positions/roles/illuminance vs `seed1_per_node.csv` `illuminance_lx` + roles, all 3 deployments × 3 sizes | exact to printed digits |
| `test_network_oracle.py` | scalar engine vs JS step traces (`tests/data/oracle/`), 2–4 h, office N12 DG-A, storage N12 EA-C, corridor N24 DG-B | rel 1e-9 on V; identical routing decisions |
| `test_network_reference.py` (fast: office N12 DG-A seeds 1–2 vs `seed1_per_node.csv`; rest slow) | per-node `e_n_*`, `final_v_*`, `outage_*`, `etx_sent_J`, `etx_received_J` | to the printed digits |
| `test_network_reference.py` (slow) | pooled bin counts for every cell | **exact integer counts**; if V8 vs CPython `pow`/`exp` last-ulp differences flip a bin, allow ±1 count per bin and document each occurrence |
| `test_npj_network_numbers.py` (slow) | paper values, below | as stated |

**Paper values** (recomputed by the audit from the committed ATmega counts; these are the expected values)

| Deployment | Expected |
|---|---|
| Office | R_OR ≈ 100 % (DG-A N36 96.8 %). W1% aggressive: 36.2 / 36.8 / 45.6 (DG), 35.6 / 36.8 / 45.2 (EA). W1% fixed/criticality: ≈ 20–25 % |
| Storage | no-ETX critical share 67–68 % (≈ 2/3). N12: R_OR ≈ 50 % (50.3), I_NC > 100 % (102.5), W1% 30–40 %. N24 DG: R_OR ≈ 40 % (43.3) |
| Corridor | R_OR 10–15 % (N12 12–18 %, N36 6.6–8.2 %). N24: ≈ 30 % for A and C (30.7 / 30.2). I_NC > 150 % at N24 (155.7 exact / 156.7 script). W1% < 15 %; A at N24 is 15.3 %, so the assertion is "≤ 15.5 %" and the 15.3 is noted |

Use ±0.5 pp on the computed values, and the paper's own bounds as stated.

### 11.4 Known issues to document

- Every row of the deviation table in Section 11.1.
- EA ≈ DG in the corridor: with a 0.40 m range on a 0.4 m pitch the candidate set is about one node,
  so EA 0.8 is byte-identical to DG and EA 0.4 pooled bins are identical.
- `networkSummary` relay energy and η_E2E are reported as 0, because greedy routing ignores the
  hand-flagged `etxRelay`.
- Report and config hygiene issues: the storage HTML text, corridor config fields, and missing
  ROUTING/POLICY in some JSON.
- Only seed 1 is stored per node; seeds 2–20 survive only as pooled counts.
- The paper's network-level figures were never generated in the branch; only the nRF Method-1
  outputs are committed.

### 11.5 Notebook `nbs/network.py`

- Per deployment: energy-state distributions (no-ETX vs ETX), R_OR and I_NC bars, and W1% for
  N = 12/24/36 × routing × policy (Figs. 15–18 layout).
- Table 5.
- A parity panel against `report_paper`.

---

## 12. Will the paper's results be reproduced?

| Paper result | Expected outcome | Why |
|---|---|---|
| Single-hop, Figs. 10–12, G_D tables | **Yes**, to bisection precision | the ATmega CSVs come from the code being ported and match `atmega-paper-numbers.md` |
| Relay position, Fig. 13 | **Yes**, except one printed value | the code gives 0.995 where the paper prints 0.993 (15° OAP, xi = 0.1); every other checked value matches to 3 decimals |
| Obstacle, Fig. 14 | **Yes**, within ~0.02 pp | 55° and 60° print 1.63 / 1.55; the code gives 1.650 / 1.560 |
| Network level, Figs. 15–18, Table 5 | **Yes, if the as-run code is ported** (Section 11.1) | deterministic seeded PRNG; the branch reproduced the published counts bin-for-bin; the audit's recomputation matches the paper's statements |
| Network level, implemented "as the paper describes" | **No / unknown** | θ_crit, the Policy C trigger, F_r, paths and room sizes differ from what produced the numbers |
| PoC (OSN) experiments | Mostly; see Section 6 | Fig. 10b is infeasible for any harvester model; Fig. 9c differs from its own Eq. 5 |

The single-hop and two-hop CSVs were generated from **uncommitted** code on `sanka` (the ATmega
profile switch). Before relying on Phases 1–2 for publication, the user should commit those
`researchMultiHop.js` / `multiHopGeometry.js` changes and the untracked `atmega328p/` and `scripts/`
folders in the archive repo. This is the user's action; the implementer must not do it.

---

## 13. Overall order and done criteria

1. Phase 1: Sections 7 and 8, unchanged. Add the Phase-1 oracle goldens from Section 9 at step 4.
2. Phase 2: Section 10.2 steps 1–4, then the 10.3 tests, then the 10.5 notebook, then the
   `VALIDATION.md` rows.
3. Phase 3: Section 11.2 steps 1–6, then the 11.3 tests, then the 11.5 notebook, then the
   `VALIDATION.md` rows.

Each phase ends with `uv run pytest -q` green (planned xfails only: P8c and M2x), its slow suite green,
`marimo check` clean on its notebook, the no-section-sign test passing, and `VALIDATION.md` updated
with runtimes.
