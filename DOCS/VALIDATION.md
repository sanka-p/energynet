# Validation Report — `energynet` (ATmega328P Single-Hop, Two-Hop, Network-Level & PoC)

**Scope:** ATmega328P power profile only (standby 0.78 mW, uplink 7.77 mW, internode 7.56 mW, deep sleep 0.10 mW, P_ETX = 17.48 mW). Link-level NPJ studies (Phases 1 and 2, Sec. 5.1) use PSN @ 800 lx, OAP 10,500 lm (2.0 m drop), ETX LED flux 2.39 lm, and SSN face factor 1.0. PoC validation uses lux-specified nodes (2 PSNs @ 1000 lx, 1 SSN @ 150 lx with face factor 0.394, point ETX at 15 cm / 15 deg). Network-level multi-hop routing (Phase 3, Sec. 5.2) ports the `feature/deployment_nrf` runners verbatim with ATmega328P hardware (`NODE_HW=atmega328p`, ETX 7.5 lm, 5 deg narrow / 45 deg wide, constant 12 uA excess leakage). The nRF52840 profile and its reference outputs are out of scope.

---

## 1. JS Reference Oracle Harness (`oracle/`, All Phases)

Headless Node.js v24 drivers (`oracle/linklevel.mjs`, `oracle/network.mjs`) executed the original JavaScript engines without modifying `archive/Energy-Net-sivasthigan` to produce committed golden JSON fixtures under `tests/data/oracle/`. Pytest never invokes Node.

| Fixture | Cases | Checks | Tolerance | Status |
|---|---|---|---|---|
| `linklevel_single_hop.json` | 10 | Policies A/B/C, fixed & derived timing, near-UVLO lockout, burst across interval wrap | `rel 1e-9` on summaries & V_Cap traces | **PASS (10/10)** |
| `linklevel_two_hop.json` | 6 | Two-hop `xi = 0.5 / 0.9`, obstacle `h = 0.3 / 0.6 m` (including fully shaded SSN), Policy C, fixed timing | `rel 1e-9` on PSN/ERN/SSN summaries & V_Cap traces | **PASS (6/6)** |
| `network_rng_vectors.json` | 6 seeds x 16 draws | Bit-exact `mulberry32` PRNG parity (`test_network_rng.py`) | exact float equality | **PASS (6/6)** |
| `network_traces.json` | 6 | 4 h traces across Office N12 (no-ETX, DG-A, EA0.4-A, wide DG-A), Storage N12 EA0.4-C, Corridor N24 DG-B | `rel 1e-9` on V_Cap & summaries; identical routing events & lockout/armed states | **PASS (6/6)** |

---

## 2. Phase 1: Single-Hop Parity & NPJ Section 5.1.1 (Figs. 10-12)

### 2.1 Parity Against ATmega328P Reference CSVs (13 Files)

Reference ground truth: 13 single-hop CSVs copied from `archive/Energy-Net-sivasthigan/atmega328p/results/` into `tests/data/reference/atmega328p/`.

| Reference CSV(s) | Grid Size | Max Abs Error | Max Rel / RMS Error | NaN Mismatches | Tolerance | Status |
|---|---|---|---|---|---|---|
| `harvest-vs-d.csv` | 11 OAP x 200 D | 0.000500 J | 1.0e-5 (for >= 0.01 J) | 0 | rel 1e-4 | **PASS** |
| `etx-vs-d.csv` | 5 beams x 11 OAP x 200 D | 0.000500 J | 5.0e-2 (only at 0.01 J edge; half-ULP rounding) | 0 | rel 5e-3 or abs 0.01 J | **PASS** |
| `etx-used-vs-d.csv` | 5 beams x 11 OAP x 200 D | 0.0050 pp | - | 0 | abs 0.5 pp | **PASS** |
| `gain-vs-d-{5,10,15,20,30}deg.csv` | 5 beams x 11 OAP x 200 D | 0.000050 | - | 0 | abs 1e-3 | **PASS** |
| Reach footers (`D0`, Policies A/B/C) | 220 footers | 0.000 mm | 220 / 220 exact to 3 dp | 0 | abs 2 mm, exact status | **PASS** |
| `vcap-4h-{5,10,15,20,30}deg.csv` | 5 beams x 11 OAP x 3600 pts | 0.0500 mV | RMS 0.0291 mV | 0 | RMS 5 mV, max 20 mV | **PASS** |

Every single discrepancy above is strictly equal to half the last printed decimal place of the reference CSVs (0.0005 for 3 dp, 0.005 for 2 dp, 0.00005 for 4 dp), confirming bit-faithful parity with `digital-twin/src/etxPolicySim.js`.

### 2.2 Autonomous Range Gain `G_D` (%) — Best of Policies A/B/C (Fig. 12)

Format: `model_full_precision (paper / atmega-paper-numbers.md)`. Tolerance: +/- 0.3 pp.

| OAP \ ETX | 5 deg | 10 deg | 15 deg | 20 deg | 30 deg | Status |
|---|---|---|---|---|---|---|
| 10 deg | 13.54 (13.7) | 7.52 (7.5) | 4.01 (4.1) | 2.51 (2.5) | 1.50 (1.7) | **PASS** |
| 15 deg | 8.21 (8.2) | 2.83 (2.8) | 1.41 (1.4) | 0.85 (0.9) | 0.28 (0.2) | **PASS** |
| 20 deg | 4.87 (4.8) | 1.50 (1.4) | 0.75 (0.8) | 0.37 (0.3) | 0.19 (0.2) | **PASS** |
| 25 deg | 2.87 (2.8) | 0.82 (0.8) | 0.27 (0.2) | 0.14 (0.1) | 0.00 (0.0) | **PASS** |
| 30 deg | 1.93 (2.0) | 0.54 (0.5) | 0.21 (0.2) | 0.11 (0.1) | 0.11 (0.1) | **PASS** |
| 35 deg | 1.33 (1.3) | 0.35 (-) | 0.18 (-) | 0.09 (-) | 0.00 (-) | **PASS** |
| 40 deg | 0.99 (0.9) | 0.23 (0.2) | 0.15 (0.1) | 0.08 (0.1) | 0.00 (0.0) | **PASS** |
| 45 deg | 0.74 (0.7) | 0.20 (-) | 0.07 (-) | 0.00 (-) | 0.00 (-) | **PASS** |
| 50 deg | 0.66 (0.6) | 0.18 (-) | 0.06 (-) | 0.06 (-) | 0.00 (-) | **PASS** |
| 55 deg | 0.54 (0.5) | 0.16 (-) | 0.05 (-) | 0.05 (-) | 0.00 (-) | **PASS** |
| 60 deg | 0.38 (0.4) | 0.10 (0.1) | 0.05 (0.0) | 0.05 (0.0) | 0.00 (0.0) | **PASS** |

*Note on the 0.16 pp difference at 10 deg OAP / 5 deg ETX:* `atmega-paper-numbers.md` computes `G_D` from the 3-dp rounded CSV reach footers (`100 * (0.274 - 0.241) / 0.241 = 13.69% -> 13.7%`), whereas our `ReachTable` uses the unrounded bisection outputs (`0.2738 m` and `0.2412 m`, giving `13.54%`). Both our rounded footers and the CSV footers are identical (`0.274` and `0.241` m).

### 2.3 Headline Reaches & Fig. 10-11 Readouts

| Metric | Paper Value | Model Value | Tolerance | Status |
|---|---|---|---|---|
| 10 deg OAP, 5 deg ETX: `D0 -> D1A` | 0.241 -> 0.274 m | 0.241 -> 0.274 m | +/- 2 mm | **PASS** |
| 30 deg OAP, 5 deg ETX: `D0 -> D1A` | 1.127 -> 1.149 m | 1.127 -> 1.149 m | +/- 2 mm | **PASS** |
| 60 deg OAP, 5 deg ETX: `D0 -> D1A` | 2.514 -> 2.524 m | 2.514 -> 2.524 m | +/- 2 mm | **PASS** |
| Fig. 11: 10 deg OAP `G_E` at D = 0.249 m | ~1.35 | 1.3506 | +/- 5% | **PASS** |
| Fig. 10(b): 5 deg ETX peak near D = 0.05 m | ~9.3 J | 9.305 J | +/- 5% | **PASS** |
| Fig. 10(a): Wide-OAP harvest near D = 0.05 m | 255-270 J | 255.8-271.4 J (35-60 deg) | +/- 5% | **PASS** |

---

## 3. PoC Paper Validation (Perera et al., OSN 61 (2026) 100868)

All tests live in `tests/test_poc_validation.py`.

| ID | Source | Experiment | Paper Value | Model Value | Tolerance | Status |
|---|---|---|---|---|---|---|
| P1 | Sec. 4.3.1 | LEH3 module output @ 1000 lx | 0.9 mW | 0.8795 mW | 5% | **PASS** |
| P2 | Fig. 14b | ETX point lux (15 cm, 15 deg, 2.39 lm) | +355 lx | 354.92 lx | +/- 1 lx | **PASS** |
| P3 | Fig. 9a | ATmega328P profile + P_ETX | 0.78 / 7.77 / 7.56 / 0.10 / 17.48 mW | exact | 0.05 mW | **PASS** |
| P4a | Fig. 9c | Duty `r(N)` with `t_Sense = 9.53 s` | `r(6)=0.1812`, `r(1)~0.86`, `r(7)~0.045`, `r(8)=0`, `N_max=7` | `0.1807`, `0.8612`, `0.0446`, `0.0`, `7` | 1e-3 @ N=6; 0.01 else | **PASS** |
| P4b | Eq. 5 | Literal Eq. 5 (`t_DataNetRec = 40 s`) | 0.1722 (differs from Fig. 9c) | 0.1722 | exact | **PASS** |
| P5 | Fig. 13a, Table 4, NPJ Table 3 | No-ETX SSN first outage | ~8 h measured; 7.64 h NPJ sim | 7.42 h | [7.0, 9.0] h & +/- 0.5 h of 7.64 | **PASS** |
| P5b | Fig. 13a | Hourly SSN `V_Cap` (0..8 h, no ETX) | 4.4, 4.2, 4.2, 4.0, 3.8, 3.7, 3.6, 3.4, 3.2 V | 4.49, 4.31, 4.13, 3.95, 3.78, 3.62, 3.45, 3.29, 3.31 V | +/- 0.2 V / h | **PASS** |
| P5c | NPJ Table 3 | Successful SSN TXs before outage | 8 | 8 | exact | **PASS** |
| P6 | Figs. 13b, 14a, Table 4, NPJ Table 3 | SSN survival with ETX (2 PSNs, derived) | > 48 h; NPJ sim > 500 h | 0.0 s outage @ 48 h, 64 h, 500 h | exact | **PASS** |
| P6b | Fig. 14b, Table 4, NPJ Table 3 | Average SSN illuminance with ETX | 225 lx (+50%) | 223.15 lx (+48.77%) | +/- 5% & +50 +/- 5 pp | **PASS** |
| P6c | Fig. 14a | `V_Cap` with ETX stability (20-60 h) | ~3.5 V @ 20 h, min ~3.4 V, stable | V(20h)=3.679 V, min=3.315 V, V(35h)=3.472 V, V(60h)=3.359 V, diff=0.112 V | V(20h) in [3.3,3.8]; min in [3.3,3.6]; diff <= 0.15 V | **PASS** |
| P7 | Diagnostic | Same as P6 but **fixed** 40 s / 450 s (N=6) | (regression lock: does not sustain) | first outage 16.00 h (11.23% outage over 48 h) | fails 48 h | **PASS** |
| P8a | Fig. 10a | 3.3 -> 4.0 V recharge energy window | 1.022 J ("1000 mJ") | 1.022 J | exact | **PASS** |
| P8b | Fig. 10a/b | Qualitative ETX recharge improvement | shorter recharge; % falls with lux | 18.88% (150 lx) > 8.11% (250 lx) > 5.19% (350 lx) > 0 | qualitative | **PASS** |
| P8c | Fig. 10b | Absolute net EH rates (VL / +ETX) | VL: 78/165/320 uW; ETX: 89/177/325 uW (12.8%, 6.7%) | VL: 54.98/131.23/210.12 uW; ETX: 65.36/141.87/221.02 uW (+10.38/+10.64/+10.91 uW) | strict xfail | **XFAIL** |
| P8c-proof | Fig. 10b | Harvester curvature ratio infeasibility | measured ratio = 1.782 | model ratio = 1.038 (< 1.6 < 1.782) | ratio < 1.6 < 1.78 | **PASS** |
| P9 | Fig. 11 | Linear K-PSN extrapolation (K=1..5) | 150 lx: 6.4..32.0%; 250 lx: 3.35..16.75% | exact linear scaling | 0.05 pp | **PASS** |

### Out-of-Scope PoC Measurements (Not Simulable)

The following PoC paper measurements involve RF/optical packet communication, optical spectra, or firmware-specific measurement overhead outside the energy-networking simulator scope: Fig. 9(b) FDR, Fig. 10(c) optical spectra, and Fig. 9(a) "PV check" / "Storage check" / "Temperature check" auxiliary bars.

---

## 4. Investigation of PoC Discrepancies & Quirk-Flag Sensitivity

### 4.1 PoC Discrepancies (No Framework Bug)

1. **Fig. 9(c) duty cycle (0.1812 vs. Eq. 5's 0.1722):** Eq. 5 subtracts `t_DataNetRec = 40 s` (`0.1722`), while plotted Fig. 9(c) subtracts `t_Sense = 9.53 s` (`0.1807`, matching 0.1812 within 5e-4).
2. **Fig. 10(b) net EH rates — P8c `xfail` proof:** The measured curvature ratio `(320 - 165) / (165 - 78) = 1.782` is physically unattainable by any LEH3/PMIC model (ours gives `1.038`; even quadratic boost efficiency tops out at `1.59`).
3. **Fixed vs. derived timing (P7):** Fixed 40 s / 450 s timing fails to sustain the PoC SSN (first outage at 16.00 h), whereas derived timing sustains it through 500 h and reproduces Fig. 14(b)'s +50% illuminance gain.
4. **NPJ Table 3 simulated lifetime (7.64 h) vs. model (7.42 h):** NPJ Table 3 came from the separate network-level codebase; 0.22 h is well within tolerance.

### 4.2 Quirk-Flag Sensitivity (`TwinQuirks`)

| Configuration | `D1A` (10 / 30 / 60 deg OAP, 5 deg ETX) | PoC 48 h Outage | PoC 48 h `avg_illum_eff` |
|---|---|---|---|
| Default (`burst_carryover=True, bill_locked_donor=True`) | 0.274 / 1.149 / 2.524 m | 0.0 s | 223.15 lx |
| `burst_carryover=False, bill_locked_donor=True` | 0.274 / 1.149 / 2.524 m | 0.0 s | 223.15 lx |
| `burst_carryover=True, bill_locked_donor=False` | 0.274 / 1.149 / 2.524 m | 0.0 s | 223.15 lx |
| Corrected (`burst_carryover=False, bill_locked_donor=False`) | 0.274 / 1.149 / 2.524 m | 0.0 s | 223.15 lx |

Neither digital-twin quirk alters any published single-hop ATmega328P reach or PoC headline figure.

---

## 5. Phase 2: Two-Hop Relay Position & Obstacle Study (Sec. 5.1.2-5.1.3, Figs. 13-14)

### 5.1 Parity Against ATmega328P Reference CSVs (25 Files)

Reference ground truth: 25 Phase-2 CSVs (`relay-reach-ratio-*`, `obstacle-0p3m-*`, `obstacle-0p6m-*`, `obstacle-summary-*`, `relay-gain-*` across 5/10/15/20/30 deg ETX) copied into `tests/data/reference/atmega328p/`.

| Reference CSV Set | Grid Size | Max Abs Error | Max Rel Error | Exact / NaN Match | Tolerance | Status |
|---|---|---|---|---|---|---|
| `relay-reach-ratio-{b}deg.csv` (`D1`, `D2(xi)`) | 5 beams x 11 OAP x 9 xi | **0.0495 mm** (half-ULP of 4 dp) | - | 100% to 4 dp | +/- 2 mm | **PASS** |
| `relay-reach-ratio-{b}deg.csv` (`rho`, `best_rho`) | 5 x 11 x 9 | **0.000049** (half-ULP of 4 dp) | - | 100% to 4 dp | +/- 0.002 | **PASS** |
| `obstacle-{0p3,0p6}m-{b}deg.csv` (`xi*`) | 2 h x 5 x 11 x 5 k | **0.0** | - | 550 / 550 exact | exact | **PASS** |
| `obstacle-{0p3,0p6}m-{b}deg.csv` (outage %) | 2 h x 5 x 11 x 5 k x 3 | **0.00050 pp** (half-ULP of 3 dp) | - | 100% to 3 dp | +/- 0.5 pp | **PASS** |
| `obstacle-{0p3,0p6}m-{b}deg.csv` (`eAcc_*_J`) | 2 h x 5 x 11 x 5 k x 3 | - | **4.12e-4** (half-ULP at small J) | 100% | rel 5e-3 | **PASS** |
| `obstacle-summary-{b}deg.csv` (`G_obs` at `D1`) | 2 h x 5 x 11 | **0.00050 pp** | - | **15 / 15 NaN exact** | +/- 0.05 pp | **PASS** |
| `relay-gain-{b}deg.csv` (pin `D2` & `G_MH`) | 5 x 11 x 100 xi | **0.0495 mm** / **0.000050** | - | 100% to 4 dp | +/- 2 mm / +/- 1e-3 | **PASS** |

Every single Phase-2 discrepancy is strictly bounded by half the last printed decimal place of the reference CSVs.

### 5.2 NPJ Paper Section 5.1.2-5.1.3 Numbers (`test_npj_two_hop_numbers.py`)

| ID | Preprint Claim | Expected | Model Value | Tolerance | Status |
|---|---|---|---|---|---|
| M1 | Fig. 13a: `rho`, 5 deg ETX, 10 deg OAP, `xi = 0.1 -> 0.9` | 0.978 -> 0.889 | 0.9779 -> 0.8896 | +/- 0.002 | **PASS** |
| M2 | Fig. 13a: 15 deg OAP, `xi = 0.9` | 0.932 | 0.9320 | +/- 0.002 | **PASS** |
| M2x | Fig. 13a: 15 deg OAP, `xi = 0.1` | paper prints 0.993; generating JS gives 0.9948 | **0.9948** | strict xfail | **XFAIL** |
| M3 | Fig. 13b: 30 deg ETX, every cell | `[0.995, 1.003]` | `[0.9951, 1.0028]` | as stated | **PASS** |
| M4 | Fig. 13c: max `rho` all beams; min `best_rho` | `<= 1.004`; `0.978` at (5 deg, 10 deg) | `max = 1.0038`; `min_best = 0.9779` | +/- 0.001 | **PASS** |
| M5 | Fig. 14: `G_obs`, 5 deg ETX, `h = 0.3 m`, OAP 10..60 deg | 3.2, 4.45, 4.4, 3.8, 3.15, 2.65, 2.25, 1.97, 1.78, 1.63, 1.55; max @ 15 deg | 3.226, 4.448, 4.388, 3.771, 3.144, 2.643, 2.243, 1.977, 1.781, 1.650, 1.560; max @ 15 deg | +/- 0.05 pp (55/60 deg: 1.650/1.560, inside tol) | **PASS** |
| M6 | Fig. 14: other beams `h = 0.3 m` max `G_obs` | 1.3 / 0.6 / 0.4 / 0.2 % (10/15/20/30 deg) | 1.328 / 0.618 / 0.361 / 0.171 % | 1 dp round | **PASS** |
| M7 | Fig. 14: `h = 0.6 m` | fully shaded (blank, outage ~ 98%) at 10-20 deg all beams; else `<= 1.7%` | 15/15 blank & outage ~ 98%; max elsewhere `1.694%` | as stated | **PASS** |
| M8 | Sec. 5.1.2 conclusion | relay never out-reaches feasible direct link (`rho_max - 1 <= 0.004`) | `rho_max - 1 = 0.0038` | as stated | **PASS** |

### 5.3 Phase 2 Known Issues (Ported As-Is for Parity, Sec. 10.4)

- **Quirks on both hops:** Burst carry-over and locked-donor billing (`TwinQuirks`) apply to both hop 1 and hop 2 in parity mode.
- **Relay-gain pin vs. `rho` inconsistency:** `relay-gain` pins `D2` to the max over `xi in {0.5, 0.6, 0.7, 0.8}` rather than the full `0.1..0.9` grid (for 5 deg ETX, 10 deg OAP: pin is `0.2494 m` vs. true max `0.2675 m` at `xi = 0.1`). Its degenerate-cell test compares `D2` against `D0` (not `D1`), and the JS comment states `0.01 m` while the code uses `0.002 m` (or `UPLIFT_PIN_EPS = 0.02 m` for stretch).
- **`xi*` sits on the grid edge:** At `D = D1`, `xi* = 0.3` in **105 / 110** obstacle cells, indicating the true unconstrained optimum likely lies below `0.3`.
- **Choice of `xi*`:** Selected by lowest two-hop outage (tie-broken by highest `E_acc`), not by `G_obs`.
- **`E_acc` saturation:** Accumulated SSN energy saturates near the SSN's 168 h load (~102 J), capping `G_obs`.

---

## 6. Phase 3: Network-Level Multi-Hop Routing (Sec. 5.2, Figs. 15-18, Table 5)

### 6.1 As-Run Parity Deviations vs. Preprint Text (Sec. 11.1)

The parity engine (`src/energynet/network/`) ports the `feature/deployment_nrf` runners verbatim, including every deviation between the preprint prose and the as-run code:

| Item | Preprint Text | As Run (Ported in Parity Mode) |
|---|---|---|
| `theta_crit` | 0.2, receiver-based | **0.1**; Policy C relaxes if **any** SSN in the network has `e_n <= 0.1` (`energy.js ssnCriticalNow`). In Office, `C == B` identically. |
| Relay feasibility `F_r` (Eq. 12) | ETX-feasible and reserve met | Relay not full (`vcap < 4.5 V`) and `role == "psn"` (`energy.js:368,381`). |
| Energy-aware `d_max` | Constant | Largest donor->target distance in the current routing round (`energy.js:349-358`). |
| Multi-hop paths | Explicit path `P`, hop count `H` | Emergent store-and-forward (`maxHops = 0`); no ERN role and no `H`. |
| Office geometry | ~10 x 8 m random | 4.8 x 2.2 x 3.6 m seeded chained 3D random growth (`run_office_param.mjs`). |
| Storage geometry | ~9 x 6 x 4 m clustered 3D | 8 x 4 x 3 m, 3 racks x 2 rows x 2 faces, seeds only jitter (`run_storage10.mjs` + `_storage_common.sh`). |
| Corridor geometry | ~15 x 4 m directional | 4 x 1 m `LINE2` wall-mounted layout, seeds only jitter (`run_corridor.mjs` + `_cor_common.sh`). |
| Lighting / OAP | Warm-white 3200 K | 3200 K unused; per-layout OAP calibration (Office: darkest node = 150 lx; Storage/Corridor: mean = 150 lx; 50 W cap), published CALMODE. |
| Binning `e_n` | Instantaneous state | **Time-averaged** over 48 h from mean `V^2` (`v_std^2 + v_mean^2`). |
| Node / ETX model | - | ATmega328P profile; SSN face 0.394, PSN 1.0; PV `K` scaled by `area/63.6` (Office 76 cm^2, Storage/Corridor 100 cm^2); ETX 7.5 lm, 5 deg narrow / 45 deg wide, aperture on 63.6 cm^2 basis; constant 12 uA excess leakage (`capLeakExp = 2`, no ageing); dynamic bursts up to 160 s x 6 per 3600 s interval; 16-point phase subsampling; arming at `startV = 4.0 V`. |

### 6.2 Parity Against `report_paper/` (All 36 ATmega328P Cells)

| Check | Scope | Result | Tolerance | Status |
|---|---|---|---|---|
| `mulberry32` PRNG (`test_network_rng.py`) | 6 seeds x 16 draws | Bit-exact match vs Node.js | exact | **PASS** |
| Seed-1 layouts, roles, illuminance (`test_network_layout.py`) | 3 deployments x 3 sizes (216 nodes) | 216 / 216 exact names, roles, integer lux | exact | **PASS** |
| Step-level JS oracle traces (`test_network_oracle.py`) | 6 cases x 4 h (7,200 steps each) | V_Cap `rel < 1e-9`; 100% identical routing events, lockout & armed states | `rel 1e-9` & exact routing | **PASS** |
| Scalar vs. vectorized batch engine (`test_network_oracle.py`) | Office & Storage, DG-A & EA0.4-C | `rel < 1e-12` across all metrics | `rel 1e-12` | **PASS** |
| Seed-1 per-node CSVs (`test_network_reference.py`) | All 36 cells x (12+24+36) = 2,592 rows | 100% exact to printed digits (`e_n`, `final_v`, `outage`, `etx_sent`, `etx_recv`, `aggressive_entries`) | exact printed digits | **PASS** |
| Pooled 20-seed histograms (`test_network_reference.py`) | All 36 cells x 3 sizes x 2 = **216 histograms** (103,680 node runs) | **216 / 216 exact integer matches (0 +-1 ULP flips)** | exact (or +-1 documented) | **PASS** |

### 6.3 NPJ Paper Section 5.2 Numbers (`test_npj_network_numbers.py`)

| Deployment | Metric | Paper / Audit Expected | Model Value | Tolerance | Status |
|---|---|---|---|---|---|
| Office | `R_OR` narrow DG/EA (N=12/24/36) | ~100% (DG-A N36 = 96.8%) | 100.0% all except DG-A N36 = 96.8% | +/- 0.5 pp | **PASS** |
| Office | `W1%` aggressive (N=12/24/36) | DG: 36.2 / 36.8 / 45.6; EA-0.4: 35.6 / 36.8 / 45.2 | DG: 36.2 / 36.8 / 45.6; EA-0.4: 35.6 / 36.8 / 45.2 | +/- 0.5 pp | **PASS** |
| Office | `W1%` fixed / criticality (N=12/24/36) | ~20-25% | 24.2 / 20.3 / 20.1% (and `C == B` exact) | [19.5, 25.5]% | **PASS** |
| Storage | No-ETX critical share (N=12/24/36) | 67-68% (~2/3) | 67.1 / 68.3 / 68.3% | [66.5, 68.8]% | **PASS** |
| Storage | N=12 DG-A: `R_OR`, `I_NC`, `W1%` | `R_OR` ~50.3%, `I_NC` > 100% (102.5%), `W1%` 30-40% | `R_OR` = 50.3%, `I_NC` = 102.5%, `W1%` = 32.4% (32.4-37.9%) | +/- 0.5 pp / bounds | **PASS** |
| Storage | N=24 DG: `R_OR` | ~43.3% | 43.3% (A, B), 42.7% (C) | +/- 0.5 pp | **PASS** |
| Corridor | `R_OR` N=12 & N=36 | N=12: 12-18%; N=36: 6.6-8.2% | N=12: 12.0-18.0%; N=36: 6.6-8.2% | bounds | **PASS** |
| Corridor | N=24 `R_OR` (A / C) & `I_NC` | `R_OR`: 30.7 / 30.2%; `I_NC`: 155.7% exact / 156.7% script | `R_OR`: 30.7 / 30.2%; `I_NC`: 155.7% exact / 156.7% script | +/- 0.5 pp | **PASS** |
| Corridor | `W1%` narrow (all policies/sizes) | <= 15.5% (A at N=24 is 15.3%) | max = 15.3% (DG-A / EA-A N=24) | <= 15.5% | **PASS** |

### 6.4 Phase 3 Known Issues (Sec. 11.4)

- **Deviations from preprint text:** Every row of Section 6.1 above is ported faithfully in parity mode.
- **Corridor `EA == DG`:** With a 0.40 m ETX range on a 0.40 m node pitch (`SPAN = 2.0 m / 5`), the feasible candidate set per donor has about one node, so `EA-0.8` is byte-identical to `DG` and `EA-0.4` produces identical pooled bin counts to `DG`.
- **Relay energy / `eta_E2E` in `networkSummary`:** The JS `networkSummary` reports relay energy and `eta_E2E` as 0 under greedy routing because greedy routing ignores the hand-flagged `etxRelay` bit.
- **Report/config hygiene in the branch:** Some `report_paper/` folders carry mismatched HTML prose (storage), corridor config metadata omissions, or missing `ROUTING`/`POLICY` fields in JSON.
- **Seed archival:** Only seed 1 is stored per node in `report_paper/`; seeds 2-20 survive only as pooled bin counts.
- **Branch figure scripts:** The preprint's ATmega network-level figures were never generated in the branch; only the nRF Method-1 plotting script (`network_level_energy.py`) is committed, which computes `P_NC` by summing 1-dp rounded bin percentages (yielding Corridor N=24 `I_NC = 156.7%` vs. the exact-count `155.7%`). Our `DistributionMetrics` reports both.

---

## 7. Measured Performance Benchmarks

| Phase / Workload | Scale | Measured Runtime | Plan Target |
|---|---|---|---|
| Phase 1: Single 48 h sweep (11 OAP x 200 D x ETX on/off) | 4,400 lanes x 86,400 steps | **23.3 s** | < ~60 s |
| Phase 1: Full ATmega328P `run_all` (uncached -> cached) | 5 beams x 11 OAP x 200 D + 176 reach @ 168 h + 55 traces | **6m 37s -> < 0.2 s** | < ~10 min |
| Phase 2: Full `run_all_two_hop` (uncached -> cached) | 550 bisections @ 168 h + 3,575 obstacle @ 168 h + 5,555 relay-gain @ 48 h | **27m 28s*** -> **< 0.2 s** | < ~45 min |
| Phase 3: Full 36-cell ATmega328P network matrix (8 cores, uncached -> cached) | 36 cells x 3 sizes x 20 seeds x 48 h (103,680 node runs) | **10m 21s -> 0.40 s** | < ~1 h (JS ~20 min) |
| Headless quick-mode notebooks (`single-hop.py`, `two-hop.py`, `network.py`) | - | **~2 s each** (cached/CSV preview) | - |
| Default fast test suite (`uv run pytest -q`, all phases) | 86 passed, 1 xfailed (`P8c`), 11 slow deselected | **3m 35s** (single-process) | < ~2 min (single-hop was 1m 35s) |
| Full slow test suite (`uv run pytest -q -m slow -n auto`, cached) | 10 passed, 1 xfailed (`M2x`) | **1.31 s** | - |

*Phase 2 uncached runtime (27m 28s) was measured while running concurrently alongside the 8-core Phase 3 batch; uncontended `solve_reach_ratio` alone is ~9.8 min.
