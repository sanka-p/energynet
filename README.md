# EnergyNet (`energynet`)

Python simulation library and interactive [marimo](https://marimo.io/) notebooks for indoor optical energy networking (DE-LIoT / ETX) on the ATmega328P hardware profile, covering single-hop links, two-hop relay/obstacle links, PoC hardware validation, and network-level multi-hop routing.

---

## Installation

Requires Python >= 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
cd energynet-python
uv sync
```

---

## Running the Marimo Server

All interactive notebooks live in `nbs/`:

| Notebook | Scope |
|---|---|
| `nbs/single-hop.py` | Single-hop optical energy transfer (Figs. 10-12, reach `D0`/`D1`, `G_D`, `G_E`, 4 h `V_Cap` traces, parity panel) |
| `nbs/two-hop.py` | Two-hop relay reach ratio `rho(xi)` (Fig. 13), obstacle study `G_obs` (Fig. 14), relay gain `G_MH`, parity panel |
| `nbs/network.py` | Network-level multi-hop routing across Office, Storage, and Corridor deployments (Figs. 15-18, Table 5, 36-cell parity panel) |

### 1. Read-Only App Server (`marimo run`)

Serve all notebooks in `nbs/` as an interactive app gallery:

```bash
uv run marimo run nbs/
```

Or launch a single notebook as a read-only web app:

```bash
uv run marimo run nbs/single-hop.py
uv run marimo run nbs/two-hop.py
uv run marimo run nbs/network.py
```

Add `--include-code` if you want viewers to be able to inspect the notebook code in the browser.

### 2. Interactive Editor Server (`marimo edit`)

Start the marimo notebook server in edit mode across `nbs/` (or open one notebook directly):

```bash
uv run marimo edit nbs/
# or a specific notebook:
uv run marimo edit nbs/single-hop.py
```

### 3. Remote / Headless Server Options

To bind to all network interfaces on a custom port without opening a local browser (for example on a remote VM or container):

```bash
# Read-only app server
uv run marimo run nbs/ --host 0.0.0.0 --port 2718 --headless

# Edit server (token authentication is enabled by default)
uv run marimo edit nbs/ --host 0.0.0.0 --port 2718 --headless --token-password "your-secret"
```

Useful flags:
- `--host <addr>` — interface to bind (default `127.0.0.1`; use `0.0.0.0` for remote access).
- `-p, --port <int>` — port to listen on.
- `--headless` — do not auto-open a browser window.
- `--watch` — reload automatically when notebook files change on disk.
- `--base-url /prefix` — mount behind a reverse proxy subpath.

### 4. Headless Script Execution & Validation

Each notebook can also be checked or executed headlessly as a plain Python script:

```bash
uv run marimo check nbs/single-hop.py nbs/two-hop.py nbs/network.py
uv run python nbs/single-hop.py
```

---

## Configuration & Tests

- Hardware, node, timing, and study presets are defined in YAML files under `src/energynet/config/` (`mcu-profiles/`, `node-models/`, `timing/`, `studies/`).
- Full validation results and benchmarks are recorded in `DOCS/VALIDATION.md`.

```bash
# Default fast test suite
uv run pytest -q

# Full slow parity and paper-number verification suite (uses .cache/ once populated)
uv run pytest -q -m slow -n auto
```

---

## Citation

If you use this library or its notebooks in your research, please cite:

```bibtex
@misc{perera_2026_23156189,
  author       = {Perera, Malalgodage Amila Nilantha and
                  Sivasthigan, Santhirarajah and
                  Peeris, Sanka and
                  Sivalingam, Narthana and
                  Godaliyadda, Roshan and
                  Herath, Vijitha and
                  Katz, Marcos},
  title        = {Harvested Energy as a Network Resource in
                   Experimentally Grounded Multi-Hop Optical
                   Networking for PV-Based ZE-IoT
                  },
  month        = oct,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.23156189},
  url          = {https://doi.org/10.5281/zenodo.23156189},
}
```
