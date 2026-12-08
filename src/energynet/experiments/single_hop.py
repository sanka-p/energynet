"""Single-hop NPJ paper experiments (Section 5.1.1, Figs. 10-12) with .npz caching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .. import __version__
from ..engine import BatchLaneSpec, run_batch
from ..harvest import harvest_power
from ..io import load_npz_cache, save_npz_cache
from ..metrics import energy_gain, etx_used_pct, gain_meaningful_mask
from ..optics import OffsetSolveResult, etx_lux_at, illuminance_at, receiver_aperture_m2, solve_offset_for_illum
from ..params import ATMEGA328P_STUDY, StudyConfig
from ..reach import ReachResult, find_max_survivable_d

VCAP_INTERVAL_COUNT: int = 4
VCAP_RUN_HOURS: float = 6.0
VCAP_DISCARD_S: float = 2.0 * 3600.0
VCAP_DT_S: float = 4.0


@dataclass(frozen=True)
class BeamSweepResult:
    """Single-hop 48 h sweep results for one ETX beam across OAP angles and D grid."""

    beam_deg: int
    oap_angles_deg: tuple[int, ...]
    d_grid: np.ndarray  # (n_d,)
    harvest_j: np.ndarray  # (n_oap, n_d)
    etx_j: np.ndarray  # (n_oap, n_d)
    e_acc_etx: np.ndarray  # (n_oap, n_d)
    e_acc_base: np.ndarray  # (n_oap, n_d)
    etx_used: np.ndarray  # (n_oap, n_d)
    gain: np.ndarray  # (n_oap, n_d), NaN where not meaningful
    gain_meaningful: np.ndarray  # (n_oap, n_d) bool


@dataclass(frozen=True)
class ReachTable:
    """Autonomous reach D0 / D1A / D1B / D1C and range gain G_D across beams and OAP angles."""

    beams_deg: tuple[int, ...]
    oap_angles_deg: tuple[int, ...]
    d0: np.ndarray  # (n_oap,)
    d0_status: tuple[str, ...]
    d1a: np.ndarray  # (n_beam, n_oap)
    d1a_status: tuple[tuple[str, ...], ...]
    d1b: np.ndarray  # (n_beam, n_oap)
    d1b_status: tuple[tuple[str, ...], ...]
    d1c: np.ndarray  # (n_beam, n_oap)
    d1c_status: tuple[tuple[str, ...], ...]
    g_d_pct: np.ndarray  # (n_beam, n_oap) = 100 * (max(D1A,D1B,D1C) - D0) / D0

    def format_reach(self, kind: str, oap_idx: int, beam_idx: int = 0) -> str:
        if kind == "D0":
            st, val = self.d0_status[oap_idx], float(self.d0[oap_idx])
        elif kind == "A":
            st, val = self.d1a_status[beam_idx][oap_idx], float(self.d1a[beam_idx, oap_idx])
        elif kind == "B":
            st, val = self.d1b_status[beam_idx][oap_idx], float(self.d1b[beam_idx, oap_idx])
        elif kind == "C":
            st, val = self.d1c_status[beam_idx][oap_idx], float(self.d1c[beam_idx, oap_idx])
        else:
            raise ValueError(f"Unknown reach kind: {kind!r}")
        if st == "converged":
            return f"{val:.3f}"
        if st == "none":
            return "none"
        return f">={val:.3f}"


@dataclass(frozen=True)
class VcapTraceResult:
    """4-hour steady-state-edge SSN capacitor voltage trace (hours 2..6 of a 6 h run)."""

    beam_deg: int
    oap_angles_deg: tuple[int, ...]
    d1_m: np.ndarray  # (n_oap,)
    t_h: np.ndarray  # (n_samples,)
    vcap_v: np.ndarray  # (n_oap, n_samples), NaN rows for status=="none"


@dataclass(frozen=True)
class SingleHopResults:
    """Complete single-hop dataset for plotting, parity checks, and caching."""

    config: StudyConfig
    oap_angles_deg: tuple[int, ...]
    beams_deg: tuple[int, ...]
    d_grid: np.ndarray  # (n_d,)
    r_psn_m: np.ndarray  # (n_oap,)
    psn_lux: np.ndarray  # (n_oap,)
    harvest_j: np.ndarray  # (n_oap, n_d)
    etx_j: np.ndarray  # (n_beam, n_oap, n_d)
    etx_used_pct: np.ndarray  # (n_beam, n_oap, n_d)
    energy_gain: np.ndarray  # (n_beam, n_oap, n_d)
    e_acc_base: np.ndarray  # (n_oap, n_d)
    e_acc_etx: np.ndarray  # (n_beam, n_oap, n_d)
    reaches: ReachTable | None = None
    vcap_t_h: np.ndarray | None = None  # (n_samples,)
    vcap_v: np.ndarray | None = None  # (n_beam, n_oap, n_samples)


def compute_geometry(
    config: StudyConfig = ATMEGA328P_STUDY,
    oap_angles_deg: Sequence[int] | None = None,
) -> dict[int, OffsetSolveResult]:
    """Solve PSN radial offset r_PSN for each OAP angle at config.psn_lux."""
    angles = config.oap_angles_deg if oap_angles_deg is None else tuple(oap_angles_deg)
    return {
        int(deg): solve_offset_for_illum(
            float(deg),
            config.psn_lux,
            oap_flux_lm=config.oap_flux_lm,
            oap_y=config.oap_y_m,
            node_y=config.node_y_m,
        )
        for deg in angles
    }


def harvest_vs_d(
    config: StudyConfig = ATMEGA328P_STUDY,
    *,
    d_grid: np.ndarray | None = None,
    oap_angles_deg: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form gross 48 h SSN OAP harvest (J) vs D, shape (n_oap, n_d)."""
    angles = tuple(config.oap_angles_deg if oap_angles_deg is None else oap_angles_deg)
    d_arr = (
        np.linspace(config.d_min_m, config.d_max_m, config.d_points)
        if d_grid is None
        else np.asarray(d_grid, dtype=np.float64)
    )
    geom = compute_geometry(config, angles)
    total_s = config.hours * 3600.0
    out = np.empty((len(angles), len(d_arr)), dtype=np.float64)
    for ai, deg in enumerate(angles):
        r_psn = geom[deg].r
        lux = illuminance_at(
            r_psn + d_arr,
            float(deg),
            oap_flux_lm=config.oap_flux_lm,
            oap_y=config.oap_y_m,
            node_y=config.node_y_m,
        )
        out[ai] = total_s * np.asarray(harvest_power(lux, config.ssn_face, config.node_model))
    return d_arr, out


def _run_baseline_grid(
    angles: tuple[int, ...],
    d_grid: np.ndarray,
    geom: dict[int, OffsetSolveResult],
    config: StudyConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Run no-ETX baseline across all (OAP, D) pairs once. Returns (harvest_j, e_acc_base)."""
    n_oap = len(angles)
    n_d = len(d_grid)
    donor_lux = np.empty((n_oap, n_d), dtype=np.float64)
    ssn_lux = np.empty((n_oap, n_d), dtype=np.float64)
    for ai, deg in enumerate(angles):
        r_psn = geom[deg].r
        donor_lux[ai] = float(
            illuminance_at(
                r_psn,
                float(deg),
                oap_flux_lm=config.oap_flux_lm,
                oap_y=config.oap_y_m,
                node_y=config.node_y_m,
            )
        )
        ssn_lux[ai] = illuminance_at(
            r_psn + d_grid,
            float(deg),
            oap_flux_lm=config.oap_flux_lm,
            oap_y=config.oap_y_m,
            node_y=config.node_y_m,
        )

    res = run_batch(
        BatchLaneSpec(
            donor_lux=donor_lux.ravel(),
            ssn_lux=ssn_lux.ravel(),
            etx_lux=np.zeros(n_oap * n_d, dtype=np.float64),
            donor_face=config.psn_face,
            ssn_face=config.ssn_face,
            etx_enabled=False,
            policy="A",
            theta_res=0.0,
            theta_crit=config.theta_crit,
            timing_mode=config.timing_mode,
            n_etx=config.n_etx,
            t_burst_max_s=config.t_burst_max_s,
            p_etx_w=config.p_etx_w,
            hours=config.hours,
            step_s=config.step_s,
            record_series=False,
            profile=config.profile,
            node_model=config.node_model,
            quirks=config.quirks,
        )
    )
    return res.e_harvested.reshape(n_oap, n_d), res.e_accumulated.reshape(n_oap, n_d)


def _run_etx_beam_grid(
    beam_deg: int,
    angles: tuple[int, ...],
    d_grid: np.ndarray,
    geom: dict[int, OffsetSolveResult],
    config: StudyConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run ETX-enabled Policy A across all (OAP, D) pairs for one beam. Returns (harvest_j, etx_j, e_acc_etx)."""
    n_oap = len(angles)
    n_d = len(d_grid)
    rx_ap = receiver_aperture_m2(
        config.ssn_face,
        config.node_model.pv_area_cm2,
        config.node_model.pv_modules,
    )
    etx_1d = np.asarray(
        etx_lux_at(d_grid, float(beam_deg), config.etx_lumen, rx_aperture_m2=rx_ap),
        dtype=np.float64,
    )
    donor_lux = np.empty((n_oap, n_d), dtype=np.float64)
    ssn_lux = np.empty((n_oap, n_d), dtype=np.float64)
    etx_lux = np.broadcast_to(etx_1d.reshape(1, n_d), (n_oap, n_d)).copy()
    for ai, deg in enumerate(angles):
        r_psn = geom[deg].r
        donor_lux[ai] = float(
            illuminance_at(
                r_psn,
                float(deg),
                oap_flux_lm=config.oap_flux_lm,
                oap_y=config.oap_y_m,
                node_y=config.node_y_m,
            )
        )
        ssn_lux[ai] = illuminance_at(
            r_psn + d_grid,
            float(deg),
            oap_flux_lm=config.oap_flux_lm,
            oap_y=config.oap_y_m,
            node_y=config.node_y_m,
        )

    res = run_batch(
        BatchLaneSpec(
            donor_lux=donor_lux.ravel(),
            ssn_lux=ssn_lux.ravel(),
            etx_lux=etx_lux.ravel(),
            donor_face=config.psn_face,
            ssn_face=config.ssn_face,
            etx_enabled=True,
            policy="A",
            theta_res=0.0,
            theta_crit=config.theta_crit,
            timing_mode=config.timing_mode,
            n_etx=config.n_etx,
            t_burst_max_s=config.t_burst_max_s,
            p_etx_w=config.p_etx_w,
            hours=config.hours,
            step_s=config.step_s,
            record_series=False,
            profile=config.profile,
            node_model=config.node_model,
            quirks=config.quirks,
        )
    )
    return (
        res.e_harvested.reshape(n_oap, n_d),
        res.e_etx_received.reshape(n_oap, n_d),
        res.e_accumulated.reshape(n_oap, n_d),
    )


def sweep_beam(
    beam_deg: int,
    config: StudyConfig = ATMEGA328P_STUDY,
    *,
    d_grid: np.ndarray | None = None,
    oap_angles_deg: Sequence[int] | None = None,
) -> BeamSweepResult:
    """Run a 48 h single-hop sweep (ETX on + no-ETX baseline) for one beam across OAP angles."""
    angles = tuple(config.oap_angles_deg if oap_angles_deg is None else oap_angles_deg)
    d_arr = (
        np.linspace(config.d_min_m, config.d_max_m, config.d_points)
        if d_grid is None
        else np.asarray(d_grid, dtype=np.float64)
    )
    geom = compute_geometry(config, angles)
    _, e_acc_base = _run_baseline_grid(angles, d_arr, geom, config)
    harvest_j, etx_j, e_acc_etx = _run_etx_beam_grid(beam_deg, angles, d_arr, geom, config)

    n_oap, n_d = harvest_j.shape
    raw_gain = np.asarray(energy_gain(e_acc_etx, e_acc_base), dtype=np.float64)
    meaningful = np.zeros((n_oap, n_d), dtype=bool)
    for ai in range(n_oap):
        meaningful[ai] = gain_meaningful_mask(e_acc_base[ai])
    masked_gain = np.where(meaningful, raw_gain, np.nan)
    used = np.asarray(etx_used_pct(e_acc_etx, e_acc_base, etx_j), dtype=np.float64)

    return BeamSweepResult(
        beam_deg=int(beam_deg),
        oap_angles_deg=angles,
        d_grid=d_arr,
        harvest_j=harvest_j,
        etx_j=etx_j,
        e_acc_etx=e_acc_etx,
        e_acc_base=e_acc_base,
        etx_used=used,
        gain=masked_gain,
        gain_meaningful=meaningful,
    )


def solve_reaches(
    config: StudyConfig = ATMEGA328P_STUDY,
    *,
    beams_deg: Sequence[int] | None = None,
    oap_angles_deg: Sequence[int] | None = None,
) -> ReachTable:
    """Solve D0 and D1A/D1B/D1C across beams and OAP angles in one lane-parallel bisection."""
    beams = tuple(config.etx_beams_deg if beams_deg is None else beams_deg)
    angles = tuple(config.oap_angles_deg if oap_angles_deg is None else oap_angles_deg)
    geom = compute_geometry(config, angles)

    n_beam = len(beams)
    n_oap = len(angles)

    lane_oap: list[float] = []
    lane_beam: list[float] = []
    lane_rpsn: list[float] = []
    lane_pol: list[str] = []
    lane_etx: list[bool] = []

    # First n_oap lanes: no-ETX baseline D0 (independent of beam)
    for deg in angles:
        lane_oap.append(float(deg))
        lane_beam.append(float(beams[0]))
        lane_rpsn.append(geom[deg].r)
        lane_pol.append("A")
        lane_etx.append(False)

    # Next n_beam * 3 * n_oap lanes: policies A, B, C
    for beam in beams:
        for pol in ("A", "B", "C"):
            for deg in angles:
                lane_oap.append(float(deg))
                lane_beam.append(float(beam))
                lane_rpsn.append(geom[deg].r)
                lane_pol.append(pol)
                lane_etx.append(True)

    res: ReachResult = find_max_survivable_d(
        oap_half_angle_deg=lane_oap,
        beam_half_angle_deg=lane_beam,
        r_psn_m=lane_rpsn,
        policy=lane_pol,
        etx_enabled=lane_etx,
        theta_res=config.theta_res,
        theta_crit=config.theta_crit,
        config=config,
        require_settled=True,
    )

    d0 = res.d_m[:n_oap].copy()
    d0_status = tuple(res.status[:n_oap])

    d1a = np.empty((n_beam, n_oap), dtype=np.float64)
    d1b = np.empty((n_beam, n_oap), dtype=np.float64)
    d1c = np.empty((n_beam, n_oap), dtype=np.float64)
    d1a_st: list[tuple[str, ...]] = []
    d1b_st: list[tuple[str, ...]] = []
    d1c_st: list[tuple[str, ...]] = []

    cursor = n_oap
    for bi in range(n_beam):
        d1a[bi] = res.d_m[cursor : cursor + n_oap]
        d1a_st.append(tuple(res.status[cursor : cursor + n_oap]))
        cursor += n_oap

        d1b[bi] = res.d_m[cursor : cursor + n_oap]
        d1b_st.append(tuple(res.status[cursor : cursor + n_oap]))
        cursor += n_oap

        d1c[bi] = res.d_m[cursor : cursor + n_oap]
        d1c_st.append(tuple(res.status[cursor : cursor + n_oap]))
        cursor += n_oap

    # Compute G_D = 100 * (max(D1A, D1B, D1C) - D0) / D0 using bar values (0 for "none")
    d0_bar = np.array([0.0 if d0_status[ai] == "none" else d0[ai] for ai in range(n_oap)], dtype=np.float64)
    g_d = np.full((n_beam, n_oap), np.nan, dtype=np.float64)
    for bi in range(n_beam):
        for ai in range(n_oap):
            if d0_bar[ai] <= 0.0:
                continue
            va = 0.0 if d1a_st[bi][ai] == "none" else float(d1a[bi, ai])
            vb = 0.0 if d1b_st[bi][ai] == "none" else float(d1b[bi, ai])
            vc = 0.0 if d1c_st[bi][ai] == "none" else float(d1c[bi, ai])
            g_d[bi, ai] = 100.0 * (max(va, vb, vc) - d0_bar[ai]) / d0_bar[ai]

    return ReachTable(
        beams_deg=beams,
        oap_angles_deg=angles,
        d0=d0,
        d0_status=d0_status,
        d1a=d1a,
        d1a_status=tuple(d1a_st),
        d1b=d1b,
        d1b_status=tuple(d1b_st),
        d1c=d1c,
        d1c_status=tuple(d1c_st),
        g_d_pct=g_d,
    )


def vcap_trace(
    beam_deg: int,
    d1_by_oap: Sequence[float] | np.ndarray,
    config: StudyConfig = ATMEGA328P_STUDY,
    *,
    oap_angles_deg: Sequence[int] | None = None,
) -> VcapTraceResult:
    """Capture 4-hour V_Cap trace (hours 2..6 of a 6 h run, dt_sample=4 s) at D1A per OAP angle."""
    angles = tuple(config.oap_angles_deg if oap_angles_deg is None else oap_angles_deg)
    d1_arr = np.asarray(d1_by_oap, dtype=np.float64)
    geom = compute_geometry(config, angles)
    rx_ap = receiver_aperture_m2(
        config.ssn_face,
        config.node_model.pv_area_cm2,
        config.node_model.pv_modules,
    )

    valid_idx = [ai for ai in range(len(angles)) if d1_arr[ai] > 0.0]
    donor_lux = np.array(
        [
            float(
                illuminance_at(
                    geom[angles[ai]].r,
                    float(angles[ai]),
                    oap_flux_lm=config.oap_flux_lm,
                    oap_y=config.oap_y_m,
                    node_y=config.node_y_m,
                )
            )
            for ai in valid_idx
        ],
        dtype=np.float64,
    )
    ssn_lux = np.array(
        [
            float(
                illuminance_at(
                    geom[angles[ai]].r + float(d1_arr[ai]),
                    float(angles[ai]),
                    oap_flux_lm=config.oap_flux_lm,
                    oap_y=config.oap_y_m,
                    node_y=config.node_y_m,
                )
            )
            for ai in valid_idx
        ],
        dtype=np.float64,
    )
    etx_lux = np.array(
        [
            float(etx_lux_at(float(d1_arr[ai]), float(beam_deg), config.etx_lumen, rx_aperture_m2=rx_ap))
            for ai in valid_idx
        ],
        dtype=np.float64,
    )

    res = run_batch(
        BatchLaneSpec(
            donor_lux=donor_lux,
            ssn_lux=ssn_lux,
            etx_lux=etx_lux,
            donor_face=config.psn_face,
            ssn_face=config.ssn_face,
            etx_enabled=True,
            policy="A",
            theta_res=0.0,
            theta_crit=config.theta_crit,
            timing_mode="derived",
            n_etx=config.n_etx,
            t_burst_max_s=config.t_burst_max_s,
            p_etx_w=config.p_etx_w,
            hours=VCAP_RUN_HOURS,
            step_s=config.step_s,
            series_dt_override=VCAP_DT_S,
            record_series=True,
            profile=config.profile,
            node_model=config.node_model,
            quirks=config.quirks,
        )
    )
    assert res.series_t is not None and res.series_v_ssn is not None
    mask = res.series_t >= VCAP_DISCARD_S
    t_h = (res.series_t[mask] - VCAP_DISCARD_S) / 3600.0
    v_out = np.full((len(angles), len(t_h)), np.nan, dtype=np.float64)
    for pos, ai in enumerate(valid_idx):
        v_out[ai] = res.series_v_ssn[pos, mask]

    return VcapTraceResult(
        beam_deg=int(beam_deg),
        oap_angles_deg=angles,
        d1_m=d1_arr.copy(),
        t_h=t_h,
        vcap_v=v_out,
    )


def _encode_statuses(statuses: tuple[str, ...]) -> np.ndarray:
    code_map = {"converged": 0, "none": 1, ">=": 2}
    return np.asarray([code_map[s] for s in statuses], dtype=np.int8)


def _decode_statuses(arr: np.ndarray) -> tuple[str, ...]:
    rev = {0: "converged", 1: "none", 2: ">="}
    return tuple(rev[int(x)] for x in arr)


def run_all(
    config: StudyConfig = ATMEGA328P_STUDY,
    *,
    use_cache: bool = True,
    cache_dir: Path | None = None,
    include_reach: bool = True,
    include_vcap: bool = True,
) -> SingleHopResults:
    """Run (or load from .npz cache) the complete single-hop experiment grid."""
    cache_tag = f"single_hop_r{int(include_reach)}_v{int(include_vcap)}"
    cache_key = config.config_hash(__version__)
    if use_cache:
        cached = load_npz_cache(cache_tag, cache_key, cache_dir=cache_dir)
        if cached is not None:
            oap_angles = tuple(int(x) for x in cached["oap_angles_deg"])
            beams = tuple(int(x) for x in cached["beams_deg"])
            reaches: ReachTable | None = None
            if include_reach and "d0" in cached:
                reaches = ReachTable(
                    beams_deg=beams,
                    oap_angles_deg=oap_angles,
                    d0=cached["d0"],
                    d0_status=_decode_statuses(cached["d0_status"]),
                    d1a=cached["d1a"],
                    d1a_status=tuple(_decode_statuses(row) for row in cached["d1a_status"]),
                    d1b=cached["d1b"],
                    d1b_status=tuple(_decode_statuses(row) for row in cached["d1b_status"]),
                    d1c=cached["d1c"],
                    d1c_status=tuple(_decode_statuses(row) for row in cached["d1c_status"]),
                    g_d_pct=cached["g_d_pct"],
                )
            return SingleHopResults(
                config=config,
                oap_angles_deg=oap_angles,
                beams_deg=beams,
                d_grid=cached["d_grid"],
                r_psn_m=cached["r_psn_m"],
                psn_lux=cached["psn_lux"],
                harvest_j=cached["harvest_j"],
                etx_j=cached["etx_j"],
                etx_used_pct=cached["etx_used_pct"],
                energy_gain=cached["energy_gain"],
                e_acc_base=cached["e_acc_base"],
                e_acc_etx=cached["e_acc_etx"],
                reaches=reaches,
                vcap_t_h=cached["vcap_t_h"] if include_vcap and "vcap_t_h" in cached else None,
                vcap_v=cached["vcap_v"] if include_vcap and "vcap_v" in cached else None,
            )

    angles = tuple(config.oap_angles_deg)
    beams = tuple(config.etx_beams_deg)
    d_grid = np.linspace(config.d_min_m, config.d_max_m, config.d_points)
    geom = compute_geometry(config, angles)
    r_psn_arr = np.array([geom[deg].r for deg in angles], dtype=np.float64)
    psn_lux_arr = np.array([geom[deg].illum for deg in angles], dtype=np.float64)

    n_beam = len(beams)
    n_oap = len(angles)
    n_d = len(d_grid)

    # Run shared no-ETX baseline once across all (OAP, D)
    harvest_j, e_acc_base = _run_baseline_grid(angles, d_grid, geom, config)
    meaningful_mask = np.zeros((n_oap, n_d), dtype=bool)
    for ai in range(n_oap):
        meaningful_mask[ai] = gain_meaningful_mask(e_acc_base[ai])

    etx_j = np.empty((n_beam, n_oap, n_d), dtype=np.float64)
    e_acc_etx = np.empty((n_beam, n_oap, n_d), dtype=np.float64)
    etx_used = np.empty((n_beam, n_oap, n_d), dtype=np.float64)
    gain = np.empty((n_beam, n_oap, n_d), dtype=np.float64)

    for bi, beam in enumerate(beams):
        _, etx_b, e_acc_b = _run_etx_beam_grid(beam, angles, d_grid, geom, config)
        etx_j[bi] = etx_b
        e_acc_etx[bi] = e_acc_b
        etx_used[bi] = etx_used_pct(e_acc_b, e_acc_base, etx_b)
        raw_g = energy_gain(e_acc_b, e_acc_base)
        gain[bi] = np.where(meaningful_mask, raw_g, np.nan)

    reaches_out: ReachTable | None = None
    vcap_t_h: np.ndarray | None = None
    vcap_v: np.ndarray | None = None

    if include_reach:
        reaches_out = solve_reaches(config, beams_deg=beams, oap_angles_deg=angles)
        if include_vcap:
            v_list: list[np.ndarray] = []
            for bi, beam in enumerate(beams):
                d1_bar = np.array(
                    [
                        0.0 if reaches_out.d1a_status[bi][ai] == "none" else reaches_out.d1a[bi, ai]
                        for ai in range(n_oap)
                    ],
                    dtype=np.float64,
                )
                tr = vcap_trace(beam, d1_bar, config, oap_angles_deg=angles)
                vcap_t_h = tr.t_h
                v_list.append(tr.vcap_v)
            vcap_v = np.stack(v_list, axis=0)

    if use_cache:
        payload: dict[str, np.ndarray] = {
            "oap_angles_deg": np.asarray(angles, dtype=np.int32),
            "beams_deg": np.asarray(beams, dtype=np.int32),
            "d_grid": d_grid,
            "r_psn_m": r_psn_arr,
            "psn_lux": psn_lux_arr,
            "harvest_j": harvest_j,
            "etx_j": etx_j,
            "etx_used_pct": etx_used,
            "energy_gain": gain,
            "e_acc_base": e_acc_base,
            "e_acc_etx": e_acc_etx,
        }
        if reaches_out is not None:
            payload["d0"] = reaches_out.d0
            payload["d0_status"] = _encode_statuses(reaches_out.d0_status)
            payload["d1a"] = reaches_out.d1a
            payload["d1a_status"] = np.stack([_encode_statuses(r) for r in reaches_out.d1a_status], axis=0)
            payload["d1b"] = reaches_out.d1b
            payload["d1b_status"] = np.stack([_encode_statuses(r) for r in reaches_out.d1b_status], axis=0)
            payload["d1c"] = reaches_out.d1c
            payload["d1c_status"] = np.stack([_encode_statuses(r) for r in reaches_out.d1c_status], axis=0)
            payload["g_d_pct"] = reaches_out.g_d_pct
        if vcap_t_h is not None and vcap_v is not None:
            payload["vcap_t_h"] = vcap_t_h
            payload["vcap_v"] = vcap_v
        save_npz_cache(cache_tag, cache_key, payload, cache_dir=cache_dir)

    return SingleHopResults(
        config=config,
        oap_angles_deg=angles,
        beams_deg=beams,
        d_grid=d_grid,
        r_psn_m=r_psn_arr,
        psn_lux=psn_lux_arr,
        harvest_j=harvest_j,
        etx_j=etx_j,
        etx_used_pct=etx_used,
        energy_gain=gain,
        e_acc_base=e_acc_base,
        e_acc_etx=e_acc_etx,
        reaches=reaches_out,
        vcap_t_h=vcap_t_h,
        vcap_v=vcap_v,
    )
