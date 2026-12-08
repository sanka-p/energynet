"""Deployment layout generators (office, storage, corridor) matching feature/deployment_nrf."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .physics import (
    BASE_PV_AREA_CM2,
    DIRECT_LINK_LX,
    PV_LOW_LIGHT_K0,
    ambient_illum_3d,
    role_from_vpv,
    vpv_from_illum,
)
from .rng import js_round, js_round2, js_round3, mulberry32


@dataclass(frozen=True)
class NetworkScene:
    """Static deployment layout after build(), roleMutate(), recomputeNode(), and computeTopology()."""

    deployment: str
    n_nodes: int
    seed: int
    room: tuple[float, float, float]  # (width, height, depth)
    oaps: tuple[tuple[float, float, float, float, float], ...]  # (x, y, z, led_power_w, beam_deg)
    range_m: float
    pv_area_cm2: float
    # Per-node arrays in creation order (index 0..N-1)
    names: tuple[str, ...]
    roles: tuple[str, ...]  # "psn" | "ssn" (post-recomputeNode)
    is_psn: np.ndarray  # (N,) bool
    coords: np.ndarray  # (N, 3) float64, rounded to 3 dp
    illum: np.ndarray  # (N,) float64 (integer rounded lux, post-recomputeNode)
    vpv: np.ndarray  # (N,) float64 (2 dp, post-recomputeNode)
    pv_face_factor: np.ndarray  # (N,) float64 (0.394 or 1.0, set by roleMutate)
    pv_low_light_k: np.ndarray  # (N,) float64
    relayed_count: np.ndarray  # (N,) int32 (number of nodes relayed in phase A)
    dist_matrix: np.ndarray  # (N, N) float64 pairwise 3D Euclidean distances


def _finalize_scene(
    deployment: str,
    n_nodes: int,
    seed: int,
    room: tuple[float, float, float],
    oaps: list[tuple[float, float, float, float, float]],
    raw_pts: list[tuple[float, float, float]],
    range_m: float,
    pv_area_cm2: float,
) -> NetworkScene:
    """Apply exact JS replaceScene -> roleMutate -> recomputeNode -> computeTopology sequence."""
    # 1. Pre-rounding illuminance (used by build() and seen by roleMutate())
    pre_illum = [js_round(ambient_illum_3d(x, y, z, oaps)) for x, y, z in raw_pts]

    # 2. 3-dp rounded coordinates stored by replaceScene()
    coords = np.array(
        [(js_round3(x), js_round3(y), js_round3(z)) for x, y, z in raw_pts],
        dtype=np.float64,
    )

    # 3. roleMutate(sim): sorts by pre_illum ascending (stable sort matching V8)
    order = sorted(range(n_nodes), key=lambda idx: pre_illum[idx])
    names = [""] * n_nodes
    pv_face = np.empty(n_nodes, dtype=np.float64)
    k_val = PV_LOW_LIGHT_K0 * (pv_area_cm2 / BASE_PV_AREA_CM2)
    pv_k = np.full(n_nodes, k_val, dtype=np.float64)
    ssn_i = 0
    psn_i = 0
    for idx in order:
        role_mut = role_from_vpv(vpv_from_illum(float(pre_illum[idx])))
        if role_mut == "ssn":
            ssn_i += 1
            names[idx] = f"SSN-{ssn_i}"
            pv_face[idx] = 0.394
        else:
            psn_i += 1
            names[idx] = f"PSN-{psn_i}"
            pv_face[idx] = 1.0

    # 4. recomputeNode(n, oaps): recomputes illum, vpv (2 dp), role from rounded coords
    illum = np.empty(n_nodes, dtype=np.float64)
    vpv = np.empty(n_nodes, dtype=np.float64)
    roles: list[str] = []
    is_psn = np.empty(n_nodes, dtype=bool)
    for i in range(n_nodes):
        amb = ambient_illum_3d(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2]), oaps)
        illum[i] = float(js_round(amb))
        vpv_i = js_round2(vpv_from_illum(amb))
        vpv[i] = vpv_i
        role_i = role_from_vpv(vpv_i)
        roles.append(role_i)
        is_psn[i] = role_i == "psn"

    # 5. Pairwise 3D Euclidean distances
    diff = coords[:, None, :] - coords[None, :, :]
    dist_mat = np.sqrt(np.sum(diff * diff, axis=2))

    # 6. computeTopology (comms.js): nodes with illum < 200 relay via nearest node with illum >= 200
    direct_ok = illum >= DIRECT_LINK_LX
    relayed_count = np.zeros(n_nodes, dtype=np.int32)
    for i in range(n_nodes):
        if direct_ok[i]:
            continue
        best_j = -1
        best_d = math.inf
        for j in range(n_nodes):
            if j == i or not direct_ok[j]:
                continue
            d = float(dist_mat[i, j])
            if d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            relayed_count[best_j] += 1

    return NetworkScene(
        deployment=deployment,
        n_nodes=n_nodes,
        seed=seed,
        room=room,
        oaps=tuple(oaps),
        range_m=range_m,
        pv_area_cm2=pv_area_cm2,
        names=tuple(names),
        roles=tuple(roles),
        is_psn=is_psn,
        coords=coords,
        illum=illum,
        vpv=vpv,
        pv_face_factor=pv_face,
        pv_low_light_k=pv_k,
        relayed_count=relayed_count,
        dist_matrix=dist_mat,
    )


def build_office(n_nodes: int, seed: int) -> NetworkScene:
    """Task-lit 3D office layout (run_office_param.mjs, published CALMODE)."""
    room = (4.8, 2.2, 3.6)
    margin = 0.3
    y_min, y_max, y0, dy_frac = 0.45, 0.95, 0.64, 0.6
    lmin, lmax = 0.15, 0.3
    oap_h, oap_sep = 0.35, 0.35
    lux_min = 150.0
    pv_area = 76.0
    range_m = 0.5

    rnd = mulberry32(seed)

    def _ok(x: float, y: float, z: float) -> bool:
        return (
            margin <= x <= room[0] - margin
            and margin <= z <= room[2] - margin
            and y_min <= y <= y_max
        )

    pts: list[tuple[float, float, float]] = [
        (margin + rnd() * (room[0] - 2.0 * margin), y0, margin + rnd() * (room[2] - 2.0 * margin))
    ]
    while len(pts) < n_nodes:
        par = pts[int(math.floor(rnd() * len(pts)))]
        r = lmin + rnd() * (lmax - lmin)
        dy = (rnd() * 2.0 - 1.0) * dy_frac * r
        rh = math.sqrt(max(0.0, r * r - dy * dy))
        a = rnd() * 2.0 * math.pi
        cand = (par[0] + rh * math.cos(a), par[1] + dy, par[2] + rh * math.sin(a))
        if _ok(*cand):
            pts.append(cand)

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    cx = (min(xs) + max(xs)) / 2.0
    cz = (min(zs) + max(zs)) / 2.0
    top_y = max(ys)
    oaps = [
        (cx - oap_sep, top_y + oap_h, cz, 12.0, 30.0),
        (cx + oap_sep, top_y + oap_h, cz, 12.0, 30.0),
    ]
    min_raw = min(ambient_illum_3d(x, y, z, oaps) for x, y, z in pts)
    k = lux_min / max(1e-9, min_raw)
    pw = min(50.0, js_round3(12.0 * k))
    oaps = [(ox, oy, oz, pw, beam) for ox, oy, oz, _, beam in oaps]
    return _finalize_scene("office", n_nodes, seed, room, oaps, pts, range_m, pv_area)


def build_storage(n_nodes: int, seed: int) -> NetworkScene:
    """Clustered 3D storage rack layout (run_storage10.mjs + _storage_common.sh)."""
    room = (8.0, 3.0, 4.0)
    face_off = 0.05
    rp = 0.2
    cp = 0.12
    y0 = 0.5
    shelf_pitch = 1.0
    shelves = 3
    oap_h = 0.95
    oap_z = 0.30
    beam = 20.0
    xjit = 0.2
    yjit = 0.02
    pv_area = 100.0
    range_m = 0.5

    cols_map = {12: (0.0,), 24: (-cp / 2.0, cp / 2.0), 36: (-cp, 0.0, cp)}
    if n_nodes not in cols_map:
        raise ValueError(f"Storage deployment supports N in (12, 24, 36), got {n_nodes}")
    cols = cols_map[n_nodes]
    rows = (y0, y0 + rp)

    rnd = mulberry32(seed)
    x0 = (room[0] - (shelves - 1) * shelf_pitch) / 2.0
    z_mid = room[2] / 2.0
    oaps = [
        (x0 + f * shelf_pitch, oap_h, z_mid - oap_z, 12.0, beam)
        for f in (0.0, 2.0)
    ]

    pts: list[tuple[float, float, float]] = []
    for si in range(shelves):
        cx = x0 + si * shelf_pitch
        for dx in cols:
            for h in rows:
                jx = (rnd() - 0.5) * xjit
                jy = (rnd() - 0.5) * yjit
                pts.append((cx + dx + jx, h + jy, z_mid - face_off))
                pts.append((cx + dx + jx, h + jy, z_mid + face_off))

    vals = [ambient_illum_3d(x, y, z, oaps) for x, y, z in pts]
    avg = sum(vals) / len(vals)
    k = 150.0 / max(1e-9, avg)
    pw = min(50.0, js_round3(12.0 * k))
    oaps = [(ox, oy, oz, pw, b) for ox, oy, oz, _, b in oaps]
    return _finalize_scene("storage", n_nodes, seed, room, oaps, pts, range_m, pv_area)


def build_corridor(n_nodes: int, seed: int) -> NetworkScene:
    """LINE2 wall-mounted corridor layout (run_corridor.mjs + _cor_common.sh)."""
    span = 2.0
    wally = 0.7
    ysc = 0.10
    depth = 1.0
    oap_h = 0.95
    oap_z_off = 0.15
    rr1 = 0.26
    rr2 = 0.38
    wall_off = 0.15
    pv_area = 100.0
    margin = 1.0
    beam = 30.0
    range_m = 0.40

    if n_nodes < 12 or n_nodes % 2 != 0:
        raise ValueError(f"Corridor LINE2 requires even N >= 12, got {n_nodes}")
    rnd = mulberry32(seed)
    per_wall = n_nodes // 2
    x0 = margin
    p0 = span / 5.0
    extras = per_wall - 6
    ia, ib = 1, 4

    pts: list[tuple[float, float, float]] = []
    for z, lamp_idx in ((wall_off, ia), (depth - wall_off, ib)):
        lamp_x = x0 + lamp_idx * p0
        xs = [x0 + i * p0 for i in range(6)]
        ring = [lamp_x + rr1, lamp_x - rr1, lamp_x + rr2, lamp_x - rr2]
        far: list[float] = []
        for i in range(5):
            for f in (1.0 / 3.0, 2.0 / 3.0):
                x = x0 + (i + f) * p0
                if abs(x - lamp_x) >= 0.55:
                    far.append(x)
        for e in range(extras):
            xs.append(ring[e] if e < 4 else far[(e - 4) % len(far)])
        for bx in xs:
            jx = (rnd() - 0.5) * 0.04
            jy = (rnd() - 0.5) * ysc
            pts.append((bx + jx, wally + jy, z))

    x_max = max(p[0] for p in pts)
    room = (x_max + margin, 3.0, depth)
    oaps = [
        (x0 + ia * (span / 5.0), oap_h, wall_off + oap_z_off, 12.0, beam),
        (x0 + ib * (span / 5.0), oap_h, depth - wall_off - oap_z_off, 12.0, beam),
    ]
    vals = [ambient_illum_3d(x, y, z, oaps) for x, y, z in pts]
    avg = sum(vals) / len(vals)
    k = 150.0 / max(1e-9, avg)
    pw = min(50.0, js_round3(12.0 * k))
    oaps = [(ox, oy, oz, pw, b) for ox, oy, oz, _, b in oaps]
    return _finalize_scene("corridor", n_nodes, seed, room, oaps, pts, range_m, pv_area)


def build_deployment(deployment: str, n_nodes: int, seed: int) -> NetworkScene:
    """Dispatch to build_office / build_storage / build_corridor."""
    key = deployment.lower()
    if key == "office":
        return build_office(n_nodes, seed)
    if key == "storage":
        return build_storage(n_nodes, seed)
    if key == "corridor":
        return build_corridor(n_nodes, seed)
    raise ValueError(f"Unknown deployment: {deployment!r}")
