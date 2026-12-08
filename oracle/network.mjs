// Headless JS reference oracle for Phase 3 network-level routing (feature/deployment_nrf).
//
// Usage:
//   node oracle/network.mjs \
//     --root /tmp/energynet-oracle-network/digital-twin \
//     --spec oracle/specs_network.json \
//     --out tests/data/oracle/network_traces.json \
//     --rng-out tests/data/oracle/network_rng_vectors.json
//
// Imports the extracted feature/deployment_nrf JS modules directly without
// editing them, applies the exact runner layout/calibration/roleMutate logic
// (run_office_param.mjs, run_storage10.mjs + _storage_common.sh,
// run_corridor.mjs + _cor_common.sh) with NODE_HW=atmega328p, and emits
// step-level voltage traces, routing decisions, and per-node summaries.

import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { pathToFileURL } from "node:url";

function parseArgs(argv) {
  const args = {};
  for (let i = 2; i < argv.length; i++) {
    if (argv[i].startsWith("--")) {
      args[argv[i].slice(2)] = argv[i + 1];
      i++;
    }
  }
  if (!args.root || !args.spec || !args.out) {
    throw new Error("Usage: node oracle/network.mjs --root <digital-twin> --spec <json> --out <json> [--rng-out <json>]");
  }
  return args;
}

function mul(s) {
  let a = s >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const args = parseArgs(process.argv);
const rootDir = resolve(args.root);
const spec = JSON.parse(readFileSync(resolve(args.spec), "utf8"));

const modUrl = (rel) => pathToFileURL(resolve(rootDir, rel)).href;

const store = await import(modUrl("src/store.js"));
const physics = await import(modUrl("src/physics.js"));
const comms = await import(modUrl("src/comms.js"));
const energy = await import(modUrl("src/energy.js"));
const cycle = await import(modUrl("src/cycle.js"));
const metricsMod = await import(modUrl("src/metrics.js"));

store.setNodeHardware("atmega328p");

const BASE_AREA = 63.6;
const K0 = 0.52605;
const luxSum = (p, oaps) => oaps.reduce((a, x) => a + physics.illuminanceAt(p, x), 0);

function buildOffice(n, seed, etxCfg) {
  const ROOM = { width: 4.8, height: 2.2, depth: 3.6 };
  const M = 0.3, Y_MIN = 0.45, Y_MAX = 0.95, Y0 = 0.64, DY_FRAC = 0.6;
  const LMIN = 0.15, LMAX = 0.3, OAP_H = 0.35, OAP_SEP = 0.35;
  const LUXMIN = 150, PV_AREA = 76;
  const rnd = mul(seed);
  const ok = (p) => p.x >= M && p.x <= ROOM.width - M && p.z >= M && p.z <= ROOM.depth - M && p.y >= Y_MIN && p.y <= Y_MAX;
  const pts = [{ x: M + rnd() * (ROOM.width - 2 * M), y: Y0, z: M + rnd() * (ROOM.depth - 2 * M) }];
  while (pts.length < n) {
    const par = pts[Math.floor(rnd() * pts.length)];
    const r = LMIN + rnd() * (LMAX - LMIN);
    const dy = (rnd() * 2 - 1) * DY_FRAC * r;
    const rh = Math.sqrt(Math.max(0, r * r - dy * dy));
    const a = rnd() * 2 * Math.PI;
    const p = { x: par.x + rh * Math.cos(a), y: par.y + dy, z: par.z + rh * Math.sin(a) };
    if (ok(p)) pts.push(p);
  }
  const cx = (Math.min(...pts.map((p) => p.x)) + Math.max(...pts.map((p) => p.x))) / 2;
  const cz = (Math.min(...pts.map((p) => p.z)) + Math.max(...pts.map((p) => p.z))) / 2;
  const topY = Math.max(...pts.map((p) => p.y));
  const oaps = [
    { x: cx - OAP_SEP, y: topY + OAP_H, z: cz, params: { ledPowerW: 12, beamAngle: 30 } },
    { x: cx + OAP_SEP, y: topY + OAP_H, z: cz, params: { ledPowerW: 12, beamAngle: 30 } },
  ];
  const k = LUXMIN / Math.max(1e-9, Math.min(...pts.map((p) => luxSum(p, oaps))));
  for (const o of oaps) o.params.ledPowerW = Math.min(50, Math.round(o.params.ledPowerW * k * 1000) / 1000);
  const lux = pts.map((p) => luxSum(p, oaps));
  store.replaceScene({
    room: ROOM,
    oaps,
    nodes: pts.map((p, i) => ({
      name: `N${i + 1}`,
      x: Math.round(p.x * 1000) / 1000,
      y: Math.round(p.y * 1000) / 1000,
      z: Math.round(p.z * 1000) / 1000,
      params: {
        illum: Math.round(lux[i]),
        vpv: Math.round(physics.vpvFromIllum(lux[i]) * 100) / 100,
        vcap: store.NODE_HW_DEFAULTS.vCapMax,
      },
    })),
    etxConfig: {
      ...etxCfg,
      maxHops: 0,
      rangeM: 0.5,
      startV: 4.0,
      etxTimeMode: "dynamic",
    },
  });
  return { pvArea: PV_AREA };
}

function buildStorage(nodeCount, seed, etxCfg) {
  // _storage_common.sh params
  const ROOM = { width: 8, height: 3, depth: 4 };
  const FACE_OFF = 0.05, RP = 0.2, CP = 0.12, Y0 = 0.5, SHELF_PITCH = 1.0, SHELVES = 3;
  const OAPH = 0.95, OAPZ = 0.30, BEAM = 20, XJIT = 0.2, YJIT = 0.02, PV_AREA = 100;
  const COLS = { 12: [0], 24: [-CP / 2, CP / 2], 36: [-CP, 0, CP] };
  const rnd = mul(seed);
  const cols = COLS[nodeCount];
  const rows = [Y0, Y0 + RP];
  const oaps = [];
  const pts = [];
  const x0 = (ROOM.width - (SHELVES - 1) * SHELF_PITCH) / 2;
  const z = ROOM.depth / 2;
  for (const f of [0, 2]) {
    oaps.push({ x: x0 + f * SHELF_PITCH, y: OAPH, z: z - OAPZ, params: { ledPowerW: 12, beamAngle: BEAM } });
  }
  for (let si = 0; si < SHELVES; si++) {
    const cx = x0 + si * SHELF_PITCH;
    for (const dx of cols) {
      for (const h of rows) {
        const jx = (rnd() - 0.5) * XJIT;
        const jy = (rnd() - 0.5) * YJIT;
        pts.push({ x: cx + dx + jx, y: h + jy, z: z - FACE_OFF });
        pts.push({ x: cx + dx + jx, y: h + jy, z: z + FACE_OFF });
      }
    }
  }
  const vals = pts.map((p) => luxSum(p, oaps));
  const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
  const k = 150 / Math.max(1e-9, avg);
  for (const o of oaps) o.params.ledPowerW = Math.min(50, Math.round(o.params.ledPowerW * k * 1000) / 1000);
  const lux = pts.map((p) => luxSum(p, oaps));
  store.replaceScene({
    room: ROOM,
    oaps,
    nodes: pts.map((p, i) => ({
      name: `N${i + 1}`,
      x: Math.round(p.x * 1000) / 1000,
      y: Math.round(p.y * 1000) / 1000,
      z: Math.round(p.z * 1000) / 1000,
      params: {
        illum: Math.round(lux[i]),
        vpv: Math.round(physics.vpvFromIllum(lux[i]) * 100) / 100,
        vcap: store.NODE_HW_DEFAULTS.vCapMax,
      },
    })),
    etxConfig: {
      ...etxCfg,
      maxHops: 0,
      rangeM: 0.5,
      startV: 4.0,
      etxTimeMode: "dynamic",
    },
  });
  return { pvArea: PV_AREA };
}

function buildCorridor(nodeCount, seed, etxCfg) {
  // _cor_common.sh params (LINE2=1)
  const SPAN = 2.0, WALLY = 0.7, YSC = 0.10, DEPTH = 1.0, OAPH = 0.95, OAPZOFF = 0.15;
  const RR1 = 0.26, RR2 = 0.38, WALLOFF = 0.15, PV_AREA = 100, MARGIN = 1.0, BEAM = 30;
  const PITCH = 0.5;
  const rnd = mul(seed);
  const perWall = nodeCount / 2;
  const span0 = (perWall - 1) * PITCH;
  const room = { width: span0 + 2 * MARGIN, height: 3, depth: DEPTH };
  const x0 = MARGIN;
  const zc = DEPTH / 2;
  const oaps = [
    { x: 0, y: OAPH, z: zc - OAPZOFF, params: { ledPowerW: 12, beamAngle: BEAM } },
    { x: 0, y: OAPH, z: zc + OAPZOFF, params: { ledPowerW: 12, beamAngle: BEAM } },
  ];
  const pts = [];
  const P0 = SPAN / 5;
  const extras = perWall - 6;
  const IA = 1, IB = 4;
  for (const [z, lampIdx] of [[WALLOFF, IA], [DEPTH - WALLOFF, IB]]) {
    const lampX = x0 + lampIdx * P0;
    const xs = [];
    for (let i = 0; i < 6; i++) xs.push(x0 + i * P0);
    const ring = [lampX + RR1, lampX - RR1, lampX + RR2, lampX - RR2];
    const far = [];
    for (let i = 0; i < 5; i++) {
      for (const f of [1 / 3, 2 / 3]) {
        const x = x0 + (i + f) * P0;
        if (Math.abs(x - lampX) >= 0.55) far.push(x);
      }
    }
    for (let e = 0; e < extras; e++) xs.push(e < 4 ? ring[e] : far[(e - 4) % far.length]);
    for (const bx of xs) {
      const jx = (rnd() - 0.5) * 0.04;
      const jy = (rnd() - 0.5) * YSC;
      pts.push({ x: bx + jx, y: WALLY + jy, z });
    }
  }
  const xMax = Math.max(...pts.map((p) => p.x));
  room.width = xMax + MARGIN;
  oaps[0].x = x0 + IA * (SPAN / 5);
  oaps[0].z = WALLOFF + OAPZOFF;
  oaps[1].x = x0 + IB * (SPAN / 5);
  oaps[1].z = DEPTH - WALLOFF - OAPZOFF;
  const vals = pts.map((p) => luxSum(p, oaps));
  const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
  const k = 150 / Math.max(1e-9, avg);
  for (const o of oaps) o.params.ledPowerW = Math.min(50, Math.round(o.params.ledPowerW * k * 1000) / 1000);
  const lux = pts.map((p) => luxSum(p, oaps));
  store.replaceScene({
    room,
    oaps,
    nodes: pts.map((p, i) => ({
      name: `N${i + 1}`,
      x: Math.round(p.x * 1000) / 1000,
      y: Math.round(p.y * 1000) / 1000,
      z: Math.round(p.z * 1000) / 1000,
      params: {
        illum: Math.round(lux[i]),
        vpv: Math.round(physics.vpvFromIllum(lux[i]) * 100) / 100,
        vcap: store.NODE_HW_DEFAULTS.vCapMax,
      },
    })),
    etxConfig: {
      ...etxCfg,
      maxHops: 0,
      rangeM: 0.40,
      startV: 4.0,
      etxTimeMode: "dynamic",
    },
  });
  return { pvArea: PV_AREA };
}

function runTracedCase(c) {
  const beamDeg = c.beam === "wide" ? 45 : 5;
  const policyExtra =
    c.policy === "fixedReserve" ? { thetaRes: 0.5 }
    : c.policy === "criticality" ? { thetaRes: 0.5, thetaCrit: 0.1 }
    : {};
  const etxCfg = {
    routing: c.routing,
    alpha: c.alpha,
    policy: c.policy,
    ...policyExtra,
    ledHalfAngleDeg: beamDeg,
  };
  let meta;
  if (c.deployment === "office") meta = buildOffice(c.n_nodes, c.seed, etxCfg);
  else if (c.deployment === "storage") meta = buildStorage(c.n_nodes, c.seed, etxCfg);
  else if (c.deployment === "corridor") meta = buildCorridor(c.n_nodes, c.seed, etxCfg);
  else throw new Error(`Unknown deployment: ${c.deployment}`);

  const live = store.getState();
  const sim = {
    room: { ...live.room },
    oaps: live.oaps.map((o) => ({ ...o, params: { ...o.params } })),
    nodes: live.nodes.map((n) => ({
      ...n,
      roleLock: n.roleLock || "auto",
      illumLock: n.illumLock || "auto",
      etxRelay: !!n.etxRelay,
      params: { ...n.params },
    })),
    etxConfig: { ...live.etxConfig, enabled: !!c.etx_enabled },
    dataEnabled: true,
    sim: { running: true, speed: 1, time: 0 },
  };

  // roleMutate (identical across all 3 runners)
  const byLux = [...sim.nodes].sort((a, b) => a.params.illum - b.params.illum);
  let ssnI = 0, psnI = 0;
  for (const n of byLux) {
    n.roleLock = "auto";
    const role = store.roleFromVpv(physics.vpvFromIllum(n.params.illum));
    n.params.pvFaceFactor = role === "ssn" ? 0.394 : 1;
    n.params.pvLowLightK = K0 * (meta.pvArea / BASE_AREA);
    n.name = role === "ssn" ? `SSN-${++ssnI}` : `PSN-${++psnI}`;
  }

  for (const n of sim.nodes) {
    n.params.vcap = n.params.vCapMax;
    n._cycleT = cycle.initialCycleT(n, cycle.cycleLengthFor(n, sim.etxConfig));
    n._armed = false;
    n._etxPair = null;
    n.etx = null;
    n._locked = n.params.vcap <= n.params.vCapMin;
  }
  for (const n of sim.nodes) physics.recomputeNode(n, sim.oaps);
  comms.computeTopology(sim);

  const idToIdx = new Map(sim.nodes.map((n, i) => [n.id, i]));
  const totalS = c.hours * 3600;
  const stepS = 2;
  const steps = Math.ceil(totalS / stepS);
  const rec = new metricsMod.MetricsRecorder({ seriesDt: 0 });
  const sampleEvery = c.sample_every_steps || 300;
  const samples = [];
  const routingEvents = [];
  let prevPairsKey = "";

  for (let i = 0; i < steps; i++) {
    energy.computeEtxPairs(sim, rec);
    const pairs = [];
    for (let k = 0; k < sim.nodes.length; k++) {
      const p = sim.nodes[k]._etxPair;
      if (p) {
        pairs.push([k, idToIdx.get(p)]);
      }
    }
    const pairsKey = JSON.stringify(pairs);
    if (pairsKey !== prevPairsKey) {
      routingEvents.push({ step: i, t_s: i * stepS, pairs });
      prevPairsKey = pairsKey;
    }

    cycle.stepSimulation(sim, stepS, rec);
    sim.sim.time += stepS;

    if ((i + 1) % sampleEvery === 0 || i === 0 || i === steps - 1) {
      samples.push({
        step: i + 1,
        t_s: sim.sim.time,
        vcap: sim.nodes.map((n) => n.params.vcap),
        locked: sim.nodes.map((n) => !!n._locked),
        armed: sim.nodes.map((n) => !!n._armed),
      });
    }
  }

  const enOf = (n, s) => {
    const lo = n.params.vCapMin, hi = n.params.vCapMax;
    const m2 = s.vStd * s.vStd + s.vMean * s.vMean;
    return Math.max(0, Math.min(1, (m2 - lo * lo) / (hi * hi - lo * lo)));
  };

  return {
    id: c.id,
    spec: c,
    oaps: sim.oaps.map((o) => ({ x: o.x, y: o.y, z: o.z, ledPowerW: o.params.ledPowerW, beamAngle: o.params.beamAngle })),
    nodes: sim.nodes.map((n, idx) => {
      const s = rec.summaryFor(n);
      return {
        idx,
        name: n.name,
        role: n.role,
        x: n.x,
        y: n.y,
        z: n.z,
        illum: n.params.illum,
        vpv: n.params.vpv,
        pvFaceFactor: n.params.pvFaceFactor,
        pvLowLightK: n.params.pvLowLightK,
        relayedCount: n.comms ? n.comms.relayedCount : 0,
        en: enOf(n, s),
        finalV: n.params.vcap,
        vMean: s.vMean,
        vStd: s.vStd,
        outagePct: s.outagePct,
        eEtxSent: s.eEtxSent,
        eEtxReceived: s.eEtxReceived,
        aggressiveEntries: s.aggressiveEntries,
      };
    }),
    routing_event_count: routingEvents.length,
    routing_events: routingEvents.slice(0, 60),
    samples,
  };
}

// 1. RNG vectors
if (args["rng-out"]) {
  const rngOut = {};
  for (const seed of spec.rng_seeds) {
    const rnd = mul(seed);
    const seq = [];
    for (let i = 0; i < spec.rng_count; i++) seq.push(rnd());
    rngOut[String(seed)] = seq;
  }
  mkdirSync(dirname(resolve(args["rng-out"])), { recursive: true });
  writeFileSync(resolve(args["rng-out"]), JSON.stringify({ generator: "mulberry32", vectors: rngOut }, null, 2));
  console.log(`Wrote ${args["rng-out"]}`);
}

// 2. Network traces
const results = [];
for (const c of spec.cases) {
  const t0 = Date.now();
  const r = runTracedCase(c);
  console.log(`[oracle] ${c.id}: ${r.nodes.length} nodes, ${r.routing_event_count} routing changes (${Date.now() - t0} ms)`);
  results.push(r);
}

mkdirSync(dirname(resolve(args.out)), { recursive: true });
writeFileSync(resolve(args.out), JSON.stringify({ cases: results }, null, 2));
console.log(`Wrote ${args.out}`);
