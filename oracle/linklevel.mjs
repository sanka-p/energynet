#!/usr/bin/env node
// Headless Node driver for the link-level policy-study engine (etxPolicySim.js).
// Reads a JSON spec list and writes golden summaries + voltage series to JSON.
// Never imports directly from archive/; pass --src pointing to a scratch copy of digital-twin/src.

import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

function parseArgs(argv) {
  const args = {};
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k.startsWith("--")) {
      args[k.slice(2)] = argv[++i];
    }
  }
  if (!args.src || !args.spec || !args.out) {
    console.error("Usage: node oracle/linklevel.mjs --src <scratch-src-dir> --spec <specs.json> --out <golden.json>");
    process.exit(2);
  }
  return args;
}

function pickSummary(s) {
  if (!s) return null;
  return {
    duration: s.duration,
    eHarvested: s.eHarvested,
    eLocal: s.eLocal,
    eEtxSent: s.eEtxSent,
    eEtxReceived: s.eEtxReceived,
    eWasted: s.eWasted,
    eUtilized: s.eUtilized,
    eAccumulated: s.eAccumulated,
    outageCount: s.outageCount,
    outageTime: s.outageTime,
    outagePct: s.outagePct,
    firstOutageT: s.firstOutageT,
    dataSlots: s.dataSlots,
    dataMissed: s.dataMissed,
    etxBursts: s.etxBursts,
    vMean: s.vMean,
    vStd: s.vStd,
    vLo: s.vLo,
    vHi: s.vHi,
    avgIllum: s.avgIllum,
    avgIllumEff: s.avgIllumEff,
    illumGainPct: s.illumGainPct,
  };
}

function pickSeries(arr, stride = 1) {
  if (!arr || !arr.length) return { t: [], v: [] };
  const t = [];
  const v = [];
  for (let i = 0; i < arr.length; i += stride) {
    t.push(arr[i].t);
    v.push(arr[i].v);
  }
  return { t, v };
}

async function main() {
  const args = parseArgs(process.argv);
  const srcDir = path.resolve(args.src);
  const etxMod = await import(pathToFileURL(path.join(srcDir, "etxPolicySim.js")).href);
  const geomMod = await import(pathToFileURL(path.join(srcDir, "multiHopGeometry.js")).href);

  const specs = JSON.parse(fs.readFileSync(args.spec, "utf8"));
  const outCases = [];

  for (const item of specs) {
    const oapFluxLm = item.oapFluxLm ?? 10500;
    geomMod.setOapFluxLm(oapFluxLm);

    const params = { ...item.params };
    let resolvedRPsn = params.overrideRPsn;
    if (resolvedRPsn == null && item.psnTargetLx != null) {
      const sol = geomMod.solveOffsetForIllum(params.oapHalfAngleDeg, item.psnTargetLx);
      resolvedRPsn = sol.r;
      params.overrideRPsn = resolvedRPsn;
    }

    const kind = item.kind || "runPolicyStudy";
    let result;
    if (kind === "runPolicyStudy") {
      const r = await etxMod.runPolicyStudy(params);
      const stride = item.traceStride ?? 1;
      const ssnSer = pickSeries(r.series?.ssn, stride);
      const psnSer = pickSeries(r.series?.psn, stride);
      const ernSer = pickSeries(r.series?.ern, stride);
      result = {
        ssn: pickSummary(r.ssnSummary),
        psn: pickSummary(r.psnSummary),
        ern: pickSummary(r.ernSummary),
        series_t: ssnSer.t,
        series_v_ssn: ssnSer.v,
        series_v_psn: psnSer.v,
        series_v_ern: ernSer.v,
      };
    } else if (kind === "findMaxSurvivableD") {
      const r = await etxMod.findMaxSurvivableD(params);
      result = {
        D: r.D,
        converged: r.converged,
        reason: r.reason ?? null,
        outagePct: r.outagePct ?? null,
      };
    } else {
      throw new Error(`Unknown kind: ${kind}`);
    }

    outCases.push({
      id: item.id,
      kind,
      oapFluxLm,
      psnTargetLx: item.psnTargetLx ?? null,
      resolvedRPsn,
      params,
      result,
    });
  }

  const payload = {
    meta: {
      generator: "oracle/linklevel.mjs",
      nodeVersion: process.version,
    },
    cases: outCases,
  };

  fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
  fs.writeFileSync(args.out, JSON.stringify(payload, null, 2) + "\n", "utf8");
  console.log(`Wrote ${outCases.length} link-level oracle cases to ${args.out}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
