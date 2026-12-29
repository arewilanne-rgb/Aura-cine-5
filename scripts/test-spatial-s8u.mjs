#!/usr/bin/env node
/**
 * Aura Ciné 5 — Objective Spatialization Verification Suite (Galaxy Tab S8 Ultra)
 *
 * 5 quantitative acoustic tests covering P0 + P1 + P2:
 *   1. 2x2 Stereo-Dipole binaural separation (350–1400 Hz) & sweet-spot comb ripple (2.0–3.5 kHz) at 0 / ±4 / ±6 cm
 *   2. Time-stamped directional Early Reflections (ipsilateral vs contralateral ER in 12–28 ms window)
 *   3. Band-limited IACC_E (180–1200 Hz) on wide music (ASW) vs centered voice (mono lock < 1e-5)
 *   4. Portrait geometry (spkHalf=0.078 m, xtcTauUs in 65–95 µs, zero metallic comb ripple)
 *   5. Simultaneous explosion + wide SFX stability (2-stage gainShare: shareGeo > shareAmb, TP <= -0.90 dBTP, V8 props <= 1020)
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const ROOT = process.cwd();
const FS = 48000;
const C_SOUND = 343.0;
const HEAD_A = 0.0875;

function loadWorkletClass() {
  const src = fs
    .readFileSync(path.join(ROOT, "app/src/main/assets/aura/03-worklet-immersion.js"), "utf8")
    .replace(/\n`;\s*$/, "");
  let Cls = null;
  const sandbox = {
    sampleRate: FS,
    F_IMM: 1,
    AudioWorkletProcessor: class {
      constructor() {
        this.port = { onmessage: null, postMessage() {} };
      }
    },
    registerProcessor: (name, cls) => {
      if (name === "traversee-immersion") Cls = cls;
    },
    Math,
    Float32Array,
    Float64Array,
    Uint8Array,
    Uint16Array,
    Int8Array,
    Int32Array,
    Array,
    Number,
    isFinite,
    isNaN,
    console,
  };
  vm.runInNewContext(src, sandbox);
  assert.ok(Cls, "Failed to load TraverseeImmersionWorklet");
  return Cls;
}

function runWorklet({
  inL,
  inR,
  calMode = "next",
  speakerMode = 1,
  landscape = true,
  s8uCal = true,
  abMatch = false,
  immersion = 0.85,
  voice = 0.6,
  bloom = 0.7,
  reflections = 0.22,
  subBody = 0.24,
  volNorm = 0.65,
  dist = 0.55,
  poseX = 0,
}) {
  const Cls = loadWorkletClass();
  const proc = new Cls({ processorOptions: { heritage: false } });
  proc.port.onmessage({
    data: {
      cal: { mode: calMode },
      abMatch,
      s8uCal,
      landscape,
      dist,
      poseX,
    },
  });
  const n = inL.length;
  const outL = new Float32Array(n);
  const outR = new Float32Array(n);
  const params = {
    immersion: [immersion],
    voice: [voice],
    bloom: [bloom],
    reflections: [reflections],
    subBody: [subBody],
    speakerMode: [speakerMode],
    dolby20: [0],
    volNorm: [volNorm],
    lookMode: [0],
  };
  for (let i = 0; i < n; i += 128) {
    const len = Math.min(128, n - i);
    const bInL = new Float32Array(128);
    const bInR = new Float32Array(128);
    bInL.set(inL.subarray(i, i + len));
    bInR.set(inR.subarray(i, i + len));
    const bOutL = new Float32Array(128);
    const bOutR = new Float32Array(128);
    proc.process([[bInL, bInR]], [[bOutL, bOutR]], params);
    outL.set(bOutL.subarray(0, len), i);
    outR.set(bOutR.subarray(0, len), i);
  }
  return { proc, outL, outR };
}

// Physical 2x2 Woodworth + Brown-Duda spherical head + tablet baffle acoustic plant
function evalBinauralPlant(hL, hR, spkHalf, d, hx, baffleUs) {
  const K = hL.length;
  const inv2w0 = HEAD_A / (2 * C_SOUND);
  const twoPi = 2 * Math.PI, halfPi = Math.PI * 0.5, thMax = 150 * Math.PI / 180;
  const tref = d / C_SOUND;
  const dx0 = -spkHalf - hx, dx1 = spkHalf - hx;
  const r0 = Math.hypot(dx0, d), r1 = Math.hypot(dx1, d);
  const az0 = Math.atan2(dx0, d), az1 = Math.atan2(dx1, d);
  const mkTh = (az, ear) => { let th = Math.abs((ear ? halfPi : -halfPi) - az); if (th > Math.PI) th = twoPi - th; return th; };
  const lag = (th) => (th < halfPi ? -(HEAD_A / C_SOUND) * Math.cos(th) : (HEAD_A / C_SOUND) * (th - halfPi));
  const th00 = mkTh(az0, 0), th01 = mkTh(az1, 0), th10 = mkTh(az0, 1), th11 = mkTh(az1, 1);
  const al00 = 1.05 + 0.95 * Math.cos((Math.min(th00, thMax) / thMax) * Math.PI);
  const al01 = 1.05 + 0.95 * Math.cos((Math.min(th01, thMax) / thMax) * Math.PI);
  const al10 = 1.05 + 0.95 * Math.cos((Math.min(th10, thMax) / thMax) * Math.PI);
  const al11 = 1.05 + 0.95 * Math.cos((Math.min(th11, thMax) / thMax) * Math.PI);
  const t00 = r0 / C_SOUND + lag(th00) - tref, g00 = d / r0;
  const t01 = r1 / C_SOUND + lag(th01) - tref + baffleUs * 1e-6, g01 = d / r1;
  const t10 = r0 / C_SOUND + lag(th10) - tref + baffleUs * 1e-6, g10 = d / r0;
  const t11 = r1 / C_SOUND + lag(th11) - tref, g11 = d / r1;

  const evalFir = (h, f) => {
    const w = twoPi * f / FS;
    let re = 0, im = 0;
    for (let k = 0; k < K; k++) {
      re += h[k] * Math.cos(w * k);
      im -= h[k] * Math.sin(w * k);
    }
    return [re, im];
  };
  const evalH = (al, g, tau, f) => {
    const w = twoPi * f, x = w * inv2w0, x2 = x * x, invDd = 1 / (1 + x2);
    const hr = (1 + al * x2) * invDd, hi = (al * x - x) * invDd;
    const cs = Math.cos(w * tau), sn = -Math.sin(w * tau);
    return [g * (hr * cs - hi * sn), g * (hr * sn + hi * cs)];
  };

  let sepSum = 0, sepCnt = 0;
  let minEarDb = 1e9, maxEarDb = -1e9;
  for (let f = 200; f <= 3500; f += 25) {
    const [dLre, dLim] = evalFir(hL, f);
    const [dRre, dRim] = evalFir(hR, f);
    const [h00Re, h00Im] = evalH(al00, g00, t00, f);
    const [h01Re, h01Im] = evalH(al01, g01, t01, f);
    const [h10Re, h10Im] = evalH(al10, g10, t10, f);
    const [h11Re, h11Im] = evalH(al11, g11, t11, f);
    // Input L=1, R=0 -> Mid=0.5, Side=+0.5 -> OutL = 1 + 0.5*dL, OutR = -0.5*dR
    const oLre = 1 + 0.5 * dLre, oLim = 0.5 * dLim;
    const oRre = -0.5 * dRre, oRim = -0.5 * dRim;
    // Ear L = H00*OutL + H01*OutR ; Ear R = H10*OutL + H11*OutR
    const eLre = (h00Re * oLre - h00Im * oLim) + (h01Re * oRre - h01Im * oRim);
    const eLim = (h00Re * oLim + h00Im * oLre) + (h01Re * oRim + h01Im * oRre);
    const eRre = (h10Re * oLre - h10Im * oLim) + (h11Re * oRre - h11Im * oRim);
    const eRim = (h10Re * oLim + h10Im * oLre) + (h11Re * oRim + h11Im * oRre);
    const magL = Math.hypot(eLre, eLim) + 1e-12;
    const magR = Math.hypot(eRre, eRim) + 1e-12;
    const sepDb = 20 * Math.log10(magL / magR);
    if (f >= 350 && f <= 1400) {
      sepSum += sepDb;
      sepCnt++;
    }
    if (f >= 2000 && f <= 3500) {
      const magH00 = Math.hypot(h00Re, h00Im) + 1e-12;
      const dbRel = 20 * Math.log10(magL / magH00);
      if (dbRel < minEarDb) minEarDb = dbRel;
      if (dbRel > maxEarDb) maxEarDb = dbRel;
    }
  }
  return { sepDb: sepSum / sepCnt, ripple20_35Db: maxEarDb - minEarDb };
}

// Band-limited 180–1200 Hz IACC_E (max normalized cross-correlation for |tau| <= 1.0 ms)
function computeIaccBand(L, R, start, end, fLo = 180, fHi = 1200) {
  const n = end - start;
  const fL = new Float64Array(n);
  const fR = new Float64Array(n);
  const aHp = Math.exp(-2 * Math.PI * fLo / FS);
  const aLp = 1 - Math.exp(-2 * Math.PI * fHi / FS);
  let hpL = 0, hpR = 0, lpL = 0, lpR = 0, prevL = 0, prevR = 0;
  for (let i = 0; i < n; i++) {
    const xL = L[start + i], xR = R[start + i];
    hpL = aHp * (hpL + xL - prevL); prevL = xL;
    hpR = aHp * (hpR + xR - prevR); prevR = xR;
    lpL += aLp * (hpL - lpL);
    lpR += aLp * (hpR - lpR);
    fL[i] = lpL;
    fR[i] = lpR;
  }
  const maxLag = Math.round(0.001 * FS); // ±1 ms
  let eL = 0, eR = 0;
  for (let i = maxLag; i < n - maxLag; i++) {
    eL += fL[i] * fL[i];
    eR += fR[i] * fR[i];
  }
  const denom = Math.sqrt(eL * eR) + 1e-24;
  let maxCorr = 0;
  for (let lag = -maxLag; lag <= maxLag; lag++) {
    let cross = 0;
    for (let i = maxLag; i < n - maxLag; i++) {
      cross += fL[i] * fR[i + lag];
    }
    const c = Math.abs(cross) / denom;
    if (c > maxCorr) maxCorr = c;
  }
  return maxCorr;
}

// 4x True-Peak estimate (dBTP)
function measureTruePeakDb(L, R, start = 0) {
  let maxV = 0;
  for (let ch of [L, R]) {
    for (let i = Math.max(2, start); i < ch.length - 2; i++) {
      const xm1 = ch[i - 1], x0 = ch[i], x1 = ch[i + 1], x2 = ch[i + 2];
      const a0 = Math.abs(x0);
      if (a0 > maxV) maxV = a0;
      for (const t of [0.25, 0.5, 0.75]) {
        const c1 = 0.5 * (x1 - xm1);
        const c2 = xm1 - 2.5 * x0 + 2 * x1 - 0.5 * x2;
        const c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1);
        const v = Math.abs(((c3 * t + c2) * t + c1) * t + x0);
        if (v > maxV) maxV = v;
      }
    }
  }
  return 20 * Math.log10(maxV + 1e-12);
}

console.log("\n=== Aura Ciné 5 — Objective Spatialization Verification (Galaxy Tab S8 Ultra) ===\n");

// TEST 1: 2x2 Stereo-Dipole separation & sweet-spot comb ripple (Landscape 0.163 m)
{
  const Cls = loadWorkletClass();
  const proc = new Cls({ processorOptions: { heritage: false } });
  proc.port.onmessage({ data: { cal: { mode: "next" }, s8uCal: true, landscape: true, dist: 0.55, poseX: 0 } });
  proc._buildXtcStereoDipole(0.55, 0, 0.163, 0, true);
  const { hL, hR } = proc._xtcSd;
  const r0 = evalBinauralPlant(hL, hR, 0.163, 0.55, 0.0, 16);
  const r4p = evalBinauralPlant(hL, hR, 0.163, 0.55, 0.04, 16);
  const r4m = evalBinauralPlant(hL, hR, 0.163, 0.55, -0.04, 16);
  const r6p = evalBinauralPlant(hL, hR, 0.163, 0.55, 0.06, 16);
  const sep4 = 0.5 * (r4p.sepDb + r4m.sepDb);
  const rip4 = Math.max(r4p.ripple20_35Db, r4m.ripple20_35Db);
  console.log(
    `  [TEST 1] Landscape 0.163m XTC 2x2 Plant (vs H00):\n` +
      `           0cm:  sep=${r0.sepDb.toFixed(2)} dB, combRipple(2-3.5k)=${r0.ripple20_35Db.toFixed(2)} dB\n` +
      `           ±4cm: sep=${sep4.toFixed(2)} dB, maxCombRipple=${rip4.toFixed(2)} dB\n` +
      `           +6cm: sep=${r6p.sepDb.toFixed(2)} dB, combRipple=${r6p.ripple20_35Db.toFixed(2)} dB`
  );
  assert.ok(r0.sepDb >= 8.0, `Expected 0cm separation >= 8.0 dB, got ${r0.sepDb.toFixed(2)}`);
  assert.ok(sep4 >= 7.0, `Expected ±4cm separation >= 7.0 dB, got ${sep4.toFixed(2)}`);
  assert.ok(r6p.sepDb >= 5.5, `Expected +6cm separation >= 5.5 dB, got ${r6p.sepDb.toFixed(2)}`);
  assert.ok(r0.ripple20_35Db <= 3.5, `Expected 0cm 2-3.5kHz comb ripple <= 3.5 dB, got ${r0.ripple20_35Db.toFixed(2)}`);
  assert.ok(rip4 <= 3.8, `Expected ±4cm 2-3.5kHz comb ripple <= 3.8 dB, got ${rip4.toFixed(2)}`);
  console.log("  PASS  1. Landscape 2x2 Stereo-Dipole separation & sweet-spot comb ripple");
}

// TEST 2: Directional Time-Stamped Early Reflections (Left vs Right panned impulse)
{
  const makePannedBurst = (side) => {
    const n = Math.floor(FS * 1.0);
    const L = new Float32Array(n), R = new Float32Array(n);
    const t0 = Math.floor(FS * 0.45);
    const burstLen = Math.floor(FS * 0.006); // 6 ms crisp transient burst
    let seed = 1337;
    for (let i = 0; i < burstLen; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const noise = ((seed / 0xffffffff) * 2 - 1);
      const t = i / FS;
      const env = Math.sin((Math.PI * i) / burstLen);
      const sig = 0.50 * env * (0.55 * Math.sin(2 * Math.PI * 1100 * t) + 0.35 * Math.sin(2 * Math.PI * 2400 * t) + 0.45 * noise);
      if (side === "L") L[t0 + i] = sig;
      else R[t0 + i] = sig;
    }
    return { L, R, t0, burstLen };
  };

  // Latency of Next worklet: vfN (512) + laLen (72) = 584 samples (~12.17 ms)
  const measureErRatioDb = (side) => {
    const { L, R, t0, burstLen } = makePannedBurst(side);
    const res = runWorklet({ inL: L, inR: R, calMode: "next", reflections: 0.32, immersion: 0.9, abMatch: false });
    const erStart = t0 + 584 + burstLen + Math.floor(FS * 0.008); // 14 ms post-onset (8 ms after 6 ms burst end)
    const erEnd = t0 + 584 + Math.floor(FS * 0.030); // up to 30 ms post-onset (covers tGeo1/2 & tRear1/3)
    let eL = 0, eR = 0;
    for (let i = erStart; i < erEnd; i++) {
      eL += res.outL[i] * res.outL[i];
      eR += res.outR[i] * res.outR[i];
    }
    const ipsi = side === "L" ? eL : eR;
    const contra = side === "L" ? eR : eL;
    return { ratioDb: 10 * Math.log10((ipsi + 1e-18) / (contra + 1e-18)), ipsiRms: Math.sqrt(ipsi / (erEnd - erStart)), resPan: res.proc._s8u.resPan };
  };

  const left = measureErRatioDb("L");
  const right = measureErRatioDb("R");
  console.log(
    `  [TEST 2] Directional ER (14–30 ms post-onset window):\n` +
      `           Left burst  -> ipsi(L)/contra(R) = +${left.ratioDb.toFixed(2)} dB (rms=${left.ipsiRms.toFixed(4)})\n` +
      `           Right burst -> ipsi(R)/contra(L) = +${right.ratioDb.toFixed(2)} dB (rms=${right.ipsiRms.toFixed(4)})`
  );
  assert.ok(left.ratioDb >= 3.0, `Expected Left burst ipsilateral ER dominance >= 3.0 dB, got ${left.ratioDb.toFixed(2)} dB`);
  assert.ok(right.ratioDb >= 3.0, `Expected Right burst ipsilateral ER dominance >= 3.0 dB, got ${right.ratioDb.toFixed(2)} dB`);
  console.log("  PASS  2. Directional time-stamped Early Reflections track Left/Right panning");
}

// TEST 3: IACC_E (180–1200 Hz) on wide music (ASW) vs centered voice (mono lock < 1e-5)
{
  const n = Math.floor(FS * 2.0);
  // Realistic orchestral stereo music (180–1200 Hz strings/brass/woodwinds, dry IACC_E ~ 0.68)
  const mL = new Float32Array(n), mR = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / FS;
    const swell = 0.72 + 0.28 * Math.sin(2 * Math.PI * 0.45 * t);
    const pad =
      0.18 * Math.sin(2 * Math.PI * 220 * t) +
      0.14 * Math.sin(2 * Math.PI * 330 * t + 0.5) +
      0.11 * Math.sin(2 * Math.PI * 523 * t + 1.1) +
      0.07 * Math.sin(2 * Math.PI * 784 * t + 0.2);
    const leftInst =
      0.09 * Math.sin(2 * Math.PI * 247 * t + 0.3) +
      0.08 * Math.sin(2 * Math.PI * 440 * t + 1.4) +
      0.06 * Math.sin(2 * Math.PI * 880 * t + 2.1);
    const rightInst =
      0.09 * Math.sin(2 * Math.PI * 293 * t + 1.7) +
      0.08 * Math.sin(2 * Math.PI * 659 * t + 0.8) +
      0.06 * Math.sin(2 * Math.PI * 1046 * t + 2.6);
    mL[i] = swell * (pad + leftInst);
    mR[i] = swell * (pad + rightInst);
  }
  const dryIacc = computeIaccBand(mL, mR, Math.floor(FS * 0.7), n);
  const musRes = runWorklet({ inL: mL, inR: mR, calMode: "next", immersion: 0.85, reflections: 0.20, abMatch: false });
  const wetIacc = computeIaccBand(musRes.outL, musRes.outR, Math.floor(FS * 0.7), n);

  // Centered spoken voice (modulated 150–2600 Hz formants, strictly L === R)
  const vL = new Float32Array(n), vR = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / FS;
    const syll = 0.5 + 0.5 * Math.sin(2 * Math.PI * 3.8 * t);
    const f0 = 155 + 18 * Math.sin(2 * Math.PI * 2.1 * t);
    const v =
      0.18 *
      syll *
      (Math.sin(2 * Math.PI * f0 * t) +
        0.75 * Math.sin(2 * Math.PI * 2 * f0 * t + 0.4) +
        0.55 * Math.sin(2 * Math.PI * 5 * f0 * t + 1.1) +
        0.35 * Math.sin(2 * Math.PI * 11 * f0 * t + 2.0));
    vL[i] = v;
    vR[i] = v;
  }
  const vocRes = runWorklet({ inL: vL, inR: vR, calMode: "next", immersion: 0.85, reflections: 0.20, abMatch: false });
  const vocIacc = computeIaccBand(vocRes.outL, vocRes.outR, Math.floor(FS * 0.7), n);
  let maxMonoLeak = 0;
  for (let i = Math.floor(FS * 0.5); i < n; i++) {
    const diff = Math.abs(vocRes.outL[i] - vocRes.outR[i]);
    if (diff > maxMonoLeak) maxMonoLeak = diff;
  }

  console.log(
    `  [TEST 3] IACC_E (180–1200 Hz):\n` +
      `           Wide Music -> dry=${dryIacc.toFixed(4)} -> Aura Next=${wetIacc.toFixed(4)} (ASW delta=${(wetIacc - dryIacc).toFixed(4)})\n` +
      `           Centered Voice -> Aura Next=${vocIacc.toFixed(4)}, maxMonoLeak=${maxMonoLeak.toExponential(2)}`
  );
  assert.ok(wetIacc < 0.55 && wetIacc < dryIacc - 0.10, `Expected wide music IACC_E < 0.55 and lower than dry (${dryIacc.toFixed(4)}), got ${wetIacc.toFixed(4)}`);
  assert.ok(vocIacc > 0.99, `Expected centered voice IACC_E > 0.99, got ${vocIacc.toFixed(4)}`);
  assert.ok(maxMonoLeak < 1e-5, `Expected centered voice maxMonoLeak < 1e-5, got ${maxMonoLeak.toExponential(2)}`);
  console.log("  PASS  3. IACC_E (180–1200 Hz) widens orchestral ASW while keeping centered voice mono-locked");
}

// TEST 4: Portrait geometry (0.078 m, xtcTauUs 65–95 µs, clean comb ripple)
{
  const n = Math.floor(FS * 0.5);
  const L = new Float32Array(n), R = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / FS;
    L[i] = 0.2 * Math.sin(2 * Math.PI * 500 * t);
    R[i] = 0.2 * Math.cos(2 * Math.PI * 500 * t);
  }
  const res = runWorklet({ inL: L, inR: R, calMode: "next", landscape: false, s8uCal: true, dist: 0.55 });
  const tauUs = res.proc.xtcTauUs;
  const { hL, hR } = res.proc._xtcSd;
  const p0 = evalBinauralPlant(hL, hR, 0.078, 0.55, 0.0, 12);
  const p4 = evalBinauralPlant(hL, hR, 0.078, 0.55, 0.04, 12);
  console.log(
    `  [TEST 4] Portrait 0.078m:\n` +
      `           xtcTauUs=${tauUs.toFixed(1)} µs (target 65–95 µs)\n` +
      `           0cm: sep=${p0.sepDb.toFixed(2)} dB, ripple(2-3.5k)=${p0.ripple20_35Db.toFixed(2)} dB\n` +
      `           +4cm: sep=${p4.sepDb.toFixed(2)} dB, ripple=${p4.ripple20_35Db.toFixed(2)} dB`
  );
  assert.ok(tauUs >= 65 && tauUs <= 95, `Expected Portrait xtcTauUs in [65, 95] µs, got ${tauUs.toFixed(1)} µs`);
  assert.ok(p0.ripple20_35Db <= 2.5, `Expected Portrait 0cm comb ripple <= 2.5 dB, got ${p0.ripple20_35Db.toFixed(2)} dB`);
  assert.ok(p4.ripple20_35Db <= 3.5, `Expected Portrait +4cm comb ripple <= 3.5 dB, got ${p4.ripple20_35Db.toFixed(2)} dB`);
  console.log("  PASS  4. Portrait mode uses 0.078 m geometry (65–95 µs) with zero metallic comb ripple");
}

// TEST 5: Impact spatial stability (2-stage hierarchical gainShare: shareGeo > shareAmb, TP <= -0.90 dBTP, V8 props <= 1020)
{
  const n = Math.floor(FS * 1.5);
  const L = new Float32Array(n), R = new Float32Array(n);
  let seed = 4242;
  for (let i = 0; i < n; i++) {
    const t = i / FS;
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const n1 = (seed / 0xffffffff) * 2 - 1;
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const n2 = (seed / 0xffffffff) * 2 - 1;
    // Wide orchestral/SFX bed
    const bedL = 0.24 * Math.sin(2 * Math.PI * 520 * t) + 0.16 * Math.sin(2 * Math.PI * 1950 * t + 0.5) + 0.10 * n1;
    const bedR = 0.24 * Math.cos(2 * Math.PI * 520 * t) - 0.16 * Math.sin(2 * Math.PI * 1950 * t + 1.4) + 0.10 * n2;
    // Loud simultaneous impact explosion at t=0.65..0.95 s
    const boomEnv = t >= 0.65 && t <= 0.95 ? Math.exp(-(t - 0.65) * 8.0) : 0;
    const boom = 0.68 * boomEnv * (Math.sin(2 * Math.PI * 78 * t) + 0.55 * Math.sin(2 * Math.PI * 140 * t) + 0.35 * n1);
    L[i] = Math.max(-0.98, Math.min(0.98, bedL + boom));
    R[i] = Math.max(-0.98, Math.min(0.98, bedR + boom));
  }
  const res = runWorklet({ inL: L, inR: R, calMode: "next", immersion: 1.15, reflections: 0.35, abMatch: false });
  const shAmb = res.proc._s8u.shareMinAmb;
  const shGeo = res.proc._s8u.shareMinGeo;
  const tpDb = measureTruePeakDb(res.outL, res.outR, Math.floor(FS * 0.2));
  const ownProps = Object.getOwnPropertyNames(res.proc).length;
  console.log(
    `  [TEST 5] Explosion + Wide SFX Impact Stability:\n` +
      `           shareMinAmb=${shAmb.toFixed(4)} vs shareMinGeo=${shGeo.toFixed(4)} (delta=+${(shGeo - shAmb).toFixed(4)})\n` +
      `           maxTruePeak=${tpDb.toFixed(2)} dBTP (limit <= -0.90 dBTP)\n` +
      `           V8 own properties=${ownProps} (limit <= 1020)`
  );
  assert.ok(shGeo > shAmb + 0.08, `Expected 2-stage gainShare to duck diffuse first (shareMinGeo=${shGeo.toFixed(4)} > shareMinAmb=${shAmb.toFixed(4)} + 0.08)`);
  assert.ok(tpDb <= -0.90, `Expected True-Peak <= -0.90 dBTP, got ${tpDb.toFixed(2)} dBTP`);
  assert.ok(ownProps <= 1020, `Expected V8 fast properties <= 1020, got ${ownProps}`);
  console.log("  PASS  5. 2-stage hierarchical gainShare protects geometry during impacts with clean True-Peak & V8 budget");
}

console.log("\nAll 5 Galaxy Tab S8 Ultra objective spatialization tests PASSED!\n");
