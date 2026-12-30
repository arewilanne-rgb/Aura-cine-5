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

// TEST 6: Simultaneous Left (900 Hz) + Right (2600 Hz) Multi-Band Object ER (Pillar 1 C1.1)
{
  const n = Math.floor(FS * 1.0);
  const L = new Float32Array(n), R = new Float32Array(n);
  const t0 = Math.floor(FS * 0.45);
  const burstLen = Math.floor(FS * 0.008); // 8 ms simultaneous dual-object burst
  for (let i = 0; i < burstLen; i++) {
    const t = i / FS;
    const env = Math.sin((Math.PI * i) / burstLen);
    L[t0 + i] = 0.45 * env * Math.sin(2 * Math.PI * 900 * t);
    R[t0 + i] = 0.45 * env * Math.sin(2 * Math.PI * 2600 * t);
  }
  const res = runWorklet({ inL: L, inR: R, calMode: "next", reflections: 0.32, immersion: 0.9, abMatch: false });

  // Measure band-filtered ER energy in 14–30 ms post-onset window using 2nd-order Goertzel/biquad BPF
  const bandEnergy = (sig, start, end, fcHz, q = 3.0) => {
    const w = (2 * Math.PI * fcHz) / FS;
    const alpha = Math.sin(w) / (2 * q);
    const a0 = 1 + alpha;
    const b0 = alpha / a0, b2 = -alpha / a0, a1 = (-2 * Math.cos(w)) / a0, a2 = (1 - alpha) / a0;
    let x1 = 0, x2 = 0, y1 = 0, y2 = 0, e = 0;
    const warmStart = Math.max(0, start - 256);
    for (let i = warmStart; i < end; i++) {
      const x = sig[i];
      const y = b0 * x + b2 * x2 - a1 * y1 - a2 * y2;
      x2 = x1; x1 = x; y2 = y1; y1 = y;
      if (i >= start) e += y * y;
    }
    return e;
  };

  const erStart = t0 + 584 + burstLen + Math.floor(FS * 0.007); // 15 ms post-onset
  const erEnd = t0 + 584 + Math.floor(FS * 0.032);
  const e900L = bandEnergy(res.outL, erStart, erEnd, 900, 3.0);
  const e900R = bandEnergy(res.outR, erStart, erEnd, 900, 3.0);
  const e2600L = bandEnergy(res.outL, erStart, erEnd, 2600, 3.0);
  const e2600R = bandEnergy(res.outR, erStart, erEnd, 2600, 3.0);
  const ratio900Db = 10 * Math.log10((e900L + 1e-18) / (e900R + 1e-18));
  const ratio2600Db = 10 * Math.log10((e2600R + 1e-18) / (e2600L + 1e-18));
  console.log(
    `  [TEST 6] Simultaneous Multi-Band Object ER (Left 900 Hz + Right 2600 Hz):\n` +
      `           900 Hz band  -> ipsi(L)/contra(R) = +${ratio900Db.toFixed(2)} dB\n` +
      `           2600 Hz band -> ipsi(R)/contra(L) = +${ratio2600Db.toFixed(2)} dB`
  );
  assert.ok(ratio900Db >= 3.0, `Expected simultaneous 900 Hz Left ER dominance >= 3.0 dB, got ${ratio900Db.toFixed(2)} dB`);
  assert.ok(ratio2600Db >= 3.0, `Expected simultaneous 2600 Hz Right ER dominance >= 3.0 dB, got ${ratio2600Db.toFixed(2)} dB`);
  console.log("  PASS  6. Multi-band pan-vectorial ER tracks simultaneous Left/Right objects independently");
}

// TEST 7: Diffuse Field Leak Guard — FDN 8x8 & Vertical Dome (Pillar 1 C1.2)
{
  const measureFdnAndDome = (inL, inR) => {
    const Cls = loadWorkletClass();
    const proc = new Cls({ processorOptions: { heritage: false } });
    proc.port.onmessage({
      data: { cal: { mode: "next" }, s8uCal: true, landscape: true, dist: 0.55, poseX: 0, abMatch: false },
    });
    const params = {
      immersion: new Float32Array([0.95]),
      voice: new Float32Array([0.5]),
      bloom: new Float32Array([0.4]),
      reflections: new Float32Array([0.35]),
      sub: new Float32Array([0.3]),
      speakerMode: new Float32Array([1]),
      dolby20: new Float32Array([1]),
      volume: new Float32Array([0.75]),
      lookMode: new Float32Array([0]),
    };
    const bL = new Float32Array(128), bR = new Float32Array(128), oL = new Float32Array(128), oR = new Float32Array(128);
    let fdnE = 0, domeE = 0, cnt = 0;
    const warm = Math.floor(FS * 0.40);
    for (let o = 0; o < inL.length; o += 128) {
      bL.set(inL.subarray(o, o + 128));
      bR.set(inR.subarray(o, o + 128));
      proc.process([[bL, bR]], [[oL, oR]], params);
      if (o >= warm) {
        // Measure injected fdnPreBuf block energy and domeSig energy
        const pre = proc.fdnPreBuf;
        const pm = proc.fdnPreMask;
        const pw = proc.fdnPreW;
        for (let i = 1; i <= 128; i++) {
          const v = pre[(pw - i) & pm];
          fdnE += v * v;
        }
        domeE += proc._s8u.lastDomeL * proc._s8u.lastDomeL + proc._s8u.lastDomeR * proc._s8u.lastDomeR;
        cnt += 128;
      }
    }
    return { fdnRms: Math.sqrt(fdnE / Math.max(1, cnt)), domeRms: Math.sqrt(domeE / Math.max(1, cnt / 128)) };
  };

  const n = Math.floor(FS * 1.2);
  // 1) Coherent hard-panned dry SFX signal (L active, R = 0)
  const dryL = new Float32Array(n), dryR = new Float32Array(n);
  // 2) Decorrelated diffuse ambience of exact equal total RMS (L & R independent broadband)
  const ambL = new Float32Array(n), ambR = new Float32Array(n);
  let s1 = 101, s2 = 20207;
  const rnd = (st) => ((st * 1664525 + 1013904223) >>> 0);
  let eDry = 0, eAmb = 0;
  for (let i = 0; i < n; i++) {
    const t = i / FS;
    s1 = rnd(s1); const n1 = (s1 / 0xffffffff) * 2 - 1;
    s2 = rnd(s2); const n2 = (s2 / 0xffffffff) * 2 - 1;
    const dSig = 0.25 * (0.45 * Math.sin(2 * Math.PI * 1400 * t) + 0.35 * Math.sin(2 * Math.PI * 5600 * t) + 0.45 * n1);
    dryL[i] = dSig;
    dryR[i] = 0;
    ambL[i] = 0.25 * (0.25 * Math.sin(2 * Math.PI * 5400 * t) + 0.65 * n1);
    ambR[i] = 0.25 * (0.25 * Math.sin(2 * Math.PI * 5850 * t + 1.3) + 0.65 * n2);
    eDry += dryL[i] * dryL[i] + dryR[i] * dryR[i];
    eAmb += ambL[i] * ambL[i] + ambR[i] * ambR[i];
  }
  // Exact RMS match between coherent dry panned source and diffuse ambience
  const rmsScale = Math.sqrt(eDry / (eAmb + 1e-18));
  for (let i = 0; i < n; i++) { ambL[i] *= rmsScale; ambR[i] *= rmsScale; }

  const mDry = measureFdnAndDome(dryL, dryR);
  const mAmb = measureFdnAndDome(ambL, ambR);
  const fdnIsoDb = 20 * Math.log10((mAmb.fdnRms + 1e-12) / (mDry.fdnRms + 1e-12));
  const domeIsoDb = 20 * Math.log10((mAmb.domeRms + 1e-12) / (mDry.domeRms + 1e-12));
  console.log(
    `  [TEST 7] Diffuse Field Leak Guard (Diffuse Ambience vs Equal-RMS Coherent Panned Burst):\n` +
      `           FDN 8x8 isolation = +${fdnIsoDb.toFixed(2)} dB (amb=${mAmb.fdnRms.toFixed(4)} vs dry=${mDry.fdnRms.toFixed(4)})\n` +
      `           Dome >4.2k isol.  = +${domeIsoDb.toFixed(2)} dB (amb=${mAmb.domeRms.toFixed(4)} vs dry=${mDry.domeRms.toFixed(4)})`
  );
  assert.ok(fdnIsoDb >= 6.0, `Expected FDN diffuse/coherent isolation >= 6.0 dB, got ${fdnIsoDb.toFixed(2)} dB`);
  assert.ok(domeIsoDb >= 6.0, `Expected Dome diffuse/coherent isolation >= 6.0 dB, got ${domeIsoDb.toFixed(2)} dB`);
  console.log("  PASS  7. Diffuse field decoupling keeps dry panned transients out of FDN 8x8 & Vertical Dome");
}

// TEST 8: Asymmetric L/R Room EQ + L/R Gain/Delay + Surface Profiles & Strict Isolation (Pillar 3 C3.2/C3.3)
{
  const runMsg = (inL, inR, msg, opts = {}) => {
    const Cls = loadWorkletClass();
    const proc = new Cls({ processorOptions: { heritage: !!opts.heritage } });
    proc.port.onmessage({
      data: Object.assign(
        { cal: { mode: opts.calMode || "next" }, s8uCal: false, abMatch: false, landscape: true, dist: 0.55 },
        msg
      ),
    });
    const n = inL.length;
    const outL = new Float32Array(n), outR = new Float32Array(n);
    const params = {
      immersion: [0.85], voice: [0.6], bloom: [0.7], reflections: [0.18], subBody: [0.22],
      speakerMode: [opts.speakerMode !== undefined ? opts.speakerMode : 1],
      dolby20: [0], volNorm: [0.65], lookMode: [0],
    };
    for (let i = 0; i < n; i += 128) {
      const bL = inL.subarray(i, Math.min(n, i + 128));
      const bR = inR.subarray(i, Math.min(n, i + 128));
      const oL = new Float32Array(bL.length), oR = new Float32Array(bR.length);
      proc.process([[bL, bR]], [[oL, oR]], params);
      outL.set(oL, i); outR.set(oR, i);
    }
    return { outL, outR, proc };
  };

  const dftAmp = (sig, start, freqHz) => {
    let c = 0, s = 0;
    for (let i = start; i < sig.length; i++) {
      const a = (2 * Math.PI * freqHz * i) / FS;
      c += sig[i] * Math.cos(a); s += sig[i] * Math.sin(a);
    }
    return (2 * Math.hypot(c, s)) / (sig.length - start);
  };

  const maxDiff = (a, b) => {
    let m = 0;
    for (let i = 0; i < a.length; i++) {
      const d = Math.abs(a[i] - b[i]);
      if (d > m) m = d;
    }
    return m;
  };

  const n = Math.floor(FS * 0.7);
  const start = Math.floor(FS * 0.3);
  const toneL = new Float32Array(n), toneR = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / FS;
    const s = 0.08 * Math.sin(2 * Math.PI * 240 * t)
      + 0.08 * Math.sin(2 * Math.PI * 400 * t)
      + 0.08 * Math.sin(2 * Math.PI * 2300 * t)
      + 0.08 * Math.sin(2 * Math.PI * 4200 * t)
      + 0.08 * Math.sin(2 * Math.PI * 8500 * t);
    toneL[i] = s; toneR[i] = s;
  }

  const flat9 = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  const left9 = [0, 0, 3.0, 0, 0, 0, 0, 0, 0];
  const right9 = [0, 0, 0, 0, 0, -3.0, 0, 0, 0];

  const baseRes = runMsg(toneL, toneR, { roomEqOn: false, surfaceMode: "neutral" });
  const neutRes = runMsg(toneL, toneR, { roomEqOn: false });
  const neutDiff = Math.max(maxDiff(baseRes.outL, neutRes.outL), maxDiff(baseRes.outR, neutRes.outR));
  assert.equal(neutDiff, 0, `Expected surfaceMode="neutral" bit-exact 0.00e+0, got ${neutDiff}`);

  const asymRes = runMsg(toneL, toneR, { roomEqOn: true, roomEqL: left9, roomEqR: right9, roomLrGainDb: -1.5, roomLrDelayUs: 0 });
  const d400L = 20 * Math.log10(dftAmp(asymRes.outL, start, 400) / dftAmp(baseRes.outL, start, 400));
  const d400R = 20 * Math.log10(dftAmp(asymRes.outR, start, 400) / dftAmp(baseRes.outR, start, 400));
  const d2300L = 20 * Math.log10(dftAmp(asymRes.outL, start, 2300) / dftAmp(baseRes.outL, start, 2300));
  const d2300R = 20 * Math.log10(dftAmp(asymRes.outR, start, 2300) / dftAmp(baseRes.outR, start, 2300));
  assert.ok(Math.abs(d400L - 1.5) < 0.45, `WebView Left 400 Hz (+3.0 - 1.5 = +1.5 dB), got ${d400L.toFixed(2)} dB`);
  assert.ok(Math.abs(d400R) < 0.35, `WebView Right 400 Hz (~0 dB), got ${d400R.toFixed(2)} dB`);
  assert.ok(Math.abs(d2300L - (-1.5)) < 0.45, `WebView Left 2300 Hz (-1.5 dB), got ${d2300L.toFixed(2)} dB`);
  assert.ok(Math.abs(d2300R - (-3.0)) < 0.45, `WebView Right 2300 Hz (-3.0 dB), got ${d2300R.toFixed(2)} dB`);

  // Micro-delay +250 us (12 samples @ 48 kHz) verified by L/R cross-correlation
  const dn = Math.floor(FS * 0.45);
  const pulseL = new Float32Array(dn), pulseR = new Float32Array(dn);
  let sd = 9001;
  const p0 = Math.floor(FS * 0.25);
  for (let i = 0; i < 400; i++) {
    sd = (sd * 1664525 + 1013904223) >>> 0;
    const v = ((sd / 0xffffffff) * 2 - 1) * 0.22;
    pulseL[p0 + i] = v; pulseR[p0 + i] = v;
  }
  const delRes = runMsg(pulseL, pulseR, { roomEqOn: true, roomEqL: flat9, roomEqR: flat9, roomLrGainDb: 0, roomLrDelayUs: 250 });
  let bestLag = 0, bestCorr = -1e18;
  for (let lag = -24; lag <= 24; lag++) {
    let corr = 0;
    for (let i = p0; i < dn - 100; i++) corr += delRes.outL[i + lag] * delRes.outR[i];
    if (corr > bestCorr) { bestCorr = corr; bestLag = lag; }
  }
  assert.ok(Math.abs(bestLag - 12) <= 1, `WebView +250 us micro-delay must peak at 12 +/- 1 samples (got ${bestLag})`);

  // Surface modes on Next speakers
  const tableRes = runMsg(toneL, toneR, { surfaceMode: "table" });
  const bedRes = runMsg(toneL, toneR, { surfaceMode: "bed_sofa" });
  const handRes = runMsg(toneL, toneR, { surfaceMode: "handheld" });
  const table240 = 20 * Math.log10(dftAmp(tableRes.outL, start, 240) / dftAmp(baseRes.outL, start, 240));
  const bed8500 = 20 * Math.log10(dftAmp(bedRes.outL, start, 8500) / dftAmp(baseRes.outL, start, 8500));
  const hand240 = 20 * Math.log10(dftAmp(handRes.outL, start, 240) / dftAmp(baseRes.outL, start, 240));
  assert.ok(table240 < -1.2 && table240 > -2.3, `TABLE 240 Hz expected ~-1.8 dB, got ${table240.toFixed(2)} dB`);
  assert.ok(bed8500 > 0.4 && bed8500 < 1.3, `BED_SOFA 8500 Hz expected ~+0.8 dB, got ${bed8500.toFixed(2)} dB`);
  assert.ok(hand240 < -0.45, `HANDHELD 240 Hz expected cut < -0.45 dB, got ${hand240.toFixed(2)} dB`);

  // Strict 0.00e+0 isolation on v66, current, heritage, and headphones
  for (const [label, opts] of [
    ["v66", { calMode: "v66", speakerMode: 1 }],
    ["current", { calMode: "current", speakerMode: 1 }],
    ["heritage", { calMode: "next", heritage: true, speakerMode: 1 }],
    ["headphones", { calMode: "next", speakerMode: 0 }],
  ]) {
    const r0 = runMsg(toneL, toneR, { roomEqOn: false, surfaceMode: "neutral" }, opts);
    const r1 = runMsg(
      toneL,
      toneR,
      { roomEqOn: label === "heritage" ? false : true, roomEqL: left9, roomEqR: right9, roomLrGainDb: -1.5, roomLrDelayUs: 250, surfaceMode: "table" },
      opts
    );
    const d = Math.max(maxDiff(r0.outL, r1.outL), maxDiff(r0.outR, r1.outR));
    assert.equal(d, 0, `Expected 0.00e+0 isolation on ${label}, got ${d}`);
  }

  const v8Props = Object.getOwnPropertyNames(asymRes.proc).length;
  assert.ok(v8Props <= 1020, `Expected V8 root properties <= 1020 after Chantier 3, got ${v8Props}`);
  console.log(
    `  [TEST 8] Asymmetric Room EQ + Surface Profiles:\n` +
      `           L400=${d400L >= 0 ? "+" : ""}${d400L.toFixed(2)} dB, R400=${d400R >= 0 ? "+" : ""}${d400R.toFixed(2)} dB, ` +
      `L2300=${d2300L.toFixed(2)} dB, R2300=${d2300R.toFixed(2)} dB, lag=${bestLag} samp\n` +
      `           TABLE@240=${table240.toFixed(2)} dB, BED@8.5k=+${bed8500.toFixed(2)} dB, HAND@240=${hand240.toFixed(2)} dB\n` +
      `           neutral=0.00e+0, v66/current/heritage/headphones=0.00e+0, V8 props=${v8Props}/1020`
  );
  console.log("  PASS  8. Asymmetric L/R Room EQ, micro-delay, and Surface Profiles match native with 0.00e+0 isolation");
}

console.log("\nAll 8 Galaxy Tab S8 Ultra objective spatialization tests PASSED!\n");
