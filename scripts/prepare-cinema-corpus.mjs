#!/usr/bin/env node
/**
 * prepare-cinema-corpus.mjs
 *
 * Prepares, normalizes (48 kHz PCM16 WAV), and verifies a zero-leakage cinema training &
 * validation corpus for AuraStemNet-v4 (voice, sfx, music, ambience, rirs).
 *
 * Supported CLI modes:
 *   node scripts/prepare-cinema-corpus.mjs --download-starter [--raw-dir /tmp/aura_corpus_raw]
 *   node scripts/prepare-cinema-corpus.mjs --build --raw-dir /tmp/aura_corpus_raw --out-dir /tmp/aura_corpus_48k
 *   node scripts/prepare-cinema-corpus.mjs --verify --out-dir /tmp/aura_corpus_48k
 *
 * Strict Zero-Leakage Guarantees:
 *   - NEVER includes Personnalis__*.wav or anything under holdout/.
 *   - EARS 48 kHz: train = p001,p002,p004,p005,p006,p007 | val = p009,p010 | EXCLUDED = p003,p008.
 *   - ESC-50     : train = folds 1,2 | val = fold 3 | EXCLUDED = folds 4,5.
 *   - MUSDB18-7  : train/ split ONLY (20 train, 5 val) | EXCLUDED = all 50 test/ tracks.
 *   - SLR28 RIRs : disjoint real & simulated room IDs between train/rirs and val/rirs.
 *   - Optional local raw folders under <raw-dir>:
 *       voice_ears, sfx_sonniss, music_urmp, music_musdb18hq, fsd50k, ambience_demand, rirs_slr28
 */

import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";

const argv = process.argv.slice(2);
function getArg(flag, fallback) {
  const i = argv.indexOf(flag);
  return i >= 0 && argv[i + 1] && !argv[i + 1].startsWith("--") ? argv[i + 1] : fallback;
}

const DO_DOWNLOAD = argv.includes("--download-starter");
const DO_BUILD = argv.includes("--build");
const DO_VERIFY = argv.includes("--verify");
const RAW_DIR = path.resolve(getArg("--raw-dir", "corpus_raw"));
const OUT_DIR = path.resolve(getArg("--out-dir", "corpus_48k"));
const FS = 48000;

const FORBIDDEN_RE = /(personnalis|holdout)/i;

// Starter corpus coordinates (strictly disjoint from held-out cinema benchmark)
const EARS_BASE = "https://github.com/facebookresearch/ears_dataset/releases/download/dataset";
const EARS_TRAIN = ["p001", "p002", "p004", "p005", "p006", "p007"];
const EARS_VAL = ["p009", "p010"];
const EARS_EXCLUDED = new Set(["p003", "p008"]);
const EARS_TRAIN_MAX_FILES = 24;
const EARS_VAL_MAX_FILES = 16;
const EARS_MAX_CLIP_SEC = 10;

const EARS_STYLE_PRIORITY = [
  "regular", "freeform", "whisper", "emo", "loud", "slow", "fast",
  "highpitch", "lowpitch", "melodic", "sentences", "rainbow", "reading",
];
const SPEECH_EXCLUDE_RE = /(cough|laugh|yawn|cry|throat|snor|sneez|pant|gasp|scream|chew|sigh|chuckle|hiccup|sing)/i;

const ESC50_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip";
const ESC_TRAIN_FOLDS = new Set([1, 2]);
const ESC_VAL_FOLDS = new Set([3]);
const ESC_EXCLUDED_FOLDS = new Set([4, 5]);

const SFX_CLASSES = new Set([
  "glass_breaking", "door_wood_knock", "door_wood_creaks", "footsteps",
  "fireworks", "clapping", "car_horn", "siren",
  "chainsaw", "hand_saw", "can_opening", "keyboard_typing",
  "mouse_click", "clock_tick", "church_bells", "thunderstorm",
]);

const AMB_CLASSES = new Set([
  "rain", "wind", "sea_waves", "pouring_water",
  "crackling_fire", "crickets", "chirping_birds", "insects",
  "water_drops", "helicopter", "airplane", "engine",
  "train", "applause",
]);

const MUSDB7_URL = "https://github.com/sigsep/sigsep-mus-db/releases/download/v0.4.0/MUSDB18-7-STEMS.zip";
const MUSDB_TRAIN_COUNT = 20;
const MUSDB_VAL_COUNT = 5;

const SLR28_URL = "https://www.openslr.org/resources/28/rirs_noises.zip";
const RIR_TRAIN_TARGET = 90;
const RIR_VAL_TARGET = 30;

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function safeName(str) {
  return str.replace(/[^a-zA-Z0-9._-]+/g, "_").replace(/^_+|_+$/g, "");
}

function assertNotForbidden(filePath) {
  if (FORBIDDEN_RE.test(filePath)) {
    throw new Error(`ZERO-LEAKAGE VIOLATION: refused forbidden path '${filePath}'`);
  }
}

function runCmd(cmd, cmdArgs, opts = {}) {
  const res = spawnSync(cmd, cmdArgs, {
    stdio: opts.stdio || "pipe",
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  if (res.status !== 0) {
    throw new Error(`${cmd} ${cmdArgs.join(" ")} failed (code ${res.status}):\n${res.stderr || res.stdout || ""}`);
  }
  return res.stdout || "";
}

function downloadFile(url, destPath) {
  if (fs.existsSync(destPath) && fs.statSync(destPath).size > 1024) {
    console.log(`  [cache] ${path.basename(destPath)} (${(fs.statSync(destPath).size / 1048576).toFixed(1)} MB)`);
    return;
  }
  ensureDir(path.dirname(destPath));
  console.log(`  [download] ${url}`);
  const tmp = `${destPath}.part`;
  runCmd("curl", ["-fSL", "--retry", "3", "--retry-delay", "2", "-o", tmp, url], { stdio: "inherit" });
  fs.renameSync(tmp, destPath);
  console.log(`  [done] ${path.basename(destPath)} (${(fs.statSync(destPath).size / 1048576).toFixed(1)} MB)`);
}

// --- HTTP Range ZIP Reader (selective extraction without full multi-GB download) ---

async function resolveRedirectUrl(url) {
  const res = await fetch(url, { method: "HEAD", redirect: "follow" });
  if (!res.ok) throw new Error(`HEAD ${url} -> HTTP ${res.status}`);
  const len = Number(res.headers.get("content-length") || 0);
  const acceptRanges = (res.headers.get("accept-ranges") || "").toLowerCase();
  return { finalUrl: res.url, contentLength: len, acceptRanges };
}

async function fetchRange(url, start, end) {
  const res = await fetch(url, { headers: { Range: `bytes=${start}-${end}` } });
  if (res.status !== 206 && res.status !== 200) {
    throw new Error(`Range ${start}-${end} failed: HTTP ${res.status}`);
  }
  return Buffer.from(await res.arrayBuffer());
}

async function listRemoteZipEntries(url) {
  const { finalUrl, contentLength, acceptRanges } = await resolveRedirectUrl(url);
  if (!contentLength || !acceptRanges.includes("bytes")) {
    throw new Error(`Remote zip lacks byte-range support: ${url}`);
  }
  const tailSize = Math.min(contentLength, 65536 + 22);
  const tail = await fetchRange(finalUrl, contentLength - tailSize, contentLength - 1);

  let eocdOff = -1;
  for (let i = tail.length - 22; i >= 0; i--) {
    if (tail.readUInt32LE(i) === 0x06054b50) { eocdOff = i; break; }
  }
  if (eocdOff < 0) throw new Error(`EOCD not found in ${url}`);

  let cdSize = tail.readUInt32LE(eocdOff + 12);
  let cdOffset = tail.readUInt32LE(eocdOff + 16);

  if (cdSize === 0xffffffff || cdOffset === 0xffffffff) {
    const locOff = eocdOff - 20;
    if (locOff >= 0 && tail.readUInt32LE(locOff) === 0x07064b50) {
      const z64EocdOffset = Number(tail.readBigUInt64LE(locOff + 8));
      const z64Buf = await fetchRange(finalUrl, z64EocdOffset, z64EocdOffset + 55);
      if (z64Buf.readUInt32LE(0) === 0x06064b50) {
        cdSize = Number(z64Buf.readBigUInt64LE(40));
        cdOffset = Number(z64Buf.readBigUInt64LE(48));
      }
    }
  }

  const cd = await fetchRange(finalUrl, cdOffset, cdOffset + cdSize - 1);
  const entries = [];
  let pos = 0;
  while (pos + 46 <= cd.length && cd.readUInt32LE(pos) === 0x02014b50) {
    const method = cd.readUInt16LE(pos + 10);
    let compSize = cd.readUInt32LE(pos + 20);
    let uncompSize = cd.readUInt32LE(pos + 24);
    const nameLen = cd.readUInt16LE(pos + 28);
    const extraLen = cd.readUInt16LE(pos + 30);
    const commentLen = cd.readUInt16LE(pos + 32);
    let localOff = cd.readUInt32LE(pos + 42);
    const name = cd.subarray(pos + 46, pos + 46 + nameLen).toString("utf8");
    const extra = cd.subarray(pos + 46 + nameLen, pos + 46 + nameLen + extraLen);

    if (compSize === 0xffffffff || uncompSize === 0xffffffff || localOff === 0xffffffff) {
      let ep = 0;
      while (ep + 4 <= extra.length) {
        const hdrId = extra.readUInt16LE(ep);
        const sz = extra.readUInt16LE(ep + 2);
        if (hdrId === 0x0001) {
          let p2 = ep + 4;
          if (uncompSize === 0xffffffff && p2 + 8 <= ep + 4 + sz) { uncompSize = Number(extra.readBigUInt64LE(p2)); p2 += 8; }
          if (compSize === 0xffffffff && p2 + 8 <= ep + 4 + sz) { compSize = Number(extra.readBigUInt64LE(p2)); p2 += 8; }
          if (localOff === 0xffffffff && p2 + 8 <= ep + 4 + sz) { localOff = Number(extra.readBigUInt64LE(p2)); p2 += 8; }
          break;
        }
        ep += 4 + sz;
      }
    }
    entries.push({ name, method, compSize, uncompSize, localOff });
    pos += 46 + nameLen + extraLen + commentLen;
  }
  return { finalUrl, entries };
}

async function extractRemoteZipEntry(finalUrl, entry, destPath) {
  const hdr = await fetchRange(finalUrl, entry.localOff, entry.localOff + 29);
  if (hdr.readUInt32LE(0) !== 0x04034b50) {
    throw new Error(`Invalid local file header for ${entry.name}`);
  }
  const nameLen = hdr.readUInt16LE(26);
  const extraLen = hdr.readUInt16LE(28);
  const dataStart = entry.localOff + 30 + nameLen + extraLen;
  const raw = await fetchRange(finalUrl, dataStart, dataStart + entry.compSize - 1);
  let out;
  if (entry.method === 0) out = raw;
  else if (entry.method === 8) out = zlib.inflateRawSync(raw);
  else throw new Error(`Unsupported zip method ${entry.method} for ${entry.name}`);
  ensureDir(path.dirname(destPath));
  fs.writeFileSync(destPath, out);
}

function pickStratifiedEars(entries, maxCount) {
  const wavs = entries.filter((e) => {
    const base = path.basename(e.name);
    if (!base.toLowerCase().endsWith(".wav")) return false;
    if (SPEECH_EXCLUDE_RE.test(base)) return false;
    const prefix = base.split("_")[0].toLowerCase();
    return EARS_STYLE_PRIORITY.includes(prefix);
  });
  const groups = new Map();
  for (const e of wavs) {
    const prefix = path.basename(e.name).split("_")[0].toLowerCase();
    if (!groups.has(prefix)) groups.set(prefix, []);
    groups.get(prefix).push(e);
  }
  for (const list of groups.values()) list.sort((a, b) => a.name.localeCompare(b.name));
  const orderedKeys = EARS_STYLE_PRIORITY.filter((k) => groups.has(k));
  const picked = [];
  let idx = 0;
  while (picked.length < maxCount) {
    let added = false;
    for (const k of orderedKeys) {
      const list = groups.get(k);
      if (idx < list.length) {
        picked.push(list[idx]);
        added = true;
        if (picked.length >= maxCount) break;
      }
    }
    if (!added) break;
    idx++;
  }
  return picked;
}

function selectEvenly(sortedArr, count) {
  if (count >= sortedArr.length) return sortedArr.slice();
  const out = [];
  for (let i = 0; i < count; i++) {
    const idx = Math.floor((i * (sortedArr.length - 1)) / Math.max(1, count - 1));
    out.push(sortedArr[idx]);
  }
  return out;
}

function walkAudioFiles(dir) {
  const out = [];
  if (!fs.existsSync(dir)) return out;
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, e.name);
    if (FORBIDDEN_RE.test(full)) continue;
    if (e.isDirectory()) out.push(...walkAudioFiles(full));
    else if (/\.(wav|flac|mp3|ogg|m4a|aiff?)$/i.test(e.name)) out.push(full);
  }
  return out.sort();
}

function probeDurationSec(filePath) {
  const out = runCmd("ffprobe", [
    "-v", "error", "-show_entries", "format=duration",
    "-of", "default=noprint_wrappers=1:nokey=1", filePath,
  ]).trim();
  const v = Number(out);
  return Number.isFinite(v) ? v : 0;
}

function probeChannels(filePath) {
  const out = runCmd("ffprobe", [
    "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
    "-of", "default=noprint_wrappers=1:nokey=1", filePath,
  ]).trim();
  const v = Number(out);
  return Number.isFinite(v) && v >= 1 ? v : 1;
}

function convertToWav48k(src, dst, channels = 1, maxSec = 0, ssSec = 0) {
  const ffArgs = ["-y", "-hide_banner", "-loglevel", "error"];
  if (ssSec > 0) ffArgs.push("-ss", String(ssSec));
  ffArgs.push("-i", src);
  if (maxSec > 0) ffArgs.push("-t", String(maxSec));
  ffArgs.push("-ar", String(FS), "-ac", String(channels), "-c:a", "pcm_s16le", dst);
  runCmd("ffmpeg", ffArgs);
}

function convertMp4StemFilter(inPath, outPath, filterComplex, mapOut) {
  runCmd("ffmpeg", [
    "-y", "-hide_banner", "-loglevel", "error",
    "-i", inPath, "-filter_complex", filterComplex, "-map", mapOut,
    "-ar", String(FS), "-ac", "2", "-c:a", "pcm_s16le", outPath,
  ]);
}

function convertMp4SingleStream(inPath, outPath, streamSpec) {
  runCmd("ffmpeg", [
    "-y", "-hide_banner", "-loglevel", "error",
    "-i", inPath, "-map", streamSpec,
    "-ar", String(FS), "-ac", "2", "-c:a", "pcm_s16le", outPath,
  ]);
}

function verifyWavFile(filePath, isRir = false) {
  const buf = fs.readFileSync(filePath);
  if (buf.length < 44) return { ok: false, reason: "too_short" };
  if (buf.toString("ascii", 0, 4) !== "RIFF" || buf.toString("ascii", 8, 12) !== "WAVE") {
    return { ok: false, reason: "bad_riff" };
  }
  let off = 12, audioFmt = 0, ch = 0, sr = 0, bps = 0, dataOff = 0, dataLen = 0;
  while (off + 8 <= buf.length) {
    const id = buf.toString("ascii", off, off + 4);
    const sz = buf.readUInt32LE(off + 4);
    if (id === "fmt " && sz >= 16) {
      audioFmt = buf.readUInt16LE(off + 8);
      ch = buf.readUInt16LE(off + 10);
      sr = buf.readUInt32LE(off + 12);
      bps = buf.readUInt16LE(off + 22);
    } else if (id === "data") {
      dataOff = off + 8;
      dataLen = Math.min(sz, buf.length - dataOff);
      break;
    }
    off += 8 + sz + (sz & 1);
  }
  if (!dataOff || audioFmt !== 1 || bps !== 16 || sr !== FS || (ch !== 1 && ch !== 2)) {
    return { ok: false, reason: `bad_fmt(fmt=${audioFmt},sr=${sr},ch=${ch},bps=${bps})` };
  }
  const frames = Math.floor(dataLen / (ch * 2));
  const minFrames = isRir ? 1024 : 18000;
  if (frames < minFrames) return { ok: false, reason: `too_few_frames(${frames})` };

  if (isRir) {
    let peak = 0;
    for (let i = 0; i < frames * ch; i++) {
      const a = Math.abs(buf.readInt16LE(dataOff + i * 2) / 32768);
      if (a > peak) peak = a;
    }
    if (!Number.isFinite(peak) || peak < 0.005) {
      return { ok: false, reason: `rir_too_quiet(peak=${peak.toFixed(5)})` };
    }
    return { ok: true, ch, sr, bps, frames, durationSec: frames / sr, bytes: buf.length, peakRms: peak };
  }

  const winFrames = 2400;
  const stepFrames = 1200;
  let peakRms = 0;
  for (let s = 0; s + winFrames <= frames; s += stepFrames) {
    let sq = 0;
    const base = dataOff + s * ch * 2;
    if (ch === 1) {
      for (let i = 0; i < winFrames; i++) {
        const v = buf.readInt16LE(base + i * 2) / 32768;
        sq += v * v;
      }
    } else {
      for (let i = 0; i < winFrames; i++) {
        const l = buf.readInt16LE(base + i * 4) / 32768;
        const r = buf.readInt16LE(base + i * 4 + 2) / 32768;
        sq += 0.5 * (l * l + r * r);
      }
    }
    const rms = Math.sqrt(sq / winFrames);
    if (!Number.isFinite(rms)) return { ok: false, reason: "nan_rms" };
    if (rms > peakRms) peakRms = rms;
  }
  if (peakRms < 0.008) return { ok: false, reason: `too_quiet(peakRms=${peakRms.toFixed(5)})` };
  return { ok: true, ch, sr, bps, frames, durationSec: frames / sr, bytes: buf.length, peakRms };
}

// =============================================================================
// STEP A: --download-starter (EARS + ESC-50 + MUSDB18-7 + OpenSLR SLR28 RIRs)
// =============================================================================

async function downloadStarterEars() {
  console.log("\n=== [Starter 1/4] EARS 48 kHz Studio Speech (HTTP Range) ===");
  const baseDir = path.join(RAW_DIR, "voice_ears");
  const plan = [
    ...EARS_TRAIN.map((id) => ({ id, split: "train", maxFiles: EARS_TRAIN_MAX_FILES })),
    ...EARS_VAL.map((id) => ({ id, split: "val", maxFiles: EARS_VAL_MAX_FILES })),
  ];
  for (const sp of plan) {
    if (EARS_EXCLUDED.has(sp.id)) throw new Error(`REFUSED held-out EARS speaker ${sp.id}`);
    const spDir = path.join(baseDir, sp.split, sp.id);
    ensureDir(spDir);
    const existing = fs.readdirSync(spDir).filter((f) => f.endsWith(".wav"));
    if (existing.length >= sp.maxFiles - 2) {
      console.log(`  [cache] ${sp.id} (${sp.split}): ${existing.length} wavs`);
      continue;
    }
    const { finalUrl, entries } = await listRemoteZipEntries(`${EARS_BASE}/${sp.id}.zip`);
    const candidates = pickStratifiedEars(entries, sp.maxFiles + 6);
    let dlCount = 0, dlBytes = 0;
    for (const entry of candidates) {
      if (dlCount >= sp.maxFiles) break;
      const base = safeName(path.basename(entry.name));
      const dst = path.join(spDir, base);
      if (!fs.existsSync(dst)) {
        await extractRemoteZipEntry(finalUrl, entry, dst);
        dlBytes += entry.compSize;
      }
      dlCount++;
    }
    console.log(`  [${sp.id}/${sp.split}] fetched ${dlCount} takes (${(dlBytes / 1048576).toFixed(1)} MB)`);
  }
}

function downloadStarterEsc50() {
  console.log("\n=== [Starter 2/4] ESC-50 (folds 1-2 train, fold 3 val; folds 4-5 excluded) ===");
  const dir = path.join(RAW_DIR, "esc50_starter");
  const zipPath = path.join(dir, "esc50.zip");
  const csvPath = path.join(dir, "ESC-50-master", "meta", "esc50.csv");
  if (!fs.existsSync(csvPath)) {
    downloadFile(ESC50_URL, zipPath);
    runCmd("unzip", [
      "-q", "-o", zipPath,
      "ESC-50-master/meta/esc50.csv",
      "ESC-50-master/audio/1-*.wav",
      "ESC-50-master/audio/2-*.wav",
      "ESC-50-master/audio/3-*.wav",
      "-d", dir,
    ]);
  } else {
    console.log("  [cache] ESC-50 folds 1-3 already extracted");
  }
}

function downloadStarterMusdb7() {
  console.log("\n=== [Starter 3/4] MUSDB18-7-STEMS (train/ split ONLY; all test/ excluded) ===");
  const dir = path.join(RAW_DIR, "musdb7_starter");
  const zipPath = path.join(dir, "musdb7.zip");
  downloadFile(MUSDB7_URL, zipPath);
  const listing = runCmd("unzip", ["-Z1", zipPath])
    .split(/\r?\n/)
    .filter((f) => f.endsWith(".stem.mp4") && f.startsWith("train/"))
    .sort();
  const selected = selectEvenly(listing, MUSDB_TRAIN_COUNT + MUSDB_VAL_COUNT);
  const already = selected.every((rel) => fs.existsSync(path.join(dir, rel)));
  if (!already) {
    runCmd("unzip", ["-q", "-o", zipPath, ...selected, "-d", dir]);
  }
  console.log(`  MUSDB18-7 train/ selected: ${selected.length} tracks (${MUSDB_TRAIN_COUNT} train + ${MUSDB_VAL_COUNT} val)`);
}

async function downloadStarterSlr28Rirs() {
  console.log("\n=== [Starter 4/4] OpenSLR SLR28 Real & Simulated RIRs (HTTP Range) ===");
  const rirBase = path.join(RAW_DIR, "rirs_slr28");
  const trainDir = path.join(rirBase, "train");
  const valDir = path.join(rirBase, "val");
  ensureDir(trainDir);
  ensureDir(valDir);
  const curTr = fs.readdirSync(trainDir).filter((f) => f.endsWith(".wav")).length;
  const curVa = fs.readdirSync(valDir).filter((f) => f.endsWith(".wav")).length;
  if (curTr >= RIR_TRAIN_TARGET - 4 && curVa >= RIR_VAL_TARGET - 2) {
    console.log(`  [cache] SLR28 RIRs already fetched (train=${curTr}, val=${curVa})`);
    return;
  }

  console.log("  Reading remote SLR28 ZIP central directory...");
  const { finalUrl, entries } = await listRemoteZipEntries(SLR28_URL);
  const wavs = entries.filter((e) => e.name.toLowerCase().endsWith(".wav") && e.compSize > 500 && e.compSize < 2_500_000);

  // Partition into real measured RIRs + small/medium/large simulated rooms grouped strictly by room ID
  const realRirs = wavs.filter((e) => /real_rirs_isotropic_noises\/.*(rir|impulse)/i.test(e.name) && !/isotropic_noise/i.test(e.name));
  const simSmall = wavs.filter((e) => /simulated_rirs\/smallroom\//i.test(e.name));
  const simMed = wavs.filter((e) => /simulated_rirs\/mediumroom\//i.test(e.name));
  const simLarge = wavs.filter((e) => /simulated_rirs\/largeroom\//i.test(e.name));

  // Group by room directory so train and val NEVER share the same room!
  const groupByRoom = (list, tag) => {
    const rooms = new Map();
    for (const e of list) {
      const dirKey = `${tag}__${path.basename(path.dirname(e.name))}`;
      if (!rooms.has(dirKey)) rooms.set(dirKey, []);
      rooms.get(dirKey).push(e);
    }
    for (const arr of rooms.values()) arr.sort((a, b) => a.name.localeCompare(b.name));
    return Array.from(rooms.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  };

  const buckets = [
    { rooms: groupByRoom(realRirs, "real"), trRooms: 12, vaRooms: 4, perRoom: 2 },
    { rooms: groupByRoom(simSmall, "small"), trRooms: 24, vaRooms: 8, perRoom: 1 },
    { rooms: groupByRoom(simMed, "medium"), trRooms: 24, vaRooms: 8, perRoom: 1 },
    { rooms: groupByRoom(simLarge, "large"), trRooms: 20, vaRooms: 6, perRoom: 1 },
  ];

  let dlTr = 0, dlVa = 0, dlBytes = 0;
  for (const b of buckets) {
    if (b.rooms.length === 0) continue;
    const pickedRooms = selectEvenly(b.rooms, Math.min(b.rooms.length, b.trRooms + b.vaRooms));
    for (let i = 0; i < pickedRooms.length; i++) {
      const [roomKey, list] = pickedRooms[i];
      // Every 4th room goes strictly to val
      const split = (i % 4 === 3) ? "val" : "train";
      const dstDir = split === "val" ? valDir : trainDir;
      const takes = selectEvenly(list, Math.min(list.length, b.perRoom));
      for (const entry of takes) {
        const outName = `${safeName(roomKey)}__${safeName(path.basename(entry.name))}`;
        const dst = path.join(dstDir, outName);
        if (!fs.existsSync(dst)) {
          await extractRemoteZipEntry(finalUrl, entry, dst);
          dlBytes += entry.compSize;
        }
        if (split === "val") dlVa++; else dlTr++;
      }
    }
  }
  console.log(`  SLR28 RIRs fetched: train=${dlTr}, val=${dlVa} (downloaded ${(dlBytes / 1048576).toFixed(2)} MB)`);
}

// =============================================================================
// STEP B: --build (Normalize all starter + local raw folders -> 48 kHz PCM16)
// =============================================================================

function deterministicSplit(keyStr, valRatio = 0.20) {
  const h = crypto.createHash("sha256").update(keyStr).digest();
  const v = h.readUInt32BE(0) / 0xffffffff;
  return v < valRatio ? "val" : "train";
}

function buildFromRaw() {
  console.log(`\n=== Building 48 kHz PCM16 Cinema Corpus: ${RAW_DIR} -> ${OUT_DIR} ===`);
  for (const split of ["train", "val"]) {
    for (const cls of ["voice", "sfx", "music", "ambience", "rirs"]) {
      ensureDir(path.join(OUT_DIR, split, cls));
    }
  }

  // 1. EARS starter (voice_ears/{train,val}/<spk>/*.wav)
  const earsDir = path.join(RAW_DIR, "voice_ears");
  if (fs.existsSync(earsDir)) {
    let tr = 0, va = 0;
    for (const split of ["train", "val"]) {
      const sDir = path.join(earsDir, split);
      if (!fs.existsSync(sDir)) continue;
      for (const spk of fs.readdirSync(sDir).sort()) {
        if (EARS_EXCLUDED.has(spk)) continue;
        const spkDir = path.join(sDir, spk);
        if (!fs.statSync(spkDir).isDirectory()) continue;
        for (const f of walkAudioFiles(spkDir)) {
          assertNotForbidden(f);
          const outName = `${safeName(spk)}__${safeName(path.basename(f, path.extname(f)))}.wav`;
          const dst = path.join(OUT_DIR, split, "voice", outName);
          if (!fs.existsSync(dst)) {
            const dur = probeDurationSec(f);
            convertToWav48k(f, dst, 1, EARS_MAX_CLIP_SEC, dur > EARS_MAX_CLIP_SEC + 4 ? 2 : 0);
          }
          const chk = verifyWavFile(dst, false);
          if (!chk.ok) { fs.rmSync(dst, { force: true }); continue; }
          if (split === "train") tr++; else va++;
        }
      }
    }
    console.log(`  [voice_ears] train=${tr}, val=${va}`);
  }

  // 2. ESC-50 starter (folds 1-2 train, fold 3 val; folds 4-5 strictly excluded)
  const escCsv = path.join(RAW_DIR, "esc50_starter", "ESC-50-master", "meta", "esc50.csv");
  if (fs.existsSync(escCsv)) {
    const lines = fs.readFileSync(escCsv, "utf8").trim().split(/\r?\n/);
    const hdr = lines[0].split(",");
    const fnIdx = hdr.indexOf("filename");
    const foldIdx = hdr.indexOf("fold");
    const catIdx = hdr.indexOf("category");
    let sfxTr = 0, sfxVa = 0, ambTr = 0, ambVa = 0;
    for (let i = 1; i < lines.length; i++) {
      const cols = lines[i].split(",");
      if (cols.length < 4) continue;
      const fn = cols[fnIdx];
      const fold = Number(cols[foldIdx]);
      const cat = cols[catIdx];
      if (ESC_EXCLUDED_FOLDS.has(fold)) continue;
      const split = ESC_TRAIN_FOLDS.has(fold) ? "train" : (ESC_VAL_FOLDS.has(fold) ? "val" : null);
      if (!split) continue;
      const cls = SFX_CLASSES.has(cat) ? "sfx" : (AMB_CLASSES.has(cat) ? "ambience" : null);
      if (!cls) continue;
      const src = path.join(RAW_DIR, "esc50_starter", "ESC-50-master", "audio", fn);
      if (!fs.existsSync(src)) continue;
      const dst = path.join(OUT_DIR, split, cls, `${cat}__${fn.replace(/\.wav$/i, "")}.wav`);
      if (!fs.existsSync(dst)) convertToWav48k(src, dst, 1);
      const chk = verifyWavFile(dst, false);
      if (!chk.ok) { fs.rmSync(dst, { force: true }); continue; }
      if (cls === "sfx") { if (split === "train") sfxTr++; else sfxVa++; }
      else { if (split === "train") ambTr++; else ambVa++; }
    }
    console.log(`  [esc50] sfx(train=${sfxTr}, val=${sfxVa}) | ambience(train=${ambTr}, val=${ambVa})`);
  }

  // 3. MUSDB18-7 starter (train/ split only -> 20 train, 5 val)
  const musdbDir = path.join(RAW_DIR, "musdb7_starter", "train");
  if (fs.existsSync(musdbDir)) {
    const mp4s = fs.readdirSync(musdbDir).filter((f) => f.endsWith(".stem.mp4")).sort();
    const valPickIdx = new Set([4, 9, 14, 19, 24]);
    let trT = 0, vaT = 0;
    for (let i = 0; i < mp4s.length; i++) {
      const split = valPickIdx.has(i) ? "val" : "train";
      const mp4 = path.join(musdbDir, mp4s[i]);
      const base = safeName(path.basename(mp4s[i], ".stem.mp4"));
      const mDir = path.join(OUT_DIR, split, "music");
      const sDir = path.join(OUT_DIR, split, "sfx");
      const outFull = path.join(mDir, `musdb_full_inst__${base}.wav`);
      const outHarm = path.join(mDir, `musdb_harm_bed__${base}.wav`);
      const outBass = path.join(mDir, `musdb_bass__${base}.wav`);
      const outDrums = path.join(sDir, `musdb_drums__${base}.wav`);
      if (!fs.existsSync(outFull)) convertMp4StemFilter(mp4, outFull, "[0:a:1][0:a:2][0:a:3]amix=inputs=3:duration=first:normalize=0[out]", "[out]");
      if (!fs.existsSync(outHarm)) convertMp4StemFilter(mp4, outHarm, "[0:a:2][0:a:3]amix=inputs=2:duration=first:normalize=0[out]", "[out]");
      if (!fs.existsSync(outBass)) convertMp4SingleStream(mp4, outBass, "0:a:2");
      if (!fs.existsSync(outDrums)) convertMp4SingleStream(mp4, outDrums, "0:a:1");
      for (const p of [outFull, outHarm, outBass, outDrums]) {
        const chk = verifyWavFile(p, false);
        if (!chk.ok) fs.rmSync(p, { force: true });
      }
      if (split === "train") trT++; else vaT++;
    }
    console.log(`  [musdb18-7] tracks decoded: train=${trT}, val=${vaT}`);
  }

  // 4. OpenSLR SLR28 RIRs (rirs_slr28/{train,val}/*.wav) -> 48 kHz PCM16 (preserve stereo if >=2ch)
  const rirDir = path.join(RAW_DIR, "rirs_slr28");
  if (fs.existsSync(rirDir)) {
    let tr = 0, va = 0;
    for (const split of ["train", "val"]) {
      const sDir = path.join(rirDir, split);
      if (!fs.existsSync(sDir)) continue;
      for (const f of walkAudioFiles(sDir)) {
        assertNotForbidden(f);
        const dst = path.join(OUT_DIR, split, "rirs", `${safeName(path.basename(f, path.extname(f)))}.wav`);
        if (!fs.existsSync(dst)) {
          const ch = Math.min(2, probeChannels(f));
          convertToWav48k(f, dst, ch, 4); // max 4s RIR tail
        }
        const chk = verifyWavFile(dst, true);
        if (!chk.ok) { fs.rmSync(dst, { force: true }); continue; }
        if (split === "train") tr++; else va++;
      }
    }
    console.log(`  [rirs_slr28] train=${tr}, val=${va}`);
  }

  // 5. Optional local extra raw folders (if present in raw-dir):
  //    sfx_sonniss -> sfx, music_urmp -> music, music_musdb18hq -> music, ambience_demand -> ambience, fsd50k -> sfx
  const extraMap = [
    { folder: "sfx_sonniss", cls: "sfx", ch: 2, maxSec: 12, prefix: "sonniss" },
    { folder: "music_urmp", cls: "music", ch: 2, maxSec: 20, prefix: "urmp" },
    { folder: "music_musdb18hq", cls: "music", ch: 2, maxSec: 30, prefix: "musdbhq" },
    { folder: "ambience_demand", cls: "ambience", ch: 2, maxSec: 20, prefix: "demand" },
    { folder: "fsd50k", cls: "sfx", ch: 1, maxSec: 10, prefix: "fsd50k" },
  ];
  for (const ex of extraMap) {
    const srcRoot = path.join(RAW_DIR, ex.folder);
    if (!fs.existsSync(srcRoot)) continue;
    let tr = 0, va = 0;
    for (const f of walkAudioFiles(srcRoot)) {
      assertNotForbidden(f);
      if (/vocals?\./i.test(path.basename(f)) && ex.cls === "music") continue;
      const rel = path.relative(srcRoot, f);
      const groupKey = rel.split(path.sep)[0] || path.basename(f);
      const split = deterministicSplit(`${ex.folder}:${groupKey}`, 0.20);
      const dst = path.join(OUT_DIR, split, ex.cls, `${ex.prefix}__${safeName(rel.replace(/\.[^.]+$/, ""))}.wav`);
      if (!fs.existsSync(dst)) {
        const ch = Math.min(ex.ch, probeChannels(f));
        convertToWav48k(f, dst, ch, ex.maxSec);
      }
      const chk = verifyWavFile(dst, false);
      if (!chk.ok) { fs.rmSync(dst, { force: true }); continue; }
      if (split === "train") tr++; else va++;
    }
    console.log(`  [${ex.folder}] ingested: train=${tr}, val=${va}`);
  }

  verifyAndWriteManifest();
}

// =============================================================================
// STEP C: --verify (Zero-leakage, disjointness & audio health audit)
// =============================================================================

function verifyAndWriteManifest() {
  console.log(`\n=== Verifying 48 kHz Cinema Corpus (${OUT_DIR}) ===`);
  const classes = ["voice", "sfx", "music", "ambience", "rirs"];
  const splits = { train: {}, val: {} };
  const keys = {
    voice: { train: new Set(), val: new Set() },
    escFold: { train: new Set(), val: new Set() },
    musdb: { train: new Set(), val: new Set() },
    rirRoom: { train: new Set(), val: new Set() },
  };
  let grandFiles = 0, grandSec = 0, grandBytes = 0;

  for (const split of ["train", "val"]) {
    for (const cls of classes) {
      const dir = path.join(OUT_DIR, split, cls);
      const files = fs.existsSync(dir) ? fs.readdirSync(dir).filter((f) => f.endsWith(".wav")).sort() : [];
      const isRir = cls === "rirs";
      let totalSec = 0, totalBytes = 0;
      const chSet = new Set();
      const relList = [];

      for (const f of files) {
        assertNotForbidden(f);
        const full = path.join(dir, f);
        const chk = verifyWavFile(full, isRir);
        if (!chk.ok) throw new Error(`Corrupt WAV in ${split}/${cls}/${f}: ${chk.reason}`);
        totalSec += chk.durationSec;
        totalBytes += chk.bytes;
        chSet.add(chk.ch);
        relList.push(path.join(split, cls, f));

        const prefix = f.includes("__") ? f.split("__")[0] : f;
        if (cls === "voice") {
          if (EARS_EXCLUDED.has(prefix)) throw new Error(`LEAKAGE: excluded EARS speaker ${prefix} in ${split}/voice`);
          keys.voice[split].add(prefix);
        } else if (cls === "rirs") {
          // room key is first 2 segments (e.g. small__Room012)
          const parts = f.split("__");
          keys.rirRoom[split].add(parts.length >= 2 ? `${parts[0]}__${parts[1]}` : prefix);
        } else if (f.startsWith("musdb_")) {
          const track = f.split("__").slice(1).join("__").replace(/\.wav$/i, "");
          keys.musdb[split].add(track);
        } else if (cls === "ambience" || cls === "sfx") {
          const rest = f.split("__").slice(1).join("__");
          const m = rest.match(/^(\d+)-/);
          if (m) {
            const fold = Number(m[1]);
            if (ESC_EXCLUDED_FOLDS.has(fold)) throw new Error(`LEAKAGE: excluded ESC-50 fold ${fold} in ${split}/${cls}/${f}`);
            keys.escFold[split].add(fold);
          }
        }
      }

      if (files.length === 0) {
        throw new Error(`EMPTY CLASS: ${split}/${cls} has 0 verified WAV files!`);
      }
      grandFiles += files.length;
      grandSec += totalSec;
      grandBytes += totalBytes;
      splits[split][cls] = {
        files: files.length,
        durationSec: Number(totalSec.toFixed(2)),
        durationMin: Number((totalSec / 60).toFixed(2)),
        sizeMB: Number((totalBytes / 1048576).toFixed(2)),
        channels: Array.from(chSet).sort(),
        items: relList,
      };
      console.log(
        `  ${split.padEnd(5)} / ${cls.padEnd(8)} : ${String(files.length).padStart(4)} files | ` +
        `${(totalSec / 60).toFixed(2).padStart(6)} min (${totalSec.toFixed(1).padStart(6)} s) | ` +
        `${(totalBytes / 1048576).toFixed(1).padStart(6)} MB | ch=${Array.from(chSet).join(",")}`
      );
    }
  }

  // Strict disjointness assertions between train & val
  const intersect = (a, b) => [...a].filter((x) => b.has(x));
  const checks = {
    voiceDisjoint: intersect(keys.voice.train, keys.voice.val),
    escFoldDisjoint: intersect(keys.escFold.train, keys.escFold.val),
    musdbDisjoint: intersect(keys.musdb.train, keys.musdb.val),
    rirRoomDisjoint: intersect(keys.rirRoom.train, keys.rirRoom.val),
  };
  for (const [name, overlap] of Object.entries(checks)) {
    if (overlap.length > 0) {
      throw new Error(`TRAIN/VAL LEAKAGE (${name}): ${overlap.join(", ")}`);
    }
  }

  const manifest = {
    schema: "aura-cinema-corpus-v1",
    createdAt: new Date().toISOString(),
    corpusDir: OUT_DIR,
    sampleRate: FS,
    bitDepth: 16,
    totals: {
      files: grandFiles,
      durationSec: Number(grandSec.toFixed(2)),
      durationMin: Number((grandSec / 60).toFixed(2)),
      sizeMB: Number((grandBytes / 1048576).toFixed(2)),
    },
    disjointAudit: {
      status: "PASS_ZERO_LEAKAGE",
      excludedVoiceSpeakers: [...EARS_EXCLUDED].sort(),
      excludedEsc50Folds: [...ESC_EXCLUDED_FOLDS].sort(),
      excludedPatterns: ["Personnalis*", "holdout*"],
      trainValOverlapCounts: {
        voice: checks.voiceDisjoint.length,
        escFold: checks.escFoldDisjoint.length,
        musdb: checks.musdbDisjoint.length,
        rirRoom: checks.rirRoomDisjoint.length,
      },
    },
    splits,
  };
  const manifestPath = path.join(OUT_DIR, "manifest.json");
  fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + "\n", "utf8");
  console.log(`\n  TOTAL: ${grandFiles} files | ${(grandSec / 60).toFixed(2)} min | ${(grandBytes / 1048576).toFixed(1)} MB`);
  console.log("  Zero-Leakage Audit: PASS (0 overlap across speakers, ESC folds, MUSDB tracks, RIR rooms, Personnalis/holdout)");
  console.log(`  Manifest written: ${manifestPath}`);
}

async function main() {
  if (!DO_DOWNLOAD && !DO_BUILD && !DO_VERIFY) {
    console.log("Usage:");
    console.log("  node scripts/prepare-cinema-corpus.mjs --download-starter [--raw-dir /tmp/aura_corpus_raw]");
    console.log("  node scripts/prepare-cinema-corpus.mjs --build --raw-dir /tmp/aura_corpus_raw --out-dir /tmp/aura_corpus_48k");
    console.log("  node scripts/prepare-cinema-corpus.mjs --verify --out-dir /tmp/aura_corpus_48k");
    process.exit(0);
  }
  if (DO_DOWNLOAD) {
    ensureDir(RAW_DIR);
    await downloadStarterEars();
    downloadStarterEsc50();
    downloadStarterMusdb7();
    await downloadStarterSlr28Rirs();
  }
  if (DO_BUILD) {
    buildFromRaw();
  } else if (DO_VERIFY) {
    verifyAndWriteManifest();
  }
}

main().catch((err) => {
  console.error("ERROR:", err.message);
  process.exit(1);
});
