#!/usr/bin/env python3
"""dsp-bench: objective in/out contrast measurement on the 3 extracted scenes.

Compares scene_*.raw (original) with out_*.raw (processed) after cross-correlation
latency alignment. Portrait variant: pass outputs named outp_*.raw via --prefix.

Usage: python3 analyze.py [--prefix out]
"""
import argparse
import json

import numpy as np

SR = 48000
SCENES = ["dialogue", "action", "climax"]
BANDS = [
    ("mid_1k8_2k4", 1800, 2400, "mid"),
    ("air_6k", 6000, 20000, "mid"),
    ("low_40_105", 40, 105, "mid"),
    ("harm_105_165", 105, 165, "mid"),
    ("side_300_3k", 300, 3000, "side"),
    ("side_5k", 5000, 20000, "side"),
]


def load(path):
    return np.fromfile(path, dtype=np.float32).reshape(-1, 2).astype(np.float64)


def db(x):
    return 20 * np.log10(max(x, 1e-12))


def true_peak_db(sig, os=4):
    idx = np.arange(0, len(sig) - 1, 1.0 / os)
    i0 = idx.astype(int)
    frac = idx - i0
    return db(np.max(np.abs(sig[i0] * (1 - frac) + sig[i0 + 1] * frac)))


def band_rms_db(sig, f1, f2):
    n = 8192
    segs = [np.abs(np.fft.rfft(sig[s:s + n] * np.hanning(n))) ** 2 for s in range(0, len(sig) - n, n)]
    p = np.mean(segs, axis=0)
    freqs = np.fft.rfftfreq(n, 1 / SR)
    mask = (freqs >= f1) & (freqs < f2)
    return db(np.sqrt(np.sum(p[mask]) / max(mask.sum(), 1)))


def crest_db(sig):
    return 20 * np.log10(max(np.max(np.abs(sig)), 1e-12) / max(np.sqrt(np.mean(sig ** 2)), 1e-12))


def align_lag(a, b, max_lag=24000):
    n = min(len(a), 3 * SR)
    a = a[:n] - np.mean(a[:n])
    b = b[:n] - np.mean(b[:n])
    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    x = np.fft.irfft(np.fft.rfft(a, n_fft) * np.conj(np.fft.rfft(b, n_fft)), n_fft)
    lags = np.concatenate([np.arange(0, max_lag), np.arange(-max_lag, 0)])
    vals = np.concatenate([x[:max_lag], x[-max_lag:]])
    return lags[np.argmax(vals)]


def corr_lr(sig):
    l = sig[:, 0] - sig[:, 0].mean()
    r = sig[:, 1] - sig[:, 1].mean()
    return float(np.sum(l * r) / np.sqrt(np.sum(l * l) * np.sum(r * r)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="out")
    args = ap.parse_args()
    results = {}
    for scene in SCENES:
        x = load(f"scene_{scene}.raw")
        y = load(f"{args.prefix}_{scene}.raw")
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
        lag = align_lag(x[:, 0], y[:, 0])
        if lag > 0:
            y, x = y[lag:], x[: len(y)]
        else:
            x, y = x[-lag:], y[: len(x)]
        xm, xs = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
        ym, ys = (y[:, 0] + y[:, 1]) / 2, (y[:, 0] - y[:, 1]) / 2
        r = {"lag_samples": int(lag)}
        r["true_peak_in"] = round(true_peak_db(x[:, 0]), 2)
        r["true_peak_out"] = round(true_peak_db(y[:, 0]), 2)
        r["crest_in"] = round(crest_db(x[:, 0]), 2)
        r["crest_out"] = round(crest_db(y[:, 0]), 2)
        r["rms_in"] = round(db(np.sqrt(np.mean(x[:, 0] ** 2))), 2)
        r["rms_out"] = round(db(np.sqrt(np.mean(y[:, 0] ** 2))), 2)
        for name, f1, f2, which in BANDS:
            a, b = (xs, ys) if which == "side" else (xm, ym)
            r[f"in_{name}"] = round(band_rms_db(a, f1, f2), 2)
            r[f"out_{name}"] = round(band_rms_db(b, f1, f2), 2)
        r["corr_in"] = round(corr_lr(x), 3)
        r["corr_out"] = round(corr_lr(y), 3)
        r["non_finite"] = int(np.sum(~np.isfinite(y)))
        r["clipped"] = int(np.sum(np.abs(y) > 0.999))
        results[scene] = r
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
