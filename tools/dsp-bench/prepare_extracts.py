#!/usr/bin/env python3
"""dsp-bench: extract 3 real cinematic scenes from the Sintel official stereo master.

Requires: the master WAV (https://media.xiph.org/sintel/sintel-master-st.wav) and numpy.

Usage: python3 prepare_extracts.py [path/to/sintel_master.wav]
Writes scene_dialogue.raw, scene_action.raw, scene_climax.raw (f32le stereo 48 kHz, 30 s each).
"""
import sys
import wave

import numpy as np

SCENES = [("dialogue", 150), ("action", 315), ("climax", 770)]
DURATION_S = 30


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "sintel_master.wav"
    w = wave.open(path, "rb")
    assert w.getnchannels() == 2 and w.getsampwidth() == 2, "expected 16-bit stereo WAV"
    sr = w.getframerate()
    for name, t in SCENES:
        w.setpos(int(t * sr))
        data = np.frombuffer(w.readframes(DURATION_S * sr), dtype=np.int16).astype(np.float32) / 32768.0
        data.tofile(f"scene_{name}.raw")
        print(f"scene_{name}.raw  t={t}s  {data.shape[0] // 2} frames")


if __name__ == "__main__":
    main()
