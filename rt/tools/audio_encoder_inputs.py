#!/usr/bin/env python3
"""Regenerate the waveform inputs for rt/test/ref/audio_encoder.

The real audio is the 32 kHz stereo soundtrack of the LineartAnime example_1
video.  The 15 s case is the same waveform repeated and truncated to 480000
samples (15 s at 32 kHz).  No resampling is needed; the input is already 32 kHz.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

DEFAULT_MP4 = Path(
    "/mnt/dache/models/MiniMax-H3-loras/MiniMax-H3-LoRA-LineartAnime/assets/example_1.mp4"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mp4", default=str(DEFAULT_MP4))
    ap.add_argument("--out", default="rt/test/ref/audio_encoder")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-v", "error", "-i", a.mp4, "-map", "0:a:0", "-vn",
        "-ac", "2", "-ar", "32000", "-f", "f32le", "pipe:1",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    wav = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy()
    np.save(out / "example1_audio.npy", wav)
    w15 = np.concatenate([wav] * 4, axis=1)[:, :480000].astype(np.float32)
    np.save(out / "audio15_audio.npy", w15)
    print(f"example1 {wav.shape}, audio15 {w15.shape}, wrote to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
