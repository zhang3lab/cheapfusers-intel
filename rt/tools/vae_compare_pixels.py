#!/usr/bin/env python3
"""Compare two `pixels_*.npy` (uint8, [T,H,W,3]) decodes: PSNR, 8-bit LSB spread.

  .venv-xpu/bin/python rt/tools/vae_compare_pixels.py /tmp/vae_ref/pixels_fp32.npy /tmp/vae_tile_fp16/pixels_fp16.npy
"""
from __future__ import annotations

import sys

import numpy as np


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    a = np.load(sys.argv[1], mmap_mode="r")
    b = np.load(sys.argv[2], mmap_mode="r")
    if a.shape != b.shape:
        raise SystemExit(f"shape mismatch: {a.shape} vs {b.shape}")
    print(f"{sys.argv[1]}  vs  {sys.argv[2]}   shape {a.shape}")

    # PSNR on the [0,1] scale: uint8 / 255
    lsb = np.abs(a.astype(np.int16) - b.astype(np.int16))
    mse = float((lsb.astype(np.float64) ** 2).mean()) / (255.0 ** 2)
    psnr = float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)
    print(f"PSNR {psnr:.2f} dB   mean|LSB| {lsb.mean():.4f}   max LSB {lsb.max()}")
    print(f"identical {np.mean(lsb == 0):.4f}    <=1 LSB {np.mean(lsb <= 1):.4f}    "
          f">2 LSB {np.mean(lsb > 2):.5f}")
    # per-frame PSNR spread, to spot clip/tile seams
    per = []
    for t in range(a.shape[0]):
        d = lsb[t].astype(np.float64) / 255.0
        m = float((d ** 2).mean())
        per.append(float("inf") if m == 0 else 10 * np.log10(1.0 / m))
    per = np.array(per)
    print(f"per-frame PSNR: min {per.min():.2f}  median {np.median(per):.2f}  max {per.max():.2f} dB")


if __name__ == "__main__":
    main()
