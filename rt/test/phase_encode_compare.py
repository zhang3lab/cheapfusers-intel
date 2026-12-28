#!/usr/bin/env python3
"""Compare two encode-phase output directories (P=1 vs P=4, etc.).

  python rt/test/phase_encode_compare.py out/phase_encode_p1 out/phase_encode_p4
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

NAMES = ["prompt_embeds.npy", "image_latent.npy", "video_latent.npy",
         "audio_mean.npy", "audio_rows.npy"]


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    ok = True
    for name in NAMES:
        pa, pb = a / name, b / name
        if not pa.exists() or not pb.exists():
            print(f"{name:18s} skipped (missing in one output)")
            continue
        x, y = np.load(pa), np.load(pb)
        if x.shape != y.shape:
            print(f"{name:18s} SHAPE MISMATCH {x.shape} vs {y.shape}")
            ok = False
            continue
        d = x - y
        rel = float(np.sqrt((d * d).sum() / ((y * y).sum() + 1e-300)))
        cos = float((x * y).sum() / (np.sqrt((x * x).sum()) * np.sqrt((y * y).sum()) + 1e-300))
        bit = bool(np.array_equal(x, y))
        print(f"{name:18s} shape={x.shape} bitwise={bit} cos={cos:.9f} rel={rel:.4g} "
              f"maxabs={float(np.abs(d).max()):.4g}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
