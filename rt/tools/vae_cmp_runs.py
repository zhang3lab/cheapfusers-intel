#!/usr/bin/env python3
"""Per-frame diff table for two `pixels_rt.npy` files (same binary, run twice).

  .venv/bin/python rt/tools/vae_cmp_runs.py A/pixels_rt.npy B/pixels_rt.npy [--tiles]

Prints the frames that differ, the diff size and max |LSB|, and groups the frames
into contiguous windows (a pass is 34 frames, so a window tells whether a whole
pass or only a few frames inside it moved).
"""
from __future__ import annotations

import sys

import numpy as np

TILES_Y, TILES_X = 4, 7
Y_START = [0, 160, 336, 512]
Y_KEEP = [160, 176, 176, 256]   # kept rows per tile row (256 - overlap)
X_START = [0, 176, 352, 528, 704, 896, 1088]
X_KEEP = [176, 176, 176, 176, 192, 192, 256]


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    tiles = "--tiles" in sys.argv
    a = np.load(sys.argv[1], mmap_mode="r")
    b = np.load(sys.argv[2], mmap_mode="r")
    if a.shape != b.shape:
        raise SystemExit(f"shape mismatch: {a.shape} vs {b.shape}")
    n = a.shape[0]
    print(f"A {sys.argv[1]}\nB {sys.argv[2]}\nshape {a.shape}  ({n} frames)")

    bad = []
    per = []
    for t in range(n):
        d = np.abs(a[t].astype(np.int16) - b[t].astype(np.int16))
        cnt = int(np.count_nonzero(d))
        per.append((t, cnt, int(d.max()), int(np.count_nonzero(d > 1))))
        if cnt:
            bad.append(t)
    per = np.array(per)
    tot = int(per[:, 1].sum())
    nbytes = int(a.size)
    print(f"differing bytes {tot} / {nbytes} ({100.0 * tot / nbytes:.4f} %), max LSB {per[:, 2].max()}")
    print(f"frames with a diff: {len(bad)} / {n}")

    # contiguous windows
    wins = []
    for t in bad:
        if wins and t == wins[-1][1] + 1:
            wins[-1][1] = t
        else:
            wins.append([t, t])
    print("windows: " + ", ".join(f"{w[0]}-{w[1]} ({w[1] - w[0] + 1}f)" for w in wins))

    print("\n frame   diffpx    maxLSB   >1LSB   frac%")
    for t, cnt, mx, g1 in per:
        if cnt:
            print(f"  {t:4d}  {cnt:8d}   {mx:5d}  {g1:6d}  {100.0 * cnt / a[0].size:7.4f}")

    if tiles:
        # which tiles contain differences (a diff in a tile's kept area)
        print("\n tile (row,col)  diffpx per tile (kept area only)")
        for i in range(TILES_Y):
            for j in range(TILES_X):
                ys, xs = Y_START[i], X_START[j]
                sub = np.abs(a[:, ys:ys + Y_KEEP[i], xs:xs + X_KEEP[j]].astype(np.int16)
                            - b[:, ys:ys + Y_KEEP[i], xs:xs + X_KEEP[j]].astype(np.int16))
                c = int(np.count_nonzero(sub))
                if c:
                    print(f"  row {i} col {j} (frames all)  {c}")


if __name__ == "__main__":
    main()
