#!/usr/bin/env python3
"""Compare two rt output dumps bit for bit (and report a numeric fallback).

    python3 rt/test/compare.py a/y_p1.bin b/y_p3.bin
"""
import sys

import numpy as np


def main():
    a = np.fromfile(sys.argv[1], dtype=np.uint16)
    b = np.fromfile(sys.argv[2], dtype=np.uint16)
    if a.size != b.size:
        print(f"size mismatch: {a.size} vs {b.size}")
        return 1
    eq = np.array_equal(a, b)
    af = (a.astype(np.uint32) << 16).view(np.float32)
    bf = (b.astype(np.uint32) << 16).view(np.float32)
    diff = np.abs(af - bf)
    rel = np.sqrt((diff.astype(np.float64) ** 2).mean()) / (np.sqrt((af.astype(np.float64) ** 2).mean()) + 1e-30)
    print(f"values {a.size}: bitwise {'IDENTICAL' if eq else 'DIFFER'}; max|diff| {diff.max():.6g}, relL2 {rel:.3g}")
    return 0 if eq else 2


if __name__ == "__main__":
    sys.exit(main())
