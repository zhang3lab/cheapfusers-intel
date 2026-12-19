#!/usr/bin/env python3
"""Reference planes for rt/test/pack_test: run prod/packer.py on a random qkv stream.

    python3 rt/test/pack_ref.py <outdir> [S] [d] [di]

Writes qkv.bin ([S][3*di] uint16), q_plane.bin, k_plane.bin, v_plane.bin
(uint32, head 0 only).  The C++ pack_test must reproduce them bit for bit.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                "third_party", "cheapattention-intel"))
import packer  # noqa: E402


def main():
    out = sys.argv[1]
    S = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    d = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    di = int(sys.argv[4]) if len(sys.argv) > 4 else 128
    os.makedirs(out, exist_ok=True)
    rng = np.random.RandomState(7)
    qkv = rng.randint(0, 1 << 16, size=(S, 3 * di)).astype(np.uint16)
    qkv.tofile(os.path.join(out, "qkv.bin"))

    def as_f32(bits):  # uint16 bf16 bits -> float32 whose high half is bits
        return (bits.astype(np.uint32) << 16).view(np.float32)

    q_raw = as_f32(qkv[:, 0:di].T)[None]           # [1][di][S]
    k_raw = as_f32(qkv[:, di:2 * di].T)[None]
    v_raw = as_f32(qkv[:, 2 * di:3 * di].T)[None]
    q_plane, k_plane, v_plane = packer.from_raw(k_raw, v_raw, q_raw)
    q_plane.tofile(os.path.join(out, "q_plane.bin"))
    k_plane.tofile(os.path.join(out, "k_plane.bin"))
    v_plane.tofile(os.path.join(out, "v_plane.bin"))
    print(f"S={S} d={d} di={di}: q {q_plane.size} k {k_plane.size} v {v_plane.size} dwords")


if __name__ == "__main__":
    main()
