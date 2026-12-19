#!/usr/bin/env python3
"""Inputs + fp64 reference for rt/test/attn_test (one head, S small).

    python3 rt/test/attn_ref.py <outdir> [S]

Writes q/k/v planes (packed, uint32) and raw q/k/v (bf16 bits, [D][S] uint16)
plus ref_o_block{b}.f32 ([64][128] float32, row = query) for the blocks listed in
ref_blocks.txt: the first two, the middle and the last one -- the sample
`prod/verify_real.py` checks, so a segmented dispatch is verified at both ends of
the sequence and in the middle, not just at the start.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                "third_party", "cheapattention-intel"))
import packer  # noqa: E402

D = 128


def main():
    out = sys.argv[1]
    S = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    os.makedirs(out, exist_ok=True)
    rng = np.random.RandomState(11)

    def rnd(shape):
        v = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
        bits = (v.view(np.uint32) >> 16).astype(np.uint16)
        return bits

    # [D][S] bf16 bits
    qb = rnd((D, S))
    kb = rnd((D, S))
    vb = rnd((D, S))
    qb.tofile(os.path.join(out, "q_raw.bin"))
    kb.tofile(os.path.join(out, "k_raw.bin"))
    vb.tofile(os.path.join(out, "v_raw.bin"))

    def as_f32(bits):  # bf16 bits -> float32 with the same high half
        return (bits.astype(np.uint32) << 16).view(np.float32)

    q_raw = as_f32(qb)[None]
    k_raw = as_f32(kb)[None]
    v_raw = as_f32(vb)[None]
    q_plane, k_plane, v_plane = packer.from_raw(k_raw, v_raw, q_raw)
    q_plane.tofile(os.path.join(out, "q_plane.bin"))
    k_plane.tofile(os.path.join(out, "k_plane.bin"))
    v_plane.tofile(os.path.join(out, "v_plane.bin"))

    nb = S // 64
    blocks = sorted(set(b for b in (0, 1, 4, nb // 2, nb - 1) if 0 <= b < nb))
    for b in blocks:
        ref = packer.fp64_reference(k_raw, v_raw, q_raw, block=b)  # [D][64]
        ref = np.ascontiguousarray(ref.T).astype(np.float32)       # [64][D]
        ref.tofile(os.path.join(out, f"ref_o_block{b}.f32"))
    with open(os.path.join(out, "ref_blocks.txt"), "w") as f:
        f.write(" ".join(str(b) for b in blocks) + "\n")
    print(f"S={S}: q/k/v planes written, ref blocks {blocks}")


if __name__ == "__main__":
    main()
