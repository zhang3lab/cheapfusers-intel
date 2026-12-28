#!/usr/bin/env python3
"""Reference planes for rt/test/vision_attn_bench (vision head_dim 72 -> 128).

The production H3 attention kernel is D128.  Vision heads are 72 wide, so this
generator zero-pads them to 128 and scales Q by sqrt(128/72): QK^T then uses the
kernel's 1/sqrt(128) scale and is mathematically the original 1/sqrt(72) score.
V's upper 56 dims are zero, so the output's upper 56 dims are dropped.

    python3 rt/test/vision_attn_ref.py <outdir> [S] [blocks...]

Writes q/k/v planes (one head, uint32 packed), ref_o_block{b}.f32 and
ref_blocks.txt.  A small NumPy D72 check verifies the padding/scaling equality.
"""
import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/dache/cheapattention-intel-xe_hpg/prod")
import packer  # noqa: E402

D = 128
DREAL = 72
QSCALE = (D / DREAL) ** 0.5


def bf16_bits(v):
    v = np.asarray(v, dtype=np.float32)
    return (v.view(np.uint32) >> 16).astype(np.uint16)


def as_f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def d72_ref(q, k, v, block):
    # q/k: [1][72][S], v: [1][72][S]; return [64][72].
    k = np.ascontiguousarray(k[0].T).astype(np.float64)
    v = v[0].astype(np.float64)
    q = np.ascontiguousarray(q[0][:, block * 64:(block + 1) * 64].T).astype(np.float64)
    scale = 1.0 / np.sqrt(float(DREAL))
    top = -np.inf
    for s in range(0, k.shape[0], 2048):
        top = max(top, float(((k[s:s + 2048] @ q.T) * scale).max()))
    numer = np.zeros((DREAL, 64))
    denom = np.zeros((64,))
    for s in range(0, k.shape[0], 2048):
        p = np.exp((k[s:s + 2048] @ q.T) * scale - top)
        numer += v[:, s:s + 2048] @ p
        denom += p.sum(axis=0)
    return (numer / np.maximum(denom, 1e-300)).T


def main():
    out = sys.argv[1]
    S = int(sys.argv[2]) if len(sys.argv) > 2 else 4032
    if len(sys.argv) > 3:
        blocks = [int(x) for x in sys.argv[3:]]
    else:
        nb = S // 64
        blocks = sorted(set(b for b in (0, 1, 4, nb // 2, nb - 1) if 0 <= b < nb))
    os.makedirs(out, exist_ok=True)
    rng = np.random.RandomState(11)

    def rnd(shape):
        v = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
        return bf16_bits(v)

    qb = rnd((DREAL, S))
    kb = rnd((DREAL, S))
    vb = rnd((DREAL, S))
    q72, k72, v72 = as_f32(qb)[None], as_f32(kb)[None], as_f32(vb)[None]

    # Zero-padded D128 planes.  Q is scaled so the kernel's 1/sqrt(128) matches
    # the vision 1/sqrt(72) score.
    qpad = np.zeros((D, S), dtype=np.uint16)
    kpad = np.zeros((D, S), dtype=np.uint16)
    vpad = np.zeros((D, S), dtype=np.uint16)
    qpad[:DREAL] = bf16_bits(q72[0] * QSCALE)
    kpad[:DREAL] = kb
    vpad[:DREAL] = vb
    q_raw, k_raw, v_raw = as_f32(qpad)[None], as_f32(kpad)[None], as_f32(vpad)[None]
    q_plane, k_plane, v_plane = packer.from_raw(k_raw, v_raw, q_raw)
    q_plane.tofile(os.path.join(out, "q_plane.bin"))
    k_plane.tofile(os.path.join(out, "k_plane.bin"))
    v_plane.tofile(os.path.join(out, "v_plane.bin"))

    maxdiff = 0.0
    for b in blocks:
        padded = packer.fp64_reference(k_raw, v_raw, q_raw, block=b).T
        want = d72_ref(q72, k72, v72, b)
        d = float(np.max(np.abs(padded[:, :DREAL] - want)))
        maxdiff = max(maxdiff, d)
        ref = np.ascontiguousarray(padded).astype(np.float32)
        ref.tofile(os.path.join(out, f"ref_o_block{b}.f32"))
    with open(os.path.join(out, "ref_blocks.txt"), "w") as f:
        f.write(" ".join(str(b) for b in blocks) + "\n")
    print(f"S={S} real_d={DREAL} padded={D} qscale={QSCALE}: planes written, "
          f"blocks={blocks}, D72-vs-padded maxdiff={maxdiff:.3e}")
    # BF16 rounding of q*4/3 is the only difference; ~1e-4 is expected.
    assert maxdiff < 2e-4, maxdiff


if __name__ == "__main__":
    main()
