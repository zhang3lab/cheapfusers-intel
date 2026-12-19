#!/usr/bin/env python3
"""numpy reference for rt's text stream (context_embedder + 2 token-refiner blocks).

The token refiner is the one part of the real-input path that the block-level
checks do not cover (see REAL_INPUT.md): it is a plain pre-norm transformer
without AdaLN and without RoPE, over its own 1935-row document, and rt runs it
once on card 0.

    RT_DUMP_REAL=/tmp/rt_dump rt/build/rt --real ... --blocks 1 ...
    python3 rt/tools/real_ref_text.py /tmp/rt_dump
"""
import argparse
import os
import sys

import numpy as np

from real_ref import CASE, Ckpt, D, DI, H, DH, F, bf16, bf2f, rmsnorm


def attention(x, Wq, Wk, Wv, Wo, qw, kw, scale, only_attn=False):
    """one MiniMaxH3Attention forward: qkv -> qk-norm -> SDPA -> to_out"""
    n = x.shape[0]
    q = x @ Wq.T
    k = x @ Wk.T
    v = x @ Wv.T
    out = np.empty((n, DI), dtype=np.float64)
    for h in range(H):
        qh = q[:, h * DH:(h + 1) * DH]
        kh = k[:, h * DH:(h + 1) * DH]
        vh = v[:, h * DH:(h + 1) * DH]
        qh = qh * (1.0 / np.sqrt((qh * qh).mean(axis=-1, keepdims=True) + 1e-5)) * qw
        kh = kh * (1.0 / np.sqrt((kh * kh).mean(axis=-1, keepdims=True) + 1e-5)) * kw
        s = (qh @ kh.T) * scale
        s -= s.max(axis=1, keepdims=True)
        e = np.exp(s)
        p = e / e.sum(axis=1, keepdims=True)
        out[:, h * DH:(h + 1) * DH] = p @ vh
    return out if only_attn else out @ Wo.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--rows", type=int, default=0,
                    help="truncate the refiner document (RT_TEXT_ROWS: the attention is "
                         "the only row-coupling stage, so 128 rows check the whole refiner)")
    ap.add_argument("--case", default=CASE, help="fixture case directory")
    a = ap.parse_args()
    ck = Ckpt()

    import zipfile
    import io

    pp = a.case + "/prompt_embeds_vision_bfloat16.npz"
    if not os.path.exists(pp):
        pp = a.case + "/prompt_embeds_bfloat16.npz"
    z = zipfile.ZipFile(pp)
    pe = np.load(io.BytesIO(z.read("prompt_embeds.npy")))
    # rt: prompt embeds -> bf16 -> context_embedder (bf16 GEMM) + bias -> bf16
    if a.rows:
        pe = pe[:a.rows]
    emb = np.asarray(bf16(pe), dtype=np.float64)          # bf16() returns floats
    Wc = bf2f(ck.get("context_embedder.weight")).astype(np.float64)
    bc = bf2f(ck.get("context_embedder.bias")).astype(np.float64)
    h = np.asarray(bf16(emb @ Wc.T + bc), dtype=np.float64)

    def cmp(tag, ref):
        f = a.dump + f"/{tag}_c0.bin"
        try:
            got = bf2f(np.fromfile(f, dtype="<u2").reshape(ref.shape))
        except FileNotFoundError:
            print(f"{tag:16s} (no dump)")
            return
        rel = np.linalg.norm(got.astype(np.float64) - ref) / (np.linalg.norm(ref) + 1e-30)
        c = float(got.ravel() @ ref.ravel() / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-30))
        print(f"{tag:16s} relL2 {rel:10.3e} cos {c:.9f}  |rt| {np.abs(got).mean():.4f} "
              f"|ref| {np.abs(ref).mean():.4f}")

    cmp("text_ce", h)

    scale = 1.0 / np.sqrt(DH)
    for b in range(2):
        p = f"token_refiner.refiner_blocks.{b}."
        n1 = bf2f(ck.get(p + "norm1.weight")).astype(np.float64)
        n2 = bf2f(ck.get(p + "norm2.weight")).astype(np.float64)
        qw = bf2f(ck.get(p + "attn.norm_q.weight")).astype(np.float64)
        kw = bf2f(ck.get(p + "attn.norm_k.weight")).astype(np.float64)
        Wq = bf2f(ck.get(p + "attn.to_q.weight")).astype(np.float64)
        Wk = bf2f(ck.get(p + "attn.to_k.weight")).astype(np.float64)
        Wv = bf2f(ck.get(p + "attn.to_v.weight")).astype(np.float64)
        Wo = bf2f(ck.get(p + "attn.to_out.0.weight")).astype(np.float64)
        Wf = bf2f(ck.get(p + "ff.net.0.proj.weight")).astype(np.float64)
        Wd = bf2f(ck.get(p + "ff.net.2.weight")).astype(np.float64)
        t = np.asarray(bf16(rmsnorm(h, n1)), dtype=np.float64)
        cmp(f"text_b{b}_n1", t)
        q = t @ Wq.T
        k = t @ Wk.T
        v = t @ Wv.T
        qkv = np.concatenate([
            np.stack([(q[:, hh * DH:(hh + 1) * DH] *
                       (1.0 / np.sqrt((q[:, hh * DH:(hh + 1) * DH] ** 2).mean(-1, keepdims=True) + 1e-5)) *
                       qw) for hh in range(H)], axis=1).reshape(len(t), DI),
            np.stack([(k[:, hh * DH:(hh + 1) * DH] *
                       (1.0 / np.sqrt((k[:, hh * DH:(hh + 1) * DH] ** 2).mean(-1, keepdims=True) + 1e-5)) *
                       kw) for hh in range(H)], axis=1).reshape(len(t), DI),
            v], axis=1)
        cmp(f"text_b{b}_qkv", qkv)
        att = attention(t, Wq, Wk, Wv, Wo, qw, kw, scale, only_attn=True)
        cmp(f"text_b{b}_attn", att)
        out = np.asarray(bf16(att @ Wo.T), dtype=np.float64)
        cmp(f"text_b{b}_out", out)
        h = np.asarray(bf16(h + out), dtype=np.float64)
        cmp(f"text_b{b}_res1", h)
        t = np.asarray(bf16(rmsnorm(h, n2)), dtype=np.float64)
        fu = t @ Wf.T
        val, gate = fu[:, :F], fu[:, F:]
        ffv = val * (gate / (1.0 + np.exp(-gate)))
        ff = np.asarray(bf16(ffv @ Wd.T), dtype=np.float64)
        cmp(f"text_b{b}_ffn", ff)
        h = np.asarray(bf16(h + ff), dtype=np.float64)
        print(f"refiner block {b} done")
    fn = bf2f(ck.get("token_refiner.final_norm.weight")).astype(np.float64)
    ref = np.asarray(bf16(rmsnorm(h, fn)), dtype=np.float64)

    got = bf2f(np.fromfile(a.dump + "/text_emb_c0.bin", dtype="<u2").reshape(-1, D))
    rel = np.linalg.norm(got.astype(np.float64) - ref) / np.linalg.norm(ref)
    cos = float(got.ravel() @ ref.ravel() /
                (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-30))
    print(f"text_emb  relL2 {rel:.3e}  cos {cos:.9f}  |rt| {np.abs(got).mean():.4f} "
          f"|ref| {np.abs(ref).mean():.4f}  -> {'ok' if rel < 2e-2 else 'MISMATCH'}")
    return 0 if rel < 2e-2 else 1


if __name__ == "__main__":
    sys.exit(main())
