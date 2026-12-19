#!/usr/bin/env python3
"""Stage-by-stage numpy reference for rt's real-input path (no torch).

Reads rt's `RT_DUMP_REAL=<dir>` dumps and recomputes each stage from the
checkpoint and the fixtures, so a layout bug shows up at the stage that has it
instead of only as a wrong velocity after 50 blocks.

    RT_DUMP_REAL=/tmp/rt_dump rt/build/rt --real ... --blocks 1 ...
    python3 rt/tools/real_ref.py /tmp/rt_dump

Stages checked (see REAL_INPUT.md):
    temb        time_proj + time_embedder + silu + bf16
    ada table   adaln_proj layout, bias, norm fold
    h rows      proj_in(anchors) + bias, packed-row bookkeeping
    n1 rows     norm1 + per-row adaLN (table row ts*3+tag)
    qkv rows    QKV GEMM + QK-RMSNorm + 3-axis RoPE
    y rows      to_out projection of rt's own attention output
    n2 rows     gated residual + norm2 + adaLN
    ffn rows    SwiGLU FFN
    x1 rows     second gated residual
    v rows      norm_out + proj_out (the velocity)
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

MODEL = "/mnt/dache/models/MiniMax-H3/transformer"
CASE = "/mnt/dache/cheapfusers/fixtures/h3/case-I2VA"
LADDER = CASE + "/denoise_steps_57_b50_cuda_ladder"
D, F, H, DH, DI = 5376, 14336, 56, 128, 7168
TEMB_DIM, TEXT_DIM, FREQ_DIM, PATCH, ADALN_N = 2688, 5120, 256, 96, 96768
ROPE_F, ROPE = 16, 96
EPS = 1e-5


# ---------------------------------------------------------------- checkpoint
class Ckpt:
    def __init__(self, path=MODEL):
        self.idx = json.load(open(os.path.join(path, "diffusion_pytorch_model.safetensors.index.json")))[
            "weight_map"]
        self.path = path
        self._open = {}

    def _hdr(self, shard):
        if shard not in self._open:
            f = open(os.path.join(self.path, shard), "rb")
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
            self._open[shard] = (f, n, hdr)
        return self._open[shard]

    def get(self, name):
        shard = self.idx[name]
        f, n, hdr = self._hdr(shard)
        d = hdr[name]
        a, b = d["data_offsets"]
        f.seek(8 + n + a)
        raw = f.read(b - a)
        if d["dtype"] == "BF16":
            arr = np.frombuffer(raw, dtype="<u2").reshape(d["shape"])
            return arr
        return np.frombuffer(raw, dtype="<f4").reshape(d["shape"])


def bf2f(w):
    return (w.astype(np.uint32) << 16).view(np.float32)


def f2bf(x):
    """round-to-nearest-even f32 -> bf16 words"""
    u = np.asarray(x, dtype=np.float32).view(np.uint32).copy()
    lsb = (u >> 16) & 1
    u += 0x7FFF + lsb
    return (u >> 16).astype(np.uint16)


def bf16(x):
    return bf2f(f2bf(x))


def rmsnorm(x, w, eps=EPS):
    x = np.asarray(x, dtype=np.float64)
    inv = 1.0 / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return x * inv * np.asarray(w, dtype=np.float64)


def load_dump(d, name):
    for c in range(8):
        p = os.path.join(d, f"{name}_c{c}.bin")
        if os.path.exists(p):
            return c, p
    return None, None


def rel(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    d = a - b
    return np.linalg.norm(d) / (np.linalg.norm(b) + 1e-300)


def cos(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def report(tag, got, want):
    r = rel(got, want)
    c = cos(got, want)
    mx = float(np.abs(np.asarray(got, np.float64) - np.asarray(want, np.float64)).max())
    ok = r < 2e-2 and c > 0.999
    print(f"{tag:22s} relL2 {r:10.3e}  cos {c:.9f}  max|d| {mx:10.3e}  "
          f"|want| {np.abs(np.asarray(want, np.float64)).mean():.4f}  {'ok' if ok else 'MISMATCH'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--row0", type=int, default=3583, help="first packed row of the dump")
    ap.add_argument("--nrows", type=int, default=64)
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--no-check", action="store_true", help="print the reference values only")
    ap.add_argument("--case", default=CASE, help="fixture case directory")
    ap.add_argument("--steps-dir", default=None,
                    help="denoise-steps directory (default: case/denoise_steps_57_b50_cuda_ladder)")
    a = ap.parse_args()

    ck = Ckpt()
    case = a.case
    ladder = a.steps_dir or os.path.join(case, "denoise_steps_57_b50_cuda_ladder")
    r0 = a.row0
    pp = os.path.join(case, "prompt_embeds_vision_bfloat16.npz")
    if not os.path.exists(pp):
        pp = os.path.join(case, "prompt_embeds_bfloat16.npz")
    n_text = int(np.load(pp)["prompt_embeds"].shape[0])
    tags = np.load(os.path.join(ladder, "token_tags.npy"))
    audio = np.flatnonzero(tags == 2)
    if audio.size == 0:
        raise SystemExit("no audio rows in token_tags")
    audio_start = int(audio[0])
    video_start = audio_start
    while video_start < len(tags) and tags[video_start] == 2:
        video_start += 1
    n_cond = audio_start - n_text
    anchor = n_cond > 0 and r0 < audio_start
    vid0 = (r0 - n_text) if anchor else n_cond + (r0 - video_start)
    assert r0 >= n_text, "row0 must be past the text rows"

    x_in = np.load(os.path.join(ladder, f"x_in_{a.step}.npy"))
    v_ref = np.load(os.path.join(ladder, f"v_{a.step}.npy"))
    pos = np.load(os.path.join(ladder, "position_ids.npy"))
    z = np.load(os.path.join(case, "schedule.npz"))
    ts_v = z["timesteps_video"].astype(np.float32)
    ts_a = z["timesteps_audio"].astype(np.float32)
    t_v, t_a = float(ts_v[a.step]), float(ts_a[a.step])
    t_c = max(t_v, 0.999) if n_cond > 0 else None
    uniq = sorted({t_v, t_a, t_c}) if (n_cond > 0 and t_a != t_v) else sorted({x for x in (t_v, t_a, t_c) if x is not None})
    print(f"step {a.step}: t_video {t_v:.9g} t_audio {t_a:.9g} " +
          (f"t_cond {t_c:.9g} " if t_c is not None else "no condition ") + f"-> {uniq}")
    T = len(uniq)
    print(f"layout: text {n_text} cond {n_cond} audio {video_start - audio_start} video {len(tags)-video_start}")

    # ---------------------------------------------------------------- temb
    half = FREQ_DIM // 2
    ex = -np.log(10000.0) * np.arange(half, dtype=np.float64) / half
    emb = np.exp(ex)
    temb_in = np.concatenate(
        [np.cos(np.array(uniq)[:, None] * emb[None, :]), np.sin(np.array(uniq)[:, None] * emb[None, :])],
        axis=-1).astype(np.float32)
    w1 = ck.get("time_embedder.linear_1.weight").astype(np.float64)
    b1 = ck.get("time_embedder.linear_1.bias").astype(np.float64)
    w2 = ck.get("time_embedder.linear_2.weight").astype(np.float64)
    b2 = ck.get("time_embedder.linear_2.bias").astype(np.float64)
    temb = temb_in.astype(np.float64) @ w1.T + b1
    temb = temb * (1.0 / (1.0 + np.exp(-temb)))       # silu
    temb = temb @ w2.T + b2                            # time_embedder output, fp32
    # every AdaLN projection / norm_out reads `silu(temb).to(bf16)`
    sb = bf16(temb / (1.0 + np.exp(-temb)))
    c, p = load_dump(a.dump, "temb")
    if p:
        got = bf2f(np.fromfile(p, dtype="<u2").reshape(-1)).reshape(-1, TEMB_DIM)
        ok = report("temb", got[:T], sb) if not a.no_check else True
        if not a.no_check and not ok:
            print("  (temb is the input of every AdaLN projection: stop here)")

    # ---------------------------------------------------------------- ada table
    W_ada = ck.get("transformer_blocks.0.adaln_proj.linear.weight")
    b_ada = bf2f(ck.get("transformer_blocks.0.adaln_proj.linear.bias"))
    sbf = np.asarray(sb, dtype=np.float64)   # bf16() already returns floats
    out = sbf @ bf2f(W_ada).astype(np.float64).T + b_ada
    out = np.asarray(bf16(out), dtype=np.float64)   # the reference's bf16 linear output
    n1w = bf2f(ck.get("transformer_blocks.0.norm1.weight"))
    n2w = bf2f(ck.get("transformer_blocks.0.norm2.weight"))
    tab = np.zeros((6, T * 3, D), dtype=np.float64)
    for p_ in range(6):
        for t in range(T):
            for m in range(3):
                base = m * (6 * D) + p_ * D
                src = out[t, base:base + D]
                if p_ == 1:
                    tab[p_, t * 3 + m] = n1w * (1.0 + src)
                elif p_ == 4:
                    tab[p_, t * 3 + m] = n2w * (1.0 + src)
                else:
                    tab[p_, t * 3 + m] = src
    c, p = load_dump(a.dump, f"ada_l0")
    if p:
        got = np.fromfile(p, dtype="<f4").reshape(6, 9, D)
        if not a.no_check:
            ok = report("ada b_msa(msa)", got[0, :T * 3], tab[0, :T * 3])
            ok &= report("ada a_msa", got[1, :T * 3], tab[1, :T * 3])
            ok &= report("ada g_msa", got[2, :T * 3], tab[2, :T * 3])
            ok &= report("ada a_mlp", got[4, :T * 3], tab[4, :T * 3])

    # ---------------------------------------------------------------- packed H
    wpi = ck.get("proj_in.weight").astype(np.float64)
    bpi = ck.get("proj_in.bias").astype(np.float64)
    h_ref = bf16(x_in[vid0:vid0 + a.nrows].astype(np.float64) @ wpi.T + bpi)
    c, p = load_dump(a.dump, "h_rows")
    H_got = None
    if p:
        H_got = bf2f(np.fromfile(p, dtype="<u2").reshape(-1, D))
        if not a.no_check:
            report("h rows (proj_in)", H_got, h_ref)

    # adaLN row of these rows: ts_idx*3 + tag; video @ t_video, tag 0
    ts_idx = uniq.index(t_c if anchor else t_v)
    ix = ts_idx * 3 + 0
    if H_got is not None and not a.no_check:
        n1 = bf16(tab[1, ix] * rmsnorm(H_got, np.ones(D)) + tab[0, ix])
        c, p = load_dump(a.dump, "n1_rows")
        if p:
            report("n1 rows (norm1+ada)", bf2f(np.fromfile(p, dtype="<u2").reshape(-1, D)), n1)

        # qkv + qk-norm + rope
        Wq = bf2f(ck.get("transformer_blocks.0.attn.to_q.weight")).astype(np.float64)
        Wk = bf2f(ck.get("transformer_blocks.0.attn.to_k.weight")).astype(np.float64)
        Wv = bf2f(ck.get("transformer_blocks.0.attn.to_v.weight")).astype(np.float64)
        n1f = np.asarray(n1, dtype=np.float64)
        q = n1f @ Wq.T
        k = n1f @ Wk.T
        v = n1f @ Wv.T
        qw = bf2f(ck.get("transformer_blocks.0.attn.norm_q.weight")).astype(np.float64)
        kw = bf2f(ck.get("transformer_blocks.0.attn.norm_k.weight")).astype(np.float64)
        inv_f = 1.0 / (10000.0 ** (np.arange(0, 2 * ROPE_F, 2, dtype=np.float64) / (2 * ROPE_F)))
        rows = np.arange(r0, r0 + a.nrows)
        fr = pos[rows].astype(np.float64)[:, :, None] * inv_f[None, None, :]     # (n,3,F)
        ang = fr.reshape(len(rows), 3 * ROPE_F)                                  # t,h,w -> 48
        ang = np.concatenate([ang, ang], axis=-1)
        cs, sn = np.cos(ang), np.sin(ang)

        def qk(tt):
            o = tt.reshape(a.nrows, H, DH)
            on = rmsnorm(o, np.ones(DH)) * (qw if tt is q else kw)
            x1, x2 = on[..., :ROPE // 2], on[..., ROPE // 2:ROPE]
            rot = np.concatenate([-x2, x1], axis=-1)
            on = on.copy()
            on[..., :ROPE] = on[..., :ROPE] * cs[:, None, :] + rot * sn[:, None, :]
            return on.reshape(a.nrows, DI)

        qr, kr = qk(q), qk(k)
        qkv_ref = np.concatenate([qr, kr, v], axis=-1)
        c, p = load_dump(a.dump, "qkv_rows")
        if p:
            qkv_got = bf2f(np.fromfile(p, dtype="<u2").reshape(-1, 3 * DI))
            report("qkv rows (QK+rope)", qkv_got, qkv_ref)
            # which third is off?
            for i, nm in enumerate(("Q", "K", "V")):
                report(f"  {nm} third", qkv_got[:, i * DI:(i + 1) * DI],
                       qkv_ref[:, i * DI:(i + 1) * DI])

        # attention output -> to_out
        c, p = load_dump(a.dump, "o_rows")
        if p:
            o = bf2f(np.fromfile(p, dtype="<u2").reshape(-1, DI)).astype(np.float64)
            Wo = bf2f(ck.get("transformer_blocks.0.attn.to_out.0.weight")).astype(np.float64)
            y_ref = bf16(o @ Wo.T)
            c, p = load_dump(a.dump, "y_rows")
            if p:
                report("y rows (to_out)", bf2f(np.fromfile(p, dtype="<u2").reshape(-1, D)), y_ref)

            # gated residual + norm2 + adaLN
            x1 = bf16(np.asarray(H_got, np.float64) + tab[2, ix] * y_ref)
            n2 = bf16(tab[4, ix] * rmsnorm(x1, np.ones(D)) + tab[3, ix])
            c, p = load_dump(a.dump, "n2_rows")
            if p:
                report("n2 rows", bf2f(np.fromfile(p, dtype="<u2").reshape(-1, D)), n2)

            # FFN: [value | gate] halves, value * silu(gate), then down
            n2f = np.asarray(n2, dtype=np.float64)
            Wf = bf2f(ck.get("transformer_blocks.0.ff.net.0.proj.weight")).astype(np.float64)
            Wd = bf2f(ck.get("transformer_blocks.0.ff.net.2.weight")).astype(np.float64)
            fu = n2f @ Wf.T
            val, gate = fu[:, :F], fu[:, F:]
            ff = bf16((val * (gate / (1.0 + np.exp(-gate)))) @ Wd.T)
            c, p = load_dump(a.dump, "ffn_rows")
            if p:
                report("ffn rows", bf2f(np.fromfile(p, dtype="<u2").reshape(-1, D)), ff)

            xout = bf16(np.asarray(x1, np.float64) + tab[5, ix] * np.asarray(ff, np.float64))
            c, p = load_dump(a.dump, "x1_rows")
            if p:
                report("x1 rows (block out)", bf2f(np.fromfile(p, dtype="<u2").reshape(-1, D)), xout)

                # norm_out + proj_out -> the velocity of these rows
                lin = bf2f(ck.get("norm_out.linear.weight")).astype(np.float64)
                lb = bf2f(ck.get("norm_out.linear.bias")).astype(np.float64)
                nw = bf2f(ck.get("norm_out.norm.weight")).astype(np.float64)
                mo = sbf[ts_idx] @ lin.T + lb
                mo = np.asarray(bf16(mo), dtype=np.float64)
                shift, scale = mo[:D], mo[D:]
                h = bf16(rmsnorm(xout, np.ones(D)) * (1.0 + scale) + shift)
                Wo2 = ck.get("proj_out.weight").astype(np.float64)
                bo = ck.get("proj_out.bias").astype(np.float64)
                vv = np.asarray(h, dtype=np.float64) @ Wo2.T + bo
                # rt's v for these rows (single block, so it need not match the fixture)
                vfile = os.path.join(os.path.dirname(os.path.abspath(a.dump)), "v.npy")
                print(f"  velocity of these rows: numpy |v| = {np.abs(vv).mean():.4f} "
                      f"(fixture |v| = {np.abs(v_ref[vid0:vid0 + a.nrows]).mean():.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
