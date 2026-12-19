#!/usr/bin/env python3
"""M2 reference: one ViT transformer block, every stage captured.

Runs the reference block with forward hooks and dumps, for block `--block`:

  h_in      f32 [N,2048]   (the block input; N = 1792 tokens + 4 register + 1 cls)
  norm1     f32 [N,2048]   norm1(h_in.float())        (the model then casts to f16)
  q_raw     f16 [N,2048]   to_q output (bias included, f16 as the model computes it)
  k_raw, v_raw
  q_norm    f32 [N,2048]   norm_q(q_raw.float())      (cast to f16 for RoPE by the model)
  k_norm
  q_rope    f16 [N,2048]   post-RoPE q (what the attention receives)
  k_rope, v_attn
  attn_out  f16 [N,2048]   dispatch_attention_fn output
  o         f16 [N,2048]   to_out output
  h1        f32 [N,2048]   h_in + o * scale1
  norm2     f32 [N,2048]
  ff1       f16 [N,16384]  ff.net.0 (SwiGLU proj: up | gate)
  swiglu    f16 [N,8192]   up * silu(gate)
  ff2       f16 [N,2048]   ff.net.2
  h_out     f32 [N,2048]   h1 + ff2 * scale2

  .venv-xpu/bin/python rt/tools/vae_ref_block.py --block 0 --out /tmp/vae_m2_ref.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vae_ref_decode import LATENTS, N_COND_ROWS, VAE_DIR, load_vae

FRAMES, TH, TW = 7, 16, 16
TOK = FRAMES * TH * TW
SUF = 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/vae_m2_ref.npz")
    ap.add_argument("--latents", default=str(LATENTS))
    ap.add_argument("--tile", type=int, nargs=2, default=[0, 0])
    ap.add_argument("--clip", type=int, default=0)
    ap.add_argument("--block", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(32)
    vae = load_vae(torch.float32).eval()
    cfg = json.loads((VAE_DIR / "config.json").read_text())
    mean = torch.tensor(cfg["latents_mean"]).view(1, -1, 1, 1, 1)
    std = torch.tensor(cfg["latents_std"]).view(1, -1, 1, 1, 1)

    rows = np.load(args.latents)[N_COND_ROWS:]
    n = rows.shape[0] // 1008
    r = rows.reshape(1, n, 24, 42, 24, 1, 2, 2).transpose(0, 4, 1, 5, 2, 6, 3, 7)
    z = torch.from_numpy(np.ascontiguousarray(r.reshape(1, 24, n, 48, 84))) * std + mean
    h0t, w0t = args.tile
    z = z[:, :, args.clip * 5: args.clip * 5 + FRAMES, h0t:h0t + TH, w0t:w0t + TW].contiguous()

    dec = vae.decoder
    with torch.no_grad():
        h = vae.post_quant_conv(z).permute(0, 2, 3, 4, 1).reshape(1, TOK, 24)
        h = dec.proj_in(h)
        h = torch.cat([h, dec.register_tokens.expand(1, -1, -1), torch.zeros_like(h[:, :1, :])], dim=1)

        grids = [2.0 * (torch.arange(0.5, size, dtype=torch.float32) / size) - 1.0
                 for size in (FRAMES, TH, TW)]
        pos = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)
        pos = torch.cat([pos.unsqueeze(0), torch.zeros(1, SUF, 3)], dim=1)
        inv = 1.0 / 100.0 ** torch.arange(0, 1, 6 / 48, dtype=torch.float32)
        ang = 2.0 * np.pi * pos[:, :, :, None] * inv[None, None, None, :]
        ang = ang.flatten(2, 3).tile(2).unsqueeze(2)
        rotary = (ang.cos(), ang.sin())

        import diffusers.models.autoencoders.autoencoder_kl_minimax_h3 as h3
        cap: dict[str, torch.Tensor] = {}
        orig_dispatch = h3.dispatch_attention_fn

        def dispatch(q, k, v, **kw):
            cap["q_rope"] = q.detach().to(torch.float16).clone()
            cap["k_rope"] = k.detach().to(torch.float16).clone()
            cap["v_attn"] = v.detach().to(torch.float16).clone()
            out = orig_dispatch(q, k, v, **kw)
            cap["attn_out"] = out.detach().to(torch.float16).clone()
            return out

        h3.dispatch_attention_fn = dispatch
        blk = dec.transformer_blocks[args.block]

        def hook(name):
            def fn(_m, _i, out):
                cap[name] = (out[0] if isinstance(out, (tuple, list)) else out).detach().clone()
            return fn

        handles = [
            blk.norm1.register_forward_hook(hook("norm1")),
            blk.attn.to_q.register_forward_hook(hook("q_raw")),
            blk.attn.to_k.register_forward_hook(hook("k_raw")),
            blk.attn.to_v.register_forward_hook(hook("v_raw")),
            blk.attn.norm_q.register_forward_hook(hook("q_norm")),
            blk.attn.norm_k.register_forward_hook(hook("k_norm")),
            blk.attn.to_out[0].register_forward_hook(hook("o")),
            blk.norm2.register_forward_hook(hook("norm2")),
            blk.ff.net[0].proj.register_forward_hook(hook("ff1")),
            blk.ff.net[0].register_forward_hook(hook("swiglu")),
            blk.ff.net[2].register_forward_hook(hook("ff2")),
        ]
        h_in = h.clone()
        with torch.no_grad():
            h_out = blk(h, rotary)
        for x in handles:
            x.remove()
        h3.dispatch_attention_fn = orig_dispatch

    def f32(t):
        return t.detach().float().cpu().numpy()

    def f16(t):
        return t.detach().to(torch.float16).cpu().numpy()

    out = {
        "h_in": f32(h_in), "h_out": f32(h_out),
        "norm1": f32(cap["norm1"]), "norm2": f32(cap["norm2"]),
        "q_raw": f16(cap["q_raw"]), "k_raw": f16(cap["k_raw"]), "v_raw": f16(cap["v_raw"]),
        "q_norm": f32(cap["q_norm"]), "k_norm": f32(cap["k_norm"]),
        "q_rope": f16(cap["q_rope"]), "k_rope": f16(cap["k_rope"]), "v_attn": f16(cap["v_attn"]),
        "attn_out": f16(cap["attn_out"]), "o": f16(cap["o"]),
        "ff1": f16(cap["ff1"]),
        "swiglu": f16(cap["swiglu"]), "ff2": f16(cap["ff2"]),
        "h1": f32(h_in + cap["o"].float() * blk.scale1),
        "scale1": blk.scale1.detach().float().cpu().numpy(),
        "scale2": blk.scale2.detach().float().cpu().numpy(),
        "latents_mean": np.asarray(cfg["latents_mean"], np.float32),
        "latents_std": np.asarray(cfg["latents_std"], np.float32),
        "block": np.array(args.block),
    }
    # h1/h_out recomputed from the model's own residual path (exact same float math)
    np.savez(args.out, **out)
    print(f"wrote {args.out} block {args.block}: h_in {out['h_in'].shape}, ff1 {out['swiglu'].shape}")
    for k in ("h_in", "norm1", "q_raw", "q_norm", "q_rope", "attn_out", "o", "h1", "ff1", "swiglu", "ff2", "h_out"):
        a = out[k]
        print(f"  {k:9s} {a.shape} dtype {a.dtype} std {a.std():.5f} absmax {np.abs(a).max():.4f}")


if __name__ == "__main__":
    main()
