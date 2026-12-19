#!/usr/bin/env python3
"""M1 reference: the pre-block-0 hidden state and the RoPE tables for one tile clip.

Mirrors `MiniMaxH3VideoViTDecoder3d.forward` up to (not including) the first
transformer block, in fp32:

  z (1,24,7,16,16) -> post_quant_conv -> proj_in -> append 4 register + 1 zero cls
  -> position ids (per-tile normalized, suffix at 0) -> RoPE cos/sin (48 of 64 dims)

Writes `<out>` (.npz) with z, pqc_out, h0 [1,N+5,2048], cos/sin [N+5,48],
position_ids [N+5,3], plus the folded proj_in (`w_eff` [24,2048], `b_eff` [2048])
so the loader's fold can be checked element-wise.

  .venv-xpu/bin/python rt/tools/vae_ref_m1.py --out /tmp/vae_m1_ref.npz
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/vae_m1_ref.npz")
    ap.add_argument("--latents", default=str(LATENTS))
    ap.add_argument("--tile", type=int, nargs=2, default=[0, 0], help="latent origin h w")
    ap.add_argument("--clip", type=int, default=0)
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
    print(f"z tile {tuple(z.shape)}")

    with torch.no_grad():
        pqc = vae.post_quant_conv(z)
        h = pqc.permute(0, 2, 3, 4, 1).reshape(1, FRAMES * TH * TW, 24)
        h = vae.decoder.proj_in(h)
        reg = vae.decoder.register_tokens.expand(1, -1, -1)
        cls = torch.zeros_like(h[:, :1, :])
        h0 = torch.cat([h, reg, cls], dim=1)

    # position ids: per-axis 2*(i+0.5)/size - 1, suffix at 0
    grids = [2.0 * (torch.arange(0.5, size, dtype=torch.float32) / size) - 1.0
             for size in (FRAMES, TH, TW)]
    pos = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)
    suffix = torch.zeros(1, 5, 3)
    pos = torch.cat([pos.unsqueeze(0), suffix], dim=1)

    dim = 48  # int(attention_head_dim 64 * rope_dim_ratio 0.75)
    inv_freq = 1.0 / 100.0 ** torch.arange(0, 1, 2 * 3 / dim, dtype=torch.float32)
    angles = 2.0 * np.pi * pos[:, :, :, None] * inv_freq[None, None, None, :]
    angles = angles.flatten(2, 3).tile(2)
    cos, sin = torch.cos(angles), torch.sin(angles)

    # folded proj_in: y = pqc(z); h = proj_in(y).  W_eff = W_pi @ W_pqc
    w_pi = vae.decoder.proj_in.weight.detach().double()           # [2048,24]
    w_pqc = vae.post_quant_conv.weight.detach().view(24, 24).double()
    b_pi = vae.decoder.proj_in.bias.detach().double()
    b_pqc = vae.post_quant_conv.bias.detach().double()
    w_eff = (w_pi @ w_pqc)                                        # [2048,24]
    b_eff = b_pi + w_pi @ b_pqc

    np.savez(args.out,
             z=z.numpy(), pqc=pqc.numpy(), h0=h0.numpy(),
             cos=cos.numpy(), sin=sin.numpy(), position_ids=pos.numpy(),
             w_eff=w_eff.float().numpy(), b_eff=b_eff.float().numpy(),
             register_tokens=vae.decoder.register_tokens.detach().numpy(),
             latents_mean=np.asarray(cfg["latents_mean"], np.float32),
             latents_std=np.asarray(cfg["latents_std"], np.float32))
    print(f"wrote {args.out}: h0 {tuple(h0.shape)} cos {tuple(cos.shape)} "
          f"h0[0,0,:4]={h0[0,0,:4].tolist()}")
    print(f"  h0 std {float(h0.std()):.4f}  cos range [{float(cos.min()):.3f},{float(cos.max()):.3f}]")


if __name__ == "__main__":
    main()
