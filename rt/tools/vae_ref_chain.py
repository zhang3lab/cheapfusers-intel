#!/usr/bin/env python3
"""Reference 36-block chain, dumping h after selected blocks (M3 debugging).

  .venv-xpu/bin/python rt/tools/vae_ref_chain.py --out /tmp/m3ref --blocks 0,1,2,3,7,15,23,31,35
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vae_ref_decode import LATENTS, N_COND_ROWS, VAE_DIR, load_vae

FRAMES, TH, TW = 7, 16, 16
TOK = FRAMES * TH * TW


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/m3ref")
    ap.add_argument("--blocks", default="0,1,2,3,7,15,23,31,35")
    ap.add_argument("--tile", type=int, nargs=2, default=[0, 0])
    ap.add_argument("--clip", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    want = sorted({int(x) for x in args.blocks.split(",")})
    torch.set_num_threads(32)
    vae = load_vae(torch.float32).eval()
    cfg = json.loads((VAE_DIR / "config.json").read_text())
    mean = torch.tensor(cfg["latents_mean"]).view(1, -1, 1, 1, 1)
    std = torch.tensor(cfg["latents_std"]).view(1, -1, 1, 1, 1)
    rows = np.load(LATENTS)[N_COND_ROWS:]
    n = rows.shape[0] // 1008
    r = rows.reshape(1, n, 24, 42, 24, 1, 2, 2).transpose(0, 4, 1, 5, 2, 6, 3, 7)
    z = torch.from_numpy(np.ascontiguousarray(r.reshape(1, 24, n, 48, 84))) * std + mean
    h0, w0 = args.tile
    z = z[:, :, args.clip * 5: args.clip * 5 + FRAMES, h0:h0 + TH, w0:w0 + TW].contiguous()
    dec = vae.decoder
    with torch.no_grad():
        h = vae.post_quant_conv(z).permute(0, 2, 3, 4, 1).reshape(1, TOK, 24)
        h = dec.proj_in(h)
        h = torch.cat([h, dec.register_tokens.expand(1, -1, -1), torch.zeros_like(h[:, :1, :])], dim=1)
        grids = [2.0 * (torch.arange(0.5, s, dtype=torch.float32) / s) - 1.0 for s in (FRAMES, TH, TW)]
        pos = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)
        pos = torch.cat([pos.unsqueeze(0), torch.zeros(1, 5, 3)], dim=1)
        inv = 1.0 / 100.0 ** torch.arange(0, 1, 6 / 48, dtype=torch.float32)
        ang = 2.0 * np.pi * pos[:, :, :, None] * inv[None, None, None, :]
        ang = ang.flatten(2, 3).tile(2).unsqueeze(2)
        rot = (ang.cos(), ang.sin())
        np.save(out / "h_in.npy", h[0].numpy())
        for b in range(36):
            h = dec.transformer_blocks[b](h, rot)
            if b in want:
                np.save(out / f"h_b{b:02d}.npy", h[0].float().numpy())
                print(f"  block {b}: std {float(h.std()):.5f} absmax {float(h.abs().max()):.3f}", flush=True)
        h = dec.norm_out(h)
        np.save(out / "norm_out.npy", h[0].float().numpy())
        p = dec.proj_out(h)
        np.save(out / "proj.npy", p[0].float().numpy())
    print("wrote", out)


if __name__ == "__main__":
    main()
