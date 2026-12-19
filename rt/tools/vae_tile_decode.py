#!/usr/bin/env python3
"""Decode the full 57-latent video *tile by tile* on one card (the rt blueprint).

`vae_ref_decode.py` calls the reference `decode()` in one go, which needs the whole
192x1344x768 output resident (OOM on an 8 GiB card with the fp16 weights). This
script instead:

  1. splits the latent grid with the reference's own `_split_tiles` (7x4 = 28 tiles),
  2. decodes each tile's 192 frames with the reference's own `_decode` (which only
     does the temporal 5+2 chunking + blend, because a 256 px tile never splits
     spatially),
  3. stitches the 28 tiles on the host with the reference's own `_stitch_tiles`.

Space and time blending commute (linear, different axes), so the result equals
`decode()` up to fp accumulation order.

  .venv-xpu/bin/python rt/tools/vae_tile_decode.py --dtype fp16 --device xpu --out /tmp/vae_tile_fp16
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vae_ref_decode import LATENTS, N_COND_ROWS, PIXEL_MEAN, PIXEL_STD, load_vae, VAE_DIR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="fp16", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", default="/tmp/vae_tile")
    ap.add_argument("--latents", default=str(LATENTS))
    args = ap.parse_args()

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    vae = load_vae(dtype)
    if args.device != "cpu":
        vae = vae.to(args.device)
    print(f"loaded {args.dtype} in {time.time() - t0:.1f}s", flush=True)

    cfg = json.loads((VAE_DIR / "config.json").read_text())
    mean = torch.tensor(cfg["latents_mean"]).view(1, -1, 1, 1, 1)
    std = torch.tensor(cfg["latents_std"]).view(1, -1, 1, 1, 1)
    rows = np.load(args.latents)[N_COND_ROWS:]
    n = rows.shape[0] // 1008
    r = rows.reshape(1, n, 24, 42, 24, 1, 2, 2).transpose(0, 4, 1, 5, 2, 6, 3, 7)
    z = torch.from_numpy(np.ascontiguousarray(r.reshape(1, 24, n, 48, 84))) * std + mean
    z = z.to(device=args.device, dtype=dtype)

    ratio = vae.spatial_compression_ratio
    height, width = z.shape[-2] * ratio, z.shape[-1] * ratio
    ys, yl, yo = vae._split_tiles(height, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height)
    xs, xl, xo = vae._split_tiles(width, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width)
    print(f"tiles {len(ys)}x{len(xs)} = {len(ys) * len(xs)}, overlaps y={yo} x={xo}", flush=True)

    tiles: list[list[torch.Tensor]] = [[] for _ in ys]
    t0 = time.time()
    for i, y0 in enumerate(ys):
        for j, x0 in enumerate(xs):
            z_tile = z[..., y0 // ratio:(y0 + yl[i]) // ratio, x0 // ratio:(x0 + xl[j]) // ratio].contiguous()
            with torch.no_grad():
                y = vae._decode(z_tile)[0]          # temporal chunking only (single spatial tile)
            tiles[i].append(y.float().cpu())         # host, f32: the blend below stays f32
            del y
            if args.device != "cpu":
                torch.xpu.empty_cache()
        print(f"  row {i + 1}/{len(ys)} done ({time.time() - t0:.0f}s, "
              f"{torch.xpu.memory_allocated() / 2**30:.2f} GiB on device)" if args.device != "cpu"
              else f"  row {i + 1}/{len(ys)} done ({time.time() - t0:.0f}s)", flush=True)

    full = vae._stitch_tiles(tiles, yo, xo)                 # host tensors; blend is f32
    print(f"stitched {tuple(full.shape)} in {time.time() - t0:.0f}s", flush=True)

    pixels = (full * PIXEL_STD + PIXEL_MEAN).clamp(0, 1)
    u8 = (pixels * 255).round().to(torch.uint8).permute(0, 2, 3, 4, 1).contiguous()
    np.save(out / f"pixels_{args.dtype}.npy", u8[0].numpy())   # drop the batch dim
    frames = [0, u8.shape[1] // 3, 2 * u8.shape[1] // 3, u8.shape[1] - 1]
    np.save(out / f"pixels_{args.dtype}_fp32.npy", pixels[0, :, frames].permute(1, 2, 3, 0).contiguous().numpy())
    (out / f"meta_{args.dtype}.json").write_text(json.dumps({
        "source_latents": args.latents, "dtype": args.dtype, "device": args.device,
        "tile_grid": [len(ys), len(xs)], "y_starts": ys, "x_starts": xs,
        "y_overlaps": yo, "x_overlaps": xo,
        "pixel_shape_T_H_W_C": list(u8.shape[1:]), "fps": 24, "sample_frames": frames,
    }, indent=2))
    print(f"wrote {out}/pixels_{args.dtype}.npy", flush=True)


if __name__ == "__main__":
    main()
