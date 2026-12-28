#!/usr/bin/env python3
"""Reference MiniMax-H3 video VAE encoder (diffusers, released FP32 recipe).

  .venv-cuda/bin/python rt/tools/vae_encoder_ref.py \
      --pixels keyframe_pixels_norm.npy --out ref/

`pixels` is f32 `[3, F, H, W]` already normalized with the VAE's ImageNet
mean/std.  The script materializes only `encoder.*` and `quant_conv.*` (the
decoder is not needed) and writes:
  moments.npy  [48, T, H/16, W/16]  raw quant_conv output
  latent.npy   [24, T, H/16, W/16]  posterior sample -> f16 -> normalized

Tiling follows AutoencoderKLMiniMaxH3's defaults (256 px tiles, 64 px overlap).
Use `--no-tiling` for a single-tile debugging reference.  The test's fixed
reference was generated with `--threads 4`, matching fixtures/h3's builders.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

VAE = Path("/mnt/dache/models/MiniMax-H3/vae")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pixels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vae", default=str(VAE))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--no-tiling", action="store_true")
    ap.add_argument("--mode", choices=["sample", "mean"], default="sample")
    a = ap.parse_args()

    from diffusers import AutoencoderKLMiniMaxH3
    from safetensors import safe_open

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pixels = np.load(a.pixels)
    if pixels.ndim != 4 or pixels.shape[0] != 3:
        raise SystemExit(f"expected [3,F,H,W] pixels, got {pixels.shape}")
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)

    ck = Path(a.vae)
    cfg = AutoencoderKLMiniMaxH3.load_config(str(ck), subfolder=None)
    with torch.device("meta"):
        vae = AutoencoderKLMiniMaxH3.from_config(cfg)
    index = json.loads((ck / "diffusion_pytorch_model.safetensors.index.json").read_text())
    wanted = [n for n in index["weight_map"]
              if n.startswith("encoder.") or n.startswith("quant_conv.")]
    by_file: dict[str, list[str]] = {}
    for n in wanted:
        by_file.setdefault(index["weight_map"][n], []).append(n)
    state = {}
    for shard, names in by_file.items():
        with safe_open(str(ck / shard), framework="pt", device="cpu") as f:
            for n in names:
                state[n] = f.get_tensor(n).float()
    vae.load_state_dict(state, strict=False, assign=True)
    del state
    vae.use_tiling = not a.no_tiling
    tiling = vae.use_tiling
    if a.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("cuda was requested but torch.cuda is unavailable")
        # Only the encoder side is materialized; the decoder stays on meta, so
        # move those two modules explicitly rather than calling vae.to().
        vae.encoder.to(a.device)
        vae.quant_conv.to(a.device)

    x = torch.from_numpy(pixels).float()[None].to(a.device)
    t0 = time.time()
    posterior = vae.encode(x, return_dict=False)[0]
    moments_dev = posterior.parameters.float()
    moments = moments_dev[0].cpu().numpy()
    # Posterior sampling is intentionally on CPU: the released conditioning
    # path uses torch.Generator().manual_seed(...), and the native encoder
    # reproduces that CPU MT19937 stream.  The neural encoder still ran on the
    # requested device.
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    posterior_cpu = DiagonalGaussianDistribution(moments_dev.cpu())
    if a.mode == "mean":
        raw = posterior_cpu.mode().float()
    else:
        raw = posterior_cpu.sample(generator=torch.Generator().manual_seed(a.seed))
    mean = torch.tensor(cfg["latents_mean"]).view(1, -1, 1, 1, 1)
    std = torch.tensor(cfg["latents_std"]).view(1, -1, 1, 1, 1)
    latent = ((raw.to(torch.float16).float() - mean) / std)[0].numpy()
    np.save(out / "moments.npy", moments)
    np.save(out / "latent.npy", latent)
    meta = {
        "pixels": a.pixels, "shape": list(pixels.shape), "mode": a.mode,
        "seed": a.seed, "tiling": tiling, "threads": a.threads, "device": a.device,
        "seconds": round(time.time() - t0, 2), "moments_shape": list(moments.shape),
        "latent_shape": list(latent.shape), "dtype": "float32",
        "recipe": "AutoencoderKLMiniMaxH3.encode + posterior sample(seed) + f16 + latent normalization",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
