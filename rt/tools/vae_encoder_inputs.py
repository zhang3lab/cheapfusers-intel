#!/usr/bin/env python3
"""Regenerate the normalized inputs for rt/test/ref/vae_encoder.

The references (moments.npy / latent.npy) are produced separately by
`rt/tools/vae_encoder_ref.py`, so the two scripts together reproduce the whole
fixture set without touching fixtures/h3/case-*.

  .venv-cuda/bin/python rt/tools/vae_encoder_inputs.py \
      --out rt/test/ref/vae_encoder
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def normalize(u8_hwc: np.ndarray) -> np.ndarray:
    """uint8 [F,H,W,3] -> f32 [3,F,H,W] ImageNet-normalized for the video VAE."""
    t = torch.from_numpy(u8_hwc.copy()).permute(3, 0, 1, 2).float() / 255.0
    mean = torch.tensor(MEAN).view(3, 1, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1, 1)
    return ((t - mean) / std).numpy().astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="rt/test/ref/vae_encoder")
    ap.add_argument("--keyframe", default="fixtures/h3/case-I2VA/keyframe.png")
    ap.add_argument("--keyframe-size", nargs=2, type=int, default=(1344, 768),
                    metavar=("WIDTH", "HEIGHT"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    w, h = a.keyframe_size
    img = Image.open(a.keyframe).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    np.save(out / "keyframe_pixels_norm.npy", normalize(np.array(img)[None]))

    rng = np.random.default_rng(777)
    np.save(out / "video22_pixels_norm.npy",
            rng.standard_normal((3, 22, 128, 128)).astype(np.float32))
    rng = np.random.default_rng(909)
    np.save(out / "video90_pixels_norm.npy",
            rng.standard_normal((3, 90, 64, 64)).astype(np.float32))
    print(f"wrote normalized inputs to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
