#!/usr/bin/env python3
"""Reference MiniMax-H3 audio VAE encoder (diffusers, released FP32 recipe).

  .venv-cuda/bin/python rt/tools/audio_encoder_ref.py \
      --audio audio.npy --out ref/ [--device cuda]

`audio.npy` is f32 `[B, samples]`, stereo passed as B=2, at 32 kHz.  The
reference right-pads to a multiple of hop_length (800), runs `encoder` +
`pre_block` + `mean_proj`, and reports the posterior *mean* (the reference
pipeline never samples audio).  Outputs:
  mean.npy  [B, 32, T]     model-space posterior mean
  rows.npy  [B*T, 32]      channel-major rows normalized by latents_mean/std
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

VAE = Path("/mnt/dache/models/MiniMax-H3/audio_vae")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--audio-vae", default=str(VAE))
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    from diffusers import AutoencoderKLMiniMaxH3Audio

    wav = np.load(a.audio)
    if wav.ndim != 2:
        raise SystemExit(f"expected [B,samples] waveform, got {wav.shape}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)

    t0 = time.time()
    model = AutoencoderKLMiniMaxH3Audio.from_pretrained(
        a.audio_vae, torch_dtype=torch.float32, low_cpu_mem_usage=True
    ).eval()
    model.to(a.device)
    load_s = time.time() - t0

    # The model's public API is [batch, 1, samples]; the stereo pair is batch 2.
    x = torch.from_numpy(wav).float().to(a.device)[:, None, :]
    t0 = time.time()
    posterior = model.encode(x, return_dict=False)[0]
    mean = posterior.mode().float().cpu()
    mean_np = mean.numpy()
    cfg = model.config
    cm = torch.tensor(cfg.latents_mean).view(1, 1, -1)
    cs = torch.tensor(cfg.latents_std).view(1, 1, -1)
    rows = ((mean.transpose(1, 2) - cm) / cs).reshape(-1, 32).numpy()
    np.save(out / "mean.npy", mean_np)
    np.save(out / "rows.npy", rows.astype(np.float32))
    meta = {
        "audio": a.audio, "shape": list(wav.shape), "device": a.device,
        "threads": a.threads, "mean_shape": list(mean_np.shape),
        "rows_shape": list(rows.shape), "hop_length": int(model.hop_length),
        "load_seconds": round(load_s, 2), "encode_seconds": round(time.time() - t0, 2),
        "dtype": "float32",
        "recipe": "AutoencoderKLMiniMaxH3Audio.encode -> posterior.mode() -> latent normalization",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
