#!/usr/bin/env python3
"""Measure what dtype the MiniMax-H3 audio VAE (DAC + BigVGAN) actually needs.

Decodes the real 8 s stereo latents (`a_x_out_48.npy`, 640x32 = 2 x 320 x 32) in

  * fp32 on CPU (the checkpoint dtype)
  * fp16 / bf16 with torch's `weight_norm` still parametrized (what a naive
    `model.to(dtype)` does -- the weight is recomputed in the low dtype on every
    forward, so the gain error compounds through ~40 convolutions)
  * fp16 / bf16 with the weight-norm folded in fp32 first and *then* cast
    (what an inference engine that materialises the conv weights would do)

and reports waveform SNR, per-channel gain, peak and non-finite counts.

Usage: .venv-xpu/bin/python rt/tools/vae_probe_audio.py --all --out /tmp/vae_probe
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

AUDIO_DIR = Path("/mnt/dache/models/MiniMax-H3/audio_vae")
LATENTS = Path("fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder/a_x_out_48.npy")


def load_audio_vae(fold_weight_norm: bool):
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import AutoencoderKLMiniMaxH3Audio

    cfg = json.loads((AUDIO_DIR / "config.json").read_text())
    cfg.pop("_class_name", None)
    cfg.pop("_diffusers_version", None)
    model = AutoencoderKLMiniMaxH3Audio(**cfg)
    state = load_file(str(AUDIO_DIR / "diffusion_pytorch_model.safetensors"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"state dict mismatch: missing={missing[:4]} unexpected={unexpected[:4]}")
    model.eval()
    if fold_weight_norm:
        folded = 0
        for mod in model.modules():
            if "weight_g" in mod._parameters and "weight_v" in mod._parameters:
                # legacy torch.nn.utils.weight_norm: fold g * v/||v|| once, in fp32
                torch.nn.utils.remove_weight_norm(mod)
                folded += 1
        print(f"  folded {folded} weight_norm convolutions", flush=True)
    return model


def cast_all(model, dtype):
    model.to(dtype)


def decode(model, latents, device, dtype):
    with torch.no_grad():
        y = model.decode(latents.to(device=device, dtype=dtype), return_dict=False)[0]
    return y.float().cpu()


def stats(name, y, ref):
    d = y - ref
    snr = 10 * np.log10(float((ref ** 2).sum()) / max(float((d ** 2).sum()), 1e-30))
    rms_ref = float(ref.pow(2).mean().sqrt())
    rms_y = float(y.pow(2).mean().sqrt())
    per_ch = [10 * np.log10(float(y[c].pow(2).mean()) / max(float(ref[c].pow(2).mean()), 1e-30))
              for c in range(y.shape[0])]
    return {
        "variant": name,
        "snr_db": snr,
        "gain_db": 20 * np.log10(max(rms_y, 1e-30) / max(rms_ref, 1e-30)),
        "channel_gain_db": [round(g, 2) for g in per_ch],
        "peak": float(y.abs().max()),
        "nonfinite": int((~torch.isfinite(y)).sum()),
        "clipped_frac": float((y.abs() >= 0.999).float().mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(32)
    print("loading audio VAE (fp32, weight-norm folded) ...", flush=True)
    model = load_audio_vae(fold_weight_norm=True)
    print(f"  {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M params", flush=True)

    cfg = json.loads((AUDIO_DIR / "config.json").read_text())
    mean = torch.tensor(cfg["latents_mean"]).view(1, -1, 1)
    std = torch.tensor(cfg["latents_std"]).view(1, -1, 1)
    rows = np.load(LATENTS)                       # (640, 32) channel-major
    lat = torch.from_numpy(rows).reshape(2, 320, 32).permute(0, 2, 1).contiguous()  # (2, 32, 320)
    lat = lat * std + mean
    print(f"latents {tuple(lat.shape)}", flush=True)

    ref = decode(model, lat, "cpu", torch.float32)
    print(f"fp32: out {tuple(ref.shape)} = {ref.shape[-1] / 32000:.2f}s  rms={float(ref.pow(2).mean().sqrt()):.4f} "
          f"peak={float(ref.abs().max()):.3f}", flush=True)

    variants = [("fp16-folded", torch.float16), ("bf16-folded", torch.bfloat16)]
    raw = None
    if args.all:
        variants += [("fp16-parametrized", torch.float16), ("bf16-parametrized", torch.bfloat16)]

    rows_out = []
    for name, dtype in variants:
        if "parametrized" in name:
            m = load_audio_vae(fold_weight_norm=False)
        else:
            m = copy.deepcopy(model)
        cast_all(m, dtype)
        m = m.to("xpu")
        torch.xpu.empty_cache()
        y = decode(m, lat, "xpu", dtype)
        r = stats(name, y, ref)
        rows_out.append(r)
        print("  " + json.dumps(r), flush=True)
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            np.save(Path(args.out) / f"audio_{name}.npy", y.numpy())
        del m, y
        torch.xpu.empty_cache()

    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        np.save(Path(args.out) / "audio_fp32.npy", ref.numpy())
    print("\n=== summary ===")
    print(f"{'variant':18s} {'SNR dB':>8s} {'gain dB':>8s} {'peak':>6s} {'nonfinite':>9s}")
    for r in rows_out:
        print(f"{r['variant']:18s} {r['snr_db']:8.2f} {r['gain_db']:8.2f} {r['peak']:6.3f} {r['nonfinite']:9d}")


if __name__ == "__main__":
    main()
