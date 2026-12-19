#!/usr/bin/env python3
"""Measure what dtype the MiniMax-H3 video VAE decoder actually needs.

Decodes ONE real spatial tile (16x16 latents = 256 px) and ONE temporal clip
(7 latents, the reference's own geometry: 5 + 2 overlap) in

  * fp32 on CPU  (the checkpoint dtype = the truth we compare against)
  * fp16 / bf16 with the norms and residual scales kept fp32 (the diffusers
    `_keep_in_fp32_modules` recipe used when a pipeline is loaded bf16)
  * fp16 / bf16 with *everything* cast (to see how much the norms matter)

and reports raw-tensor error, pixel PSNR / 8-bit LSB agreement, and the
activation range (fp16 overflows at 65504, subnormals below 6.1e-5).

Usage:
  .venv-xpu/bin/python rt/tools/vae_probe_video.py --variant fp16-mixed
  .venv-xpu/bin/python rt/tools/vae_probe_video.py --all --out /tmp/vae_probe
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

VAE_DIR = Path("/mnt/dache/models/MiniMax-H3/vae")
LATENTS = Path("fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder/x_out_48.npy")
N_COND_ROWS = 1008          # 1 conditioning latent frame, copied into x_out by rt
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)

# diffusers keeps these fp32 when the rest of the model is cast (`_keep_in_fp32_modules`).
KEEP_FP32 = ("norm1", "norm2", "norm_out", "scale1", "scale2")


def load_vae(dtype=torch.float32):
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3

    cfg = json.loads((VAE_DIR / "config.json").read_text())
    cfg.pop("_class_name", None)
    cfg.pop("_diffusers_version", None)
    model = AutoencoderKLMiniMaxH3(**cfg)
    index = json.loads((VAE_DIR / "diffusion_pytorch_model.safetensors.index.json").read_text())
    state = {}
    for shard in sorted(set(index["weight_map"].values())):
        state.update(load_file(str(VAE_DIR / shard)))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"state dict mismatch: missing={missing[:4]} unexpected={unexpected[:4]}")
    del state
    model.eval()
    return model


def un_patchify(rows: np.ndarray) -> torch.Tensor:
    """(57456+1008, 96) packed rows -> (1, 24, 57, 84, 48) latents, conditioning rows dropped."""
    rows = rows[N_COND_ROWS:]
    n = rows.shape[0] // 1008
    r = rows.reshape(1, n, 24, 42, 24, 1, 2, 2)
    r = r.transpose(0, 4, 1, 5, 2, 6, 3, 7)
    return torch.from_numpy(np.ascontiguousarray(r.reshape(1, 24, n, 48, 84)))


def denorm(z: torch.Tensor) -> torch.Tensor:
    cfg = json.loads((VAE_DIR / "config.json").read_text())
    mean = torch.tensor(cfg["latents_mean"], dtype=torch.float32).view(1, -1, 1, 1, 1)
    std = torch.tensor(cfg["latents_std"], dtype=torch.float32).view(1, -1, 1, 1, 1)
    return z * std + mean


def cast_model(model, dtype, keep_fp32: bool):
    """Cast non-kept params to `dtype`, keeping the fp32 values of the kept ones."""
    held = {}
    if keep_fp32:
        held = {n: p.detach().clone() for n, p in model.named_parameters()
                if any(k in n for k in KEEP_FP32)}
    model.to(dtype)
    for n, p in model.named_parameters():
        if n in held:
            p.data = held[n]  # replace the tensor, do not round-trip through `dtype`


def decode_clip(model, z_tile, device, dtype):
    """One tile clip through post_quant_conv + ViT decoder, as the reference does it."""
    maxabs = {}

    def hook(name):
        def fn(_m, _inp, out):
            o = out[0] if isinstance(out, (tuple, list)) else out
            if torch.is_tensor(o):
                maxabs[name] = float(o.abs().max())
        return fn

    handles = [model.decoder.proj_out.register_forward_hook(hook("proj_out"))]
    for i in (0, 17, 35):
        handles.append(model.decoder.transformer_blocks[i].register_forward_hook(hook(f"block{i}")))

    z = z_tile.to(device=device, dtype=dtype if dtype is not None else torch.float32)
    with torch.no_grad():
        y = model.decoder(model.post_quant_conv(z))
    for h in handles:
        h.remove()
    return y.float().cpu(), maxabs


def metrics(name, y, ref):
    """y, ref: (1,3,28,256,256) raw decoder outputs (ImageNet-normalized space)."""
    d = (y - ref)
    rel = float(d.norm() / ref.norm())
    pm, ps = torch.tensor(PIXEL_MEAN).view(1, -1, 1, 1, 1), torch.tensor(PIXEL_STD).view(1, -1, 1, 1, 1)
    py = (y * ps + pm).clamp(0, 1)
    pr = (ref * ps + pm).clamp(0, 1)
    mse = float(((py - pr) ** 2).mean())
    psnr = float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)
    qy = (py * 255).round().to(torch.int16)
    qr = (pr * 255).round().to(torch.int16)
    lsb = (qy - qr).abs()
    return {
        "variant": name,
        "relL2": rel,
        "maxabs": float(d.abs().max()),
        "psnr_db": psnr,
        "lsb_mean": float(lsb.float().mean()),
        "lsb_frac0": float((lsb == 0).float().mean()),
        "lsb_frac_le1": float((lsb <= 1).float().mean()),
        "lsb_max": int(lsb.max()),
        "ref_absmax": float(ref.abs().max()),
        "clip_frac": float(((py <= 0) | (py >= 1)).float().mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="fp16-mixed",
                    choices=["fp16-mixed", "bf16-mixed", "fp16-all", "bf16-all"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tile-h", type=int, default=0, help="latent row origin of the tile")
    ap.add_argument("--tile-w", type=int, default=0, help="latent col origin of the tile")
    ap.add_argument("--clip", type=int, default=0, help="temporal clip index (7 latents each)")
    ap.add_argument("--attn", default="same", choices=["same", "bf16"],
                    help="'bf16' runs the attention core in bf16 while the GEMMs stay in the variant dtype")
    args = ap.parse_args()

    if args.all:
        variants = ["fp16-mixed", "bf16-mixed", "fp16-all", "bf16-all"]
    else:
        variants = [args.variant]

    if args.attn == "bf16":
        import diffusers.models.autoencoders.autoencoder_kl_minimax_h3 as h3mod
        _orig_dispatch = h3mod.dispatch_attention_fn

        def _dispatch(q, k, v, **kw):
            if q.dtype == torch.float16:
                return _orig_dispatch(q.bfloat16(), k.bfloat16(), v.bfloat16(), **kw).to(q.dtype)
            return _orig_dispatch(q, k, v, **kw)

        h3mod.dispatch_attention_fn = _dispatch
        print("attention core forced to bf16", flush=True)

    torch.set_num_threads(32)
    print("loading fp32 VAE ...", flush=True)
    t0 = time.time()
    model = load_vae()
    print(f"  loaded in {time.time() - t0:.1f}s, "
          f"{sum(p.numel() for p in model.decoder.parameters()) / 1e9:.3f}G decoder params", flush=True)

    z = un_patchify(np.load(LATENTS))
    z = denorm(z)
    h0, w0 = args.tile_h, args.tile_w
    start = args.clip * 5
    z_tile = z[:, :, start:start + 7, h0:h0 + 16, w0:w0 + 16].contiguous()
    print(f"latents {tuple(z.shape)} -> tile clip {tuple(z_tile.shape)}", flush=True)

    print("fp32 CPU decode ...", flush=True)
    t0 = time.time()
    ref, ref_max = decode_clip(model, z_tile, "cpu", torch.float32)
    print(f"  {time.time() - t0:.1f}s  max|y|={float(ref.abs().max()):.3f}  hooks={ref_max}", flush=True)

    rows = []
    for v in variants:
        dtype = torch.float16 if v.startswith("fp16") else torch.bfloat16
        keep = v.endswith("mixed")
        print(f"{v}: casting + xpu decode ...", flush=True)
        m = copy.deepcopy(model)
        cast_model(m, dtype, keep)
        m = m.to("xpu")
        torch.xpu.empty_cache()
        t0 = time.time()
        with torch.no_grad():
            y, mx = decode_clip(m, z_tile, "xpu", dtype)
        torch.xpu.synchronize()
        dt = time.time() - t0
        bad = {k: val for k, val in mx.items() if not np.isfinite(val)}
        r = metrics(v, y, ref)
        r["seconds"] = dt
        r["activation_maxabs"] = mx
        r["nonfinite_activations"] = list(bad)
        rows.append(r)
        print("  " + json.dumps({k: (round(x, 6) if isinstance(x, float) else x)
                                 for k, x in r.items()}), flush=True)
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            np.save(Path(args.out) / f"{v}.npy", y.numpy())
        del m, y
        torch.xpu.empty_cache()

    if args.out:
        np.save(Path(args.out) / "fp32.npy", ref.numpy())
    print("\n=== summary ===")
    print(f"{'variant':12s} {'relL2':>10s} {'PSNR dB':>8s} {'lsb mean':>9s} {'lsb=0':>7s} {'lsb<=1':>7s} {'max lsb':>7s} {'s':>6s}")
    for r in rows:
        print(f"{r['variant']:12s} {r['relL2']:10.3e} {r['psnr_db']:8.2f} {r['lsb_mean']:9.3f} "
              f"{r['lsb_frac0']:7.3f} {r['lsb_frac_le1']:7.3f} {r['lsb_max']:7d} {r['seconds']:6.2f}")


if __name__ == "__main__":
    main()
