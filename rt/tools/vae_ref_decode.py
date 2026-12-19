#!/usr/bin/env python3
"""M0: decode the real `x_out_48` latents with the *released* diffusers VAE.

This is the reference the rt implementation has to match. It runs the released
`AutoencoderKLMiniMaxH3` code path unchanged (`decode()` -> spatial tiling 256 px /
64 px overlap -> 5+2 latent temporal chunks -> linear blends), in fp32 by default.

Outputs `<out>/pixels_<dtype>.npy` (uint8, [192,1344,768,3]) and
`<out>/pixels_<dtype>_fp32.npy` (4 sampled frames, raw [0,1] float) plus
`<out>/meta.json` with the shapes/dtypes/geometry.

  .venv-xpu/bin/python rt/tools/vae_ref_decode.py --dtype fp32 --device cpu --out /tmp/vae_ref
  .venv-xpu/bin/python rt/tools/vae_ref_decode.py --dtype fp16 --device xpu --out /tmp/vae_ref
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

VAE_DIR = Path("/mnt/dache/models/MiniMax-H3/vae")
LATENTS = Path("fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder/x_out_48.npy")
N_COND_ROWS = 1008
PIXEL_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1, 1)
PIXEL_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1, 1)
KEEP_FP32 = ("norm1", "norm2", "norm_out", "scale1", "scale2")


def load_vae(dtype):
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3

    cfg = json.loads((VAE_DIR / "config.json").read_text())
    cfg.pop("_class_name", None)
    cfg.pop("_diffusers_version", None)
    model = AutoencoderKLMiniMaxH3(**cfg)
    index = json.loads((VAE_DIR / "diffusion_pytorch_model.safetensors.index.json").read_text())
    state = {}
    for shard in sorted(set(index["weight_map"].values())):
        state.update(load_file(str(VAE_DIR / shard)))
    model.load_state_dict(state, strict=True)
    del state
    model.eval()

    if dtype != torch.float32:
        held = {n: p.detach().clone() for n, p in model.named_parameters()
                if any(k in n for k in KEEP_FP32)}
        model.to(dtype)
        for n, p in model.named_parameters():
            if n in held:
                p.data = held[n]
    return model


def decode_lowmem(vae, z):
    """`AutoencoderKLMiniMaxH3._decode` with a preallocated output buffer.

    Same ops, same order, same blends as the reference; only the accumulation
    container changes, so an 8 GiB card can hold 192x1344x768 fp16 without the
    list-of-chunks + cat peak (which needs ~3.6 GB on top of the weights).
    Returns a list with the decoded video, like `decode()`.
    """
    n_tok = z.shape[2]
    frames_per_latent = vae.temporal_compression_ratio
    chunk_frames = vae.tokens_chunk_size * frames_per_latent
    token_drop = vae.config.token_drop
    num_tokens = n_tok + token_drop
    pad_tokens = (-num_tokens) % vae.tokens_chunk_size
    num_chunks = (num_tokens + pad_tokens) // vae.tokens_chunk_size - int(token_drop > 0)
    if pad_tokens > 0:
        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

    # frame plan: 17 + (num_chunks-1)*17 + frame_overlap, with the pad tail cut
    total = num_chunks * (chunk_frames - vae.frame_pre_padding) + vae.frame_overlap
    if pad_tokens > 0:
        intra_tail = vae.config.clip_length % frames_per_latent
        before = z.shape[2] - pad_tokens
        total -= sum(intra_tail if intra_tail and (before + k) % vae.tokens_chunk_size == 0
                     else frames_per_latent for k in range(pad_tokens))

    ratio = vae.spatial_compression_ratio
    out = torch.empty(1, 3, total, z.shape[-2] * ratio, z.shape[-1] * ratio,
                      dtype=vae.decoder.proj_out.weight.dtype, device=z.device)
    pos = 0
    overlap = None
    for i in range(num_chunks):
        start = i * vae.tokens_chunk_size
        clip = vae._decode_clip(z[:, :, start:start + vae.tokens_chunk_size + vae.token_overlap])
        for j in range(int(token_drop > 0) + 1):
            fs = j * chunk_frames
            chunk = clip[:, :, fs:fs + chunk_frames]
            chunk = chunk[:, :, vae.frame_pre_padding:]
            if j == 0:
                if overlap is not None:
                    chunk = vae._blend(overlap, chunk, vae.frame_overlap, dim=-3)
                out[:, :, pos:pos + chunk.shape[2]] = chunk
                pos += chunk.shape[2]
            else:
                overlap = chunk
        del clip
    if overlap is not None:
        out[:, :, pos:pos + overlap.shape[2]] = overlap
        pos += overlap.shape[2]
    assert pos == total, (pos, total)
    return (out,)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "xpu"])
    ap.add_argument("--out", default="/tmp/vae_ref")
    ap.add_argument("--latents", default=str(LATENTS))
    ap.add_argument("--lowmem", action="store_true", help="preallocated output buffer (8 GiB cards)")
    args = ap.parse_args()

    torch.set_num_threads(32)
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = load_vae(dtype)
    if args.device != "cpu":
        model = model.to(args.device)
    print(f"loaded {args.dtype} on {args.device} in {time.time() - t0:.1f}s", flush=True)

    cfg = json.loads((VAE_DIR / "config.json").read_text())
    mean = torch.tensor(cfg["latents_mean"]).view(1, -1, 1, 1, 1)
    std = torch.tensor(cfg["latents_std"]).view(1, -1, 1, 1, 1)

    rows = np.load(args.latents)
    rows = rows[N_COND_ROWS:]
    n = rows.shape[0] // 1008
    r = rows.reshape(1, n, 24, 42, 24, 1, 2, 2).transpose(0, 4, 1, 5, 2, 6, 3, 7)
    z = torch.from_numpy(np.ascontiguousarray(r.reshape(1, 24, n, 48, 84))) * std + mean
    print(f"latents {tuple(z.shape)} (dropped {N_COND_ROWS} conditioning rows)", flush=True)

    t0 = time.time()
    with torch.no_grad():
        if args.lowmem:
            video = decode_lowmem(model, z.to(device=args.device, dtype=dtype))[0]
        else:
            video = model.decode(z.to(device=args.device, dtype=dtype), return_dict=False)[0]
    if args.device != "cpu":
        torch.xpu.synchronize()
    print(f"decode: {tuple(video.shape)} in {time.time() - t0:.1f}s", flush=True)

    video = video.float().cpu()
    pixels = (video * PIXEL_STD + PIXEL_MEAN).clamp(0, 1)
    u8 = (pixels * 255).round().to(torch.uint8).permute(0, 2, 3, 4, 1).contiguous()  # [B,T,H,W,C]
    np.save(out / f"pixels_{args.dtype}.npy", u8[0].numpy())   # drop the batch dim
    frames = [0, u8.shape[1] // 3, 2 * u8.shape[1] // 3, u8.shape[1] - 1]
    np.save(out / f"pixels_{args.dtype}_fp32.npy", pixels[0, :, frames].permute(1, 2, 3, 0).contiguous().numpy())
    meta = {
        "source_latents": str(args.latents),
        "dtype": args.dtype,
        "device": args.device,
        "latent_shape": list(z.shape),
        "pixel_shape_T_H_W_C": list(u8.shape[1:]),
        "fps": 24,
        "seconds": u8.shape[1] / 24,
        "tile_sample_min": [model.tile_sample_min_height, model.tile_sample_min_width],
        "tile_overlap_min": [model.tile_sample_min_overlap_height, model.tile_sample_min_overlap_width],
        "tokens_chunk_size": model.tokens_chunk_size,
        "token_overlap": model.token_overlap,
        "frame_pre_padding": model.frame_pre_padding,
        "frame_overlap": model.frame_overlap,
        "sample_frames": frames,
    }
    (out / f"meta_{args.dtype}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)
    print(f"wrote {out}/pixels_{args.dtype}.npy", flush=True)


if __name__ == "__main__":
    main()
