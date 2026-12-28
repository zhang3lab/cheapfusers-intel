#!/usr/bin/env python3
"""Torch reference for the initial noise of an H3 input pack.

  .venv-cuda/bin/python rt/tools/h3_input_pack_noise_ref.py --pack /tmp/multi_ref/encoded

Reproduces the task noise policy: by default t2va/fl2va use SGLang's independent
condition/target-video/target-audio generators; ref2va keeps the diffusers
shared condition -> target video -> target audio order.  `--noise-policy
auto|diffusers|sglang` overrides it (same values as `rt --real`).  Prints
SHA-256 hashes of the packed video/audio modality rows.  Compare with
`build/h3_input_pack_test --hash-targets`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents


def sha_f32(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().astype("<f4").tobytes()).hexdigest()


def normalize_policy(value: str) -> str:
    value = value.lower()
    if value == "auto":
        return "auto"
    if value in ("diffusers", "diffusers-style", "diffusers_style"):
        return "diffusers"
    if value in ("sglang", "sglang-canonical", "sglang_canonical", "canonical"):
        return "sglang"
    raise SystemExit(f"unknown --noise-policy {value!r} (use auto|diffusers|sglang)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--noise-policy", default="auto")
    args = ap.parse_args()
    policy = normalize_policy(args.noise_policy)
    pack_dir = Path(args.pack)
    pack = json.loads((pack_dir / "pack.json").read_text(encoding="utf-8"))
    target = pack["target"]
    sampling = pack["sampling"]
    seed = int(sampling["seed"])
    aug = sampling["imgvid_cond_noise_aug_for_inference"]
    t = torch.tensor(aug)
    task = pack["task"]
    use_sglang = policy == "sglang" or (
        policy == "auto" and task in ("t2va", "fl2va", "i2va")
    )

    video_parts = []
    audio_parts = []
    if use_sglang:
        keyframes = pack.get("keyframes", [])
        references = pack["references"]
        conditions = []
        for keyframe in keyframes:
            conditions.append(
                torch.from_numpy(np.load(pack_dir / keyframe["latent_file"])).unsqueeze(0)
            )
        for ref in references:
            if ref["kind"] in ("image", "video"):
                conditions.append(
                    torch.from_numpy(np.load(pack_dir / ref["latent_file"])).unsqueeze(0)
                )
        full_t = target["latent_t"] + len(conditions)
        for clean in conditions:
            if float(aug) == 1.0:
                noised = clean
            else:
                gen = torch.Generator().manual_seed(seed)
                noise = torch.randn(
                    (1, 24, full_t, clean.shape[3], clean.shape[4]),
                    generator=gen,
                    dtype=torch.float32,
                )[:, :, : clean.shape[2]]
                noised = t * clean + (1.0 - t) * noise
            video_parts.append(patchify_video_latents(noised, (1, 2, 2)))
        for ref in references:
            if ref["kind"] == "audio" or (
                ref["kind"] == "video" and ref.get("audio_t", 0) > 0
            ):
                audio_parts.append(
                    torch.from_numpy(np.load(pack_dir / ref["audio_file"]))
                )
        gen_v = torch.Generator().manual_seed(seed)
        target_noise = torch.randn(
            (1, 24, target["latent_t"], target["latent_h"], target["latent_w"]),
            generator=gen_v,
            dtype=torch.float32,
        )
        video_parts.append(patchify_video_latents(target_noise, (1, 2, 2)))
        gen_a = torch.Generator().manual_seed(seed)
        audio_parts.append(
            torch.randn(
                (2 * target["audio_latent_t"], 32),
                generator=gen_a,
                dtype=torch.float32,
            )
        )
    else:
        gen = torch.Generator().manual_seed(seed)
        for keyframe in pack.get("keyframes", []):
            clean = torch.from_numpy(np.load(pack_dir / keyframe["latent_file"])).unsqueeze(0)
            noise = torch.randn(clean.shape, generator=gen, dtype=torch.float32)
            noised = t * clean + (1.0 - t) * noise
            video_parts.append(patchify_video_latents(noised, (1, 2, 2)))
        for ref in pack["references"]:
            if ref["kind"] in ("image", "video"):
                clean = torch.from_numpy(np.load(pack_dir / ref["latent_file"])).unsqueeze(0)
                noise = torch.randn(clean.shape, generator=gen, dtype=torch.float32)
                noised = t * clean + (1.0 - t) * noise
                video_parts.append(patchify_video_latents(noised, (1, 2, 2)))
            if ref["kind"] == "audio" or (
                ref["kind"] == "video" and ref.get("audio_t", 0) > 0
            ):
                audio_parts.append(
                    torch.from_numpy(np.load(pack_dir / ref["audio_file"]))
                )
        target_noise = torch.randn(
            (1, 24, target["latent_t"], target["latent_h"], target["latent_w"]),
            generator=gen,
            dtype=torch.float32,
        )
        video_parts.append(patchify_video_latents(target_noise, (1, 2, 2)))
        audio_parts.append(
            torch.randn(
                (2 * target["audio_latent_t"], 32), generator=gen, dtype=torch.float32
            )
        )
    video = torch.cat(video_parts, dim=0)
    audio = torch.cat(audio_parts, dim=0)
    n_cond_video = sum(
        kf["latent_t"] * (kf["latent_h"] // 2) * (kf["latent_w"] // 2)
        for kf in pack.get("keyframes", [])
    ) + sum(
        ref["latent_t"] * (ref["latent_h"] // 2) * (ref["latent_w"] // 2)
        for ref in pack["references"]
        if ref["kind"] in ("image", "video")
    )
    n_cond_audio = sum(
        2 * ref.get("audio_t", 0)
        for ref in pack["references"]
        if ref["kind"] == "audio"
        or (ref["kind"] == "video" and ref.get("audio_t", 0) > 0)
    )
    print("all_video_sha256:", sha_f32(video))
    print("all_audio_sha256:", sha_f32(audio))
    print("target_video_sha256:", sha_f32(video[n_cond_video:]))
    print("target_audio_sha256:", sha_f32(audio[n_cond_audio:]))
    print(
        f"rows video={video.shape[0]} audio={audio.shape[0]} "
        f"cond_video={n_cond_video} cond_audio={n_cond_audio}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
