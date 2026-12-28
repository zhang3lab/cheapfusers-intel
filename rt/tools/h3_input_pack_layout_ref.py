#!/usr/bin/env python3
"""Diffusers reference layout for an already-written H3 input pack.

  .venv-cuda/bin/python rt/tools/h3_input_pack_layout_ref.py \
      --pack /tmp/multi_ref/encoded --out /tmp/multi_ref/layout_ref.json

Reads the pack's actual text tags, keyframes and reference geometries, builds
dummy condition tensors of the right shapes and calls the diffusers fl2va /
ref2va layout builders (or the SGLang hybrid ref2va builder when a pack carries
both keyframes and references).  The resulting positions/tags/modality indices
are compared by build/h3_input_pack_test (--layout-ref).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3Ref2VAPrepareLayoutStep,
)

ROOT = Path(__file__).resolve().parents[2]


def _sglang_ref2va_builder():
    """Load the SGLang hybrid layout builder without importing the package root."""
    packages = [
        "sglang",
        "sglang.multimodal_gen",
        "sglang.multimodal_gen.configs",
        "sglang.multimodal_gen.configs.models",
        "sglang.multimodal_gen.configs.models.dits",
        "sglang.multimodal_gen.configs.models.dits.minimax_h3",
        "sglang.multimodal_gen.runtime",
        "sglang.multimodal_gen.runtime.pipelines_core",
        "sglang.multimodal_gen.runtime.pipelines_core.stages",
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages",
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3",
    ]
    for name in packages:
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules.setdefault(name, module)
    sys.modules["sglang.multimodal_gen.configs.models.dits.minimax_h3"].MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT = 64
    task_profiles = types.ModuleType(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.task_profiles"
    )
    task_profiles.MINIMAX_H3_FL2VA_KEYFRAME_SIGNATURES = ((0,), (-1,), (0, -1))
    sys.modules[task_profiles.__name__] = task_profiles
    path = (
        ROOT
        / "sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
        "model_specific_stages/minimax_h3/packed_sequence.py"
    )
    name = (
        "sglang.multimodal_gen.runtime.pipelines_core.stages."
        "model_specific_stages.minimax_h3.packed_sequence"
    )
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.minimax_h3_packed_sequence_ref2va_blocks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pack_dir = Path(args.pack)
    pack = json.loads((pack_dir / "pack.json").read_text(encoding="utf-8"))
    tags = np.load(pack_dir / pack["text"]["tags_file"]).astype(np.int64)

    references = []
    condition_latents = []
    audio_condition_latents = []
    for ref in pack["references"]:
        kind = ref["kind"]
        if kind == "image":
            references.append(types.SimpleNamespace(kind="image"))
            condition_latents.append(
                torch.zeros(
                    1, 24, ref["latent_t"], ref["latent_h"], ref["latent_w"],
                    dtype=torch.float32,
                )
            )
        elif kind == "video":
            has_audio = ref.get("audio_t", 0) > 0
            references.append(
                types.SimpleNamespace(kind="video", has_audio=has_audio)
            )
            condition_latents.append(
                torch.zeros(
                    1, 24, ref["latent_t"], ref["latent_h"], ref["latent_w"],
                    dtype=torch.float32,
                )
            )
            if has_audio:
                audio_condition_latents.append(
                    torch.zeros(2 * ref["audio_t"], 32, dtype=torch.float32)
                )
        elif kind == "audio":
            references.append(types.SimpleNamespace(kind="audio"))
            audio_condition_latents.append(
                torch.zeros(2 * ref["audio_t"], 32, dtype=torch.float32)
            )
        else:
            raise ValueError(kind)

    target = pack["target"]
    keyframes = pack.get("keyframes", [])
    if keyframes and references:
        ref_blocks = []
        for ref in pack["references"]:
            kind = ref["kind"]
            if kind == "image":
                ref_blocks.append(
                    {"kind": "image", "latent_h": ref["latent_h"], "latent_w": ref["latent_w"]}
                )
            elif kind == "video":
                ref_blocks.append(
                    {
                        "kind": "video",
                        "ref_audio_t": ref.get("audio_t", 0),
                        "latent_t": ref["latent_t"],
                        "latent_h": ref["latent_h"],
                        "latent_w": ref["latent_w"],
                    }
                )
            elif kind == "audio":
                ref_blocks.append({"kind": "audio", "ref_audio_t": ref["audio_t"]})
            else:
                raise ValueError(kind)
        built = _sglang_ref2va_builder()(
            text_len=len(tags),
            latent_t=target["latent_t"],
            latent_h=target["latent_h"],
            latent_w=target["latent_w"],
            audio_t=target["audio_latent_t"],
            ref_blocks=ref_blocks,
            keyframe_frame_indices=[kf["frame_index"] for kf in keyframes],
            frame_count=target["frames"],
        )
        used = int(built["cu_seqlens"][1])
        positions = built["img_position_ids"][:used]
        token_tags = built["token_tags"][:used].clone()
        token_tags[: len(tags)] = torch.from_numpy(tags)
        video_indices = built["img_pos"]
        audio_indices = built["audio_pos"]
        text_indices = built["text_pos"]
        n_cond_video = int((~built["update_mask"]).sum())
        n_cond_audio = int((~built["audio_update_mask"]).sum())
        source = "SGLang minimax_h3_packed_sequence_ref2va_blocks (hybrid ref2va)"
    elif keyframes:
        anchors = tuple(
            "first" if kf["frame_index"] == 0 else "last" for kf in keyframes
        )
        (
            positions,
            token_tags,
            video_indices,
            audio_indices,
            text_indices,
            n_cond_video,
            n_cond_audio,
        ) = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            text_token_tags=torch.from_numpy(tags),
            num_latent_frames=target["latent_t"],
            latent_height=target["latent_h"],
            latent_width=target["latent_w"],
            num_audio_latents=target["audio_latent_t"],
            patch_size=(1, 2, 2),
            audio_channels=2,
            audio_tag=2,
            video_tag=0,
            keyframe_anchors=anchors,
        )
        source = "diffusers MiniMaxH3PrepareLayoutStep.build_packed_sequence"
    else:
        (
            positions,
            token_tags,
            video_indices,
            audio_indices,
            text_indices,
            n_cond_video,
            n_cond_audio,
        ) = MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
            text_token_tags=torch.from_numpy(tags),
            references=references,
            condition_latents=condition_latents,
            audio_condition_latents=audio_condition_latents,
            num_latent_frames=target["latent_t"],
            latent_height=target["latent_h"],
            latent_width=target["latent_w"],
            num_audio_latents=target["audio_latent_t"],
            patch_size=(1, 2, 2),
            audio_channels=2,
            audio_tag=2,
            video_tag=0,
        )
        source = "diffusers MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence"
    out = {
        "source": source,
        "tags": token_tags.tolist(),
        "positions": positions.tolist(),
        "video_indices": video_indices.tolist(),
        "audio_indices": audio_indices.tolist(),
        "text_indices": text_indices.tolist(),
        "n_cond_video": n_cond_video,
        "n_cond_audio": n_cond_audio,
    }
    Path(args.out).write_text(json.dumps(out) + "\n", encoding="utf-8")
    print(
        f"wrote {args.out}: rows={positions.shape[0]} text={len(tags)} "
        f"video={len(video_indices)} audio={len(audio_indices)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
