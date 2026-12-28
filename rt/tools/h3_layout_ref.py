#!/usr/bin/env python3
"""References for the native H3 packed layout.

  .venv-cuda/bin/python rt/tools/h3_layout_ref.py

Writes rt/test/ref/h3_frontend/layout_cases.json with the fp64 positions,
token tags, modality indices and leading-condition counts from diffusers'
ref2va and fl2va layout builders, plus SGLang's hybrid ref2va builder for
keyframe + reference packs.
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3Ref2VAPrepareLayoutStep,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "rt" / "test" / "ref" / "h3_frontend"


def _sglang_ref2va_builder():
    """Load the SGLang hybrid layout builder without importing the package root."""
    import importlib.util
    import sys
    import types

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

HYBRID_CASES = [
    {
        "name": "ref2va_hybrid_image_first_last",
        "text_len": 5,
        "text_tags": [1, 1, 1, 1, 1],
        "target_latent_t": 57,
        "target_latent_h": 4,
        "target_latent_w": 6,
        "target_audio_t": 5,
        "keyframes": [{"frame_index": 0}, {"frame_index": -1}],
        "blocks": [{"kind": "image", "latent_t": 1, "latent_h": 4, "latent_w": 6, "audio_t": 0}],
    },
    {
        "name": "ref2va_hybrid_video_keyframe",
        "text_len": 5,
        "text_tags": [1, 1, 1, 1, 1],
        "target_latent_t": 2,
        "target_latent_h": 4,
        "target_latent_w": 6,
        "target_audio_t": 5,
        "keyframes": [{"frame_index": 0}],
        "blocks": [
            {"kind": "video", "latent_t": 2, "latent_h": 4, "latent_w": 6, "audio_t": 3},
            {"kind": "audio", "latent_t": 0, "latent_h": 0, "latent_w": 0, "audio_t": 4},
        ],
    },
]

FL2VA_CASES = [
    {
        "name": "fl2va_first",
        "text_len": 7,
        "text_tags": [1, 0, 1, 1, 0, 1, 1],
        "target_latent_t": 17,
        "target_latent_h": 4,
        "target_latent_w": 6,
        "target_audio_t": 5,
        "keyframes": [{"frame_index": 0}],
        "blocks": [],
    },
    {
        "name": "fl2va_first_last",
        "text_len": 7,
        "text_tags": [1, 0, 1, 1, 0, 1, 1],
        "target_latent_t": 57,
        "target_latent_h": 4,
        "target_latent_w": 6,
        "target_audio_t": 5,
        "keyframes": [{"frame_index": 0}, {"frame_index": -1}],
        "blocks": [],
    },
]

CASES = [
    {
        "name": "mixed_refs",
        "text_len": 7,
        "text_tags": [1, 0, 1, 1, 0, 1, 1],
        "target_latent_t": 3,
        "target_latent_h": 4,
        "target_latent_w": 6,
        "target_audio_t": 5,
        "blocks": [
            {"kind": "image", "latent_t": 1, "latent_h": 4, "latent_w": 6, "audio_t": 0},
            {"kind": "audio", "latent_t": 0, "latent_h": 0, "latent_w": 0, "audio_t": 4},
            {
                "kind": "video",
                "latent_t": 2,
                "latent_h": 4,
                "latent_w": 6,
                "audio_t": 3,
            },
            {"kind": "video", "latent_t": 1, "latent_h": 4, "latent_w": 6, "audio_t": 0},
        ],
    },
    {
        "name": "all_audio_between",
        "text_len": 3,
        "text_tags": [1, 1, 1],
        "target_latent_t": 2,
        "target_latent_h": 6,
        "target_latent_w": 4,
        "target_audio_t": 2,
        "blocks": [
            {"kind": "audio", "latent_t": 0, "latent_h": 0, "latent_w": 0, "audio_t": 2},
            {
                "kind": "video",
                "latent_t": 1,
                "latent_h": 6,
                "latent_w": 4,
                "audio_t": 2,
            },
            {"kind": "image", "latent_t": 1, "latent_h": 6, "latent_w": 4, "audio_t": 0},
        ],
    },
]


def build_case(case: dict) -> dict:
    references = []
    condition_latents = []
    audio_condition_latents = []
    for block in case["blocks"]:
        kind = block["kind"]
        if kind == "image":
            references.append(types.SimpleNamespace(kind="image"))
            condition_latents.append(
                torch.zeros(
                    1,
                    24,
                    block["latent_t"],
                    block["latent_h"],
                    block["latent_w"],
                    dtype=torch.float32,
                )
            )
        elif kind == "audio":
            references.append(types.SimpleNamespace(kind="audio"))
            audio_condition_latents.append(
                torch.zeros(block["audio_t"] * 2, 32, dtype=torch.float32)
            )
        elif kind == "video":
            has_audio = block["audio_t"] > 0
            references.append(
                types.SimpleNamespace(kind="video", has_audio=has_audio)
            )
            condition_latents.append(
                torch.zeros(
                    1,
                    24,
                    block["latent_t"],
                    block["latent_h"],
                    block["latent_w"],
                    dtype=torch.float32,
                )
            )
            if has_audio:
                audio_condition_latents.append(
                    torch.zeros(block["audio_t"] * 2, 32, dtype=torch.float32)
                )
        else:
            raise ValueError(kind)
    (
        positions,
        tags,
        video_indices,
        audio_indices,
        text_indices,
        n_cond_video,
        n_cond_audio,
    ) = MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
        text_token_tags=torch.tensor(case["text_tags"], dtype=torch.long),
        references=references,
        condition_latents=condition_latents,
        audio_condition_latents=audio_condition_latents,
        num_latent_frames=case["target_latent_t"],
        latent_height=case["target_latent_h"],
        latent_width=case["target_latent_w"],
        num_audio_latents=case["target_audio_t"],
        patch_size=(1, 2, 2),
        audio_channels=2,
        audio_tag=2,
        video_tag=0,
    )
    return {
        **case,
        "tags": tags.tolist(),
        "positions": positions.tolist(),
        "video_indices": video_indices.tolist(),
        "audio_indices": audio_indices.tolist(),
        "text_indices": text_indices.tolist(),
        "n_cond_video": n_cond_video,
        "n_cond_audio": n_cond_audio,
    }


def build_fl2va_case(case: dict) -> dict:
    keyframes = case.get("keyframes", [])
    anchors = tuple("first" if kf["frame_index"] == 0 else "last" for kf in keyframes)
    (
        positions,
        tags,
        video_indices,
        audio_indices,
        text_indices,
        n_cond_video,
        n_cond_audio,
    ) = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        text_token_tags=torch.tensor(case["text_tags"], dtype=torch.long),
        num_latent_frames=case["target_latent_t"],
        latent_height=case["target_latent_h"],
        latent_width=case["target_latent_w"],
        num_audio_latents=case["target_audio_t"],
        patch_size=(1, 2, 2),
        audio_channels=2,
        audio_tag=2,
        video_tag=0,
        keyframe_anchors=anchors,
    )
    keyframe_blocks = [
        {
            "kind": "keyframe",
            "latent_t": 1,
            "latent_h": case["target_latent_h"],
            "latent_w": case["target_latent_w"],
            "frame_index": kf["frame_index"],
        }
        for kf in keyframes
    ]
    return {
        **case,
        "keyframes": keyframe_blocks,
        "tags": tags.tolist(),
        "positions": positions.tolist(),
        "video_indices": video_indices.tolist(),
        "audio_indices": audio_indices.tolist(),
        "text_indices": text_indices.tolist(),
        "n_cond_video": n_cond_video,
        "n_cond_audio": n_cond_audio,
    }


def build_hybrid_case(case: dict) -> dict:
    builder = _sglang_ref2va_builder()
    keyframes = case.get("keyframes", [])
    ref_blocks = []
    for block in case["blocks"]:
        kind = block["kind"]
        if kind == "image":
            ref_blocks.append(
                {"kind": "image", "latent_h": block["latent_h"], "latent_w": block["latent_w"]}
            )
        elif kind == "video":
            ref_blocks.append(
                {
                    "kind": "video",
                    "ref_audio_t": block.get("audio_t", 0),
                    "latent_t": block["latent_t"],
                    "latent_h": block["latent_h"],
                    "latent_w": block["latent_w"],
                }
            )
        elif kind == "audio":
            ref_blocks.append({"kind": "audio", "ref_audio_t": block["audio_t"]})
        else:
            raise ValueError(kind)
    frame_count = ((case["target_latent_t"] - 2) // 5) * 17 + 5
    built = builder(
        text_len=case["text_len"],
        latent_t=case["target_latent_t"],
        latent_h=case["target_latent_h"],
        latent_w=case["target_latent_w"],
        audio_t=case["target_audio_t"],
        ref_blocks=ref_blocks,
        keyframe_frame_indices=[kf["frame_index"] for kf in keyframes],
        frame_count=frame_count,
    )
    used = int(built["cu_seqlens"][1])
    keyframe_blocks = [
        {
            "kind": "keyframe",
            "latent_t": 1,
            "latent_h": case["target_latent_h"],
            "latent_w": case["target_latent_w"],
            "frame_index": kf["frame_index"],
        }
        for kf in keyframes
    ]
    return {
        **case,
        "keyframes": keyframe_blocks,
        "tags": built["token_tags"][:used].tolist(),
        "positions": built["img_position_ids"][:used].tolist(),
        "video_indices": built["img_pos"].tolist(),
        "audio_indices": built["audio_pos"].tolist(),
        "n_cond_video": int((~built["update_mask"]).sum()),
        "n_cond_audio": int((~built["audio_update_mask"]).sum()),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    out = {
        "source": (
            "diffusers MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence "
            "and MiniMaxH3PrepareLayoutStep.build_packed_sequence (fl2va), and "
            "SGLang minimax_h3_packed_sequence_ref2va_blocks (hybrid ref2va)"
        ),
        "cases": [build_case(c) for c in CASES]
        + [build_fl2va_case(c) for c in FL2VA_CASES]
        + [build_hybrid_case(c) for c in HYBRID_CASES],
    }
    (OUT / "layout_cases.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(out['cases'])} layout cases to {OUT / 'layout_cases.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
