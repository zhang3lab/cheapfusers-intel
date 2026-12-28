#!/usr/bin/env python3
"""HF reference cases for the native H3 tokenizer/presentation front-end.

The native implementation lives in rt/src/h3_tokenizer.cpp and
rt/src/h3_presentation.cpp.  This script freezes:

  tokenizer_cases.json   -- Qwen2TokenizerFast(add_special_tokens=False) ids for
                            labels, timestamps, unicode/NFC and whitespace cases
  presentation_cases.json -- H3 presentation ids/tags, Qwen mm_token_type_ids
                            and Qwen3-VL get_rope_index positions for synthetic
                            image/video/audio requests

Run with the CUDA transformers environment:
    .venv-cuda/bin/python rt/tools/h3_frontend_ref.py
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Qwen2TokenizerFast, Qwen3VLProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

ROOT = Path(__file__).resolve().parents[2]
MODEL = Path("/mnt/dache/models/MiniMax-H3")
OUT = ROOT / "rt" / "test" / "ref" / "h3_frontend"

TOKENIZER_CASES = [
    "<Picture 1>: ",
    "<Video 1>: ",
    "<Audio 1>: ",
    "<0.2 seconds>",
    "<0.25 seconds>",
    "<1.25 seconds>",
    "At night, while their owner sleeps in a bedroom, three cats march in loudly.",
    "hello, world! 123",
    "I'm sure they're here; we've don't I'll",
    "  leading spaces",
    "trailing spaces  ",
    "a  b",
    "a\n\nb",
    "tab\tspace and\r\nnewlines",
    "café",
    "cafe\u0301",
    "naïve façade",
    "日本語のテキスト、句読点。",
    "Привет, мир!",
    "한국어 텍스트",
    "😀 emoji 🚀 and café",
    "<|vision_start|>",
    "x<|vision_start|>y",
    "<|video_pad|> and <|image_pad|>",
    "<|endoftext|>",
    "line1\nline2\n",
    "\u3000 fullwidth space",
    "e\u0301\u0327 combining",
    "Quote \" and backslash \\\\",
    "0123456789 １２３",
]

PRESENTATION_CASES = [
    {
        "name": "image",
        "prompt": "A cat.",
        "conditions": [
            {"type": "image", "ordinal": 1, "grid": [1, 4, 4]},
        ],
    },
    {
        "name": "video_timestamps",
        "prompt": "Timestamps.",
        "conditions": [
            {
                "type": "video",
                "ordinal": 1,
                "grid": [5, 4, 4],
                "timestamps": [0.05, 0.15, 0.25, 0.35, 0.45],
            },
        ],
    },
    {
        "name": "multi_modality",
        "prompt": "Ordered refs.",
        "conditions": [
            {"type": "audio", "ordinal": 1},
            {
                "type": "video",
                "ordinal": 1,
                "grid": [2, 4, 4],
                "timestamps": [0.25, 1.25],
            },
            {"type": "audio", "ordinal": 2},
            {
                "type": "video",
                "ordinal": 2,
                "grid": [1, 4, 6],
                "timestamps": [2.25],
            },
            {"type": "image", "ordinal": 1, "grid": [1, 6, 4]},
        ],
    },
]


def text_ids(tokenizer, value: str) -> list[int]:
    return list(tokenizer(value, add_special_tokens=False)["input_ids"])


def vision_ids(tokenizer, pad: str, count: int) -> list[int]:
    return (
        [tokenizer.convert_tokens_to_ids("<|vision_start|>")]
        + [tokenizer.convert_tokens_to_ids(pad)] * int(count)
        + [tokenizer.convert_tokens_to_ids("<|vision_end|>")]
    )


def build_presentation(tokenizer, prompt: str, conditions: list[dict]):
    ids: list[int] = []
    tags: list[int] = []

    def emit(text: str) -> None:
        t = text_ids(tokenizer, text)
        ids.extend(t)
        tags.extend([1] * len(t))

    def emit_vision(pad: str, count: int) -> None:
        v = vision_ids(tokenizer, pad, count)
        ids.extend(v)
        tags.extend([0] * len(v))

    image_grids, video_grids = [], []
    for cond in conditions:
        kind = cond["type"]
        if kind == "image":
            grid = cond["grid"]
            emit(f"<Picture {cond['ordinal']}>: ")
            emit_vision("<|image_pad|>", grid[0] * grid[1] * grid[2] // 4)
            image_grids.append(grid)
        elif kind == "video":
            grid = cond["grid"]
            timestamps = cond["timestamps"]
            if len(timestamps) != grid[0]:
                raise ValueError("timestamp count must equal grid t")
            emit(f"<Video {cond['ordinal']}>: ")
            for ts in timestamps:
                emit(f"<{ts:.1f} seconds>")
                emit_vision("<|video_pad|>", grid[1] * grid[2] // 4)
            video_grids.append(grid)
        elif kind == "audio":
            emit(f"<Audio {cond['ordinal']}>: ")
        else:
            raise ValueError(kind)
    emit(prompt)
    return ids, tags, image_grids, video_grids


def rope_positions(ids: list[int], mm: list[int], image_grids, video_grids):
    # get_rope_index only needs the vision spatial merge size and the unbound
    # get_vision_position_ids helper; no weights are instantiated.
    dummy = types.SimpleNamespace(
        config=types.SimpleNamespace(
            vision_config=types.SimpleNamespace(spatial_merge_size=2)
        )
    )
    dummy.get_vision_position_ids = types.MethodType(
        Qwen3VLModel.get_vision_position_ids, dummy
    )
    image_t = torch.tensor(image_grids, dtype=torch.long) if image_grids else None
    video_t = torch.tensor(video_grids, dtype=torch.long) if video_grids else None
    pos, _ = Qwen3VLModel.get_rope_index(
        dummy,
        torch.tensor(ids, dtype=torch.long)[None],
        torch.tensor(mm, dtype=torch.long)[None],
        image_grid_thw=image_t,
        video_grid_thw=video_t,
    )
    if pos.ndim == 3:
        pos = pos[:, 0, :]
    return pos.cpu().numpy().astype(np.int64)



def bf16_bits(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(torch.bfloat16).cpu().view(torch.uint16).numpy()


def processor_references(processor) -> None:
    # Small RGB inputs whose dimensions are already the processor's final
    # (smart_resize-stable) resolution, so the native patchify/normalize path can
    # be compared without a resize step.
    ih, iw = 256, 384
    yy, xx = np.meshgrid(np.arange(ih), np.arange(iw), indexing="ij")
    image = np.stack(
        [
            (xx * 3 + yy * 5) % 256,
            (yy * 7 + xx * 11) % 256,
            (xx * yy) % 256,
        ],
        axis=-1,
    ).astype(np.uint8)
    (OUT / "processor_image_rgb.u8").write_bytes(image.tobytes())
    image_out = processor.image_processor(
        images=[Image.fromarray(image)], return_tensors="pt"
    )
    np.save(
        OUT / "processor_image_pixels.npy",
        bf16_bits(image_out["pixel_values"]),
    )
    np.save(
        OUT / "processor_image_grid.npy",
        image_out["image_grid_thw"].to(torch.int64).cpu().numpy(),
    )

    vh, vw, nframes = 64, 96, 25
    yy, xx = np.meshgrid(np.arange(vh), np.arange(vw), indexing="ij")
    channels = []
    for f in range(nframes):
        channels.append(
            np.stack(
                [
                    (f * 17 + yy * 3 + xx * 5) % 256,
                    (f * 7 + xx * 13 + yy) % 256,
                    (f * 29 + xx * yy) % 256,
                ],
                axis=-1,
            ).astype(np.uint8)
        )
    video = np.stack(channels, axis=0)  # [frames, H, W, 3]
    (OUT / "processor_video_rgb.u8").write_bytes(video.tobytes())
    stride = 24.0 / 2.0
    indices, cursor = [], 0.0
    while round(cursor) < nframes:
        if not indices or round(cursor) > indices[-1]:
            indices.append(round(cursor))
        cursor += stride
    sampled = video[indices]
    video_out = processor.video_processor(
        videos=[np.stack(sampled)], do_sample_frames=False, return_tensors="pt"
    )
    np.save(
        OUT / "processor_video_pixels.npy",
        bf16_bits(video_out["pixel_values_videos"]),
    )
    np.save(
        OUT / "processor_video_grid.npy",
        video_out["video_grid_thw"].to(torch.int64).cpu().numpy(),
    )
    (OUT / "processor_meta.json").write_text(
        json.dumps(
            {
                "image": {"height": ih, "width": iw},
                "video": {
                    "num_frames": nframes,
                    "height": vh,
                    "width": vw,
                    "fps": 24.0,
                    "sample_fps": 2.0,
                    "sampled_indices": indices,
                },
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer = Qwen2TokenizerFast.from_pretrained(str(MODEL / "tokenizer"))
    processor = Qwen3VLProcessor.from_pretrained(str(MODEL / "processor"))

    tok_cases = []
    for value in TOKENIZER_CASES:
        tok_cases.append({"text": value, "ids": text_ids(tokenizer, value)})
    (OUT / "tokenizer_cases.json").write_text(
        json.dumps(
            {
                "source": "Qwen2TokenizerFast add_special_tokens=False",
                "tokenizer": str(MODEL / "tokenizer"),
                "cases": tok_cases,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )

    pres_cases = []
    for case in PRESENTATION_CASES:
        ids, tags, image_grids, video_grids = build_presentation(
            tokenizer, case["prompt"], case["conditions"]
        )
        mm = processor.create_mm_token_type_ids([ids])
        if isinstance(mm, torch.Tensor):
            mm = mm.cpu().numpy()
        mm = np.asarray(mm, dtype=np.int32).reshape(-1)
        pos = rope_positions(ids, mm, image_grids, video_grids)
        pres_cases.append(
            {
                **case,
                "ids": ids,
                "tags": tags,
                "mm": mm.tolist(),
                "positions": pos.tolist(),
            }
        )
    (OUT / "presentation_cases.json").write_text(
        json.dumps(
            {"source": "H3 presentation + Qwen3VL get_rope_index", "cases": pres_cases},
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    processor_references(processor)

    # The conditioner references used these exact prompt strings.  T2VA/I2VA
    # read the fixture files as-is (including their trailing newline); the
    # Ref2VA reference passed PROMPT without the newline the case writer added.
    fixture = ROOT / "fixtures" / "h3"
    (OUT / "prompt_t2va.txt").write_text(
        (fixture / "case-T2VA-sglang-5s" / "prompt.txt").read_text(), encoding="utf-8"
    )
    (OUT / "prompt_i2va.txt").write_text(
        (fixture / "case-I2VA" / "prompt.txt").read_text(), encoding="utf-8"
    )
    ref2va_prompt = (ROOT / "out" / "case-Ref2VA-lineart" / "prompt.txt").read_text(
        encoding="utf-8"
    )
    if ref2va_prompt.endswith("\n"):
        ref2va_prompt = ref2va_prompt[:-1]
    (OUT / "prompt_ref2va.txt").write_text(ref2va_prompt, encoding="utf-8")
    print(f"wrote {len(tok_cases)} tokenizer cases and {len(pres_cases)} presentation cases to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
