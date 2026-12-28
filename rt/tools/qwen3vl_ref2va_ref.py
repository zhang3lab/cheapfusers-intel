#!/usr/bin/env python3
"""BF16 Qwen3-VL reference for the actual Ref2VA LineartAnime presentation.

The fixture builders use the NF4 conditioner (16 GB CUDA card / 62 GB host).
For the native BF16 tower work we instead stream the language layers one at a
time with HF BF16, exactly like rt/tools/qwen3vl_ref.py, on the real Ref2VA
reference video and its 4113-token presentation.

The output directory uses the shared `image` file slot so the existing
qwen3vl_vision_test / qwen3vl_text_test / qwen3vl_encoder_test can consume it:

  vision_image_pixels.npy   actual video patches [16128][1536] BF16 bits
  vision_image_grid.npy     [[4,48,84]]
  vision_image_pooler.npy   HF BF16 vision pooler [4040][5120] f32
  vision_image_deepstack*.npy
  text_image_ids.npy        Ref2VA presentation ids [4113]
  text_image_positions.npy  mRoPE positions [3][4113]
  text_image_visual_pos.npy video-token -> feature row
  text_image_hidden_l*.npy  HF BF16 hidden_states (pre final norm)

Run with the CUDA environment:
    .venv-cuda/bin/python rt/tools/qwen3vl_ref2va_ref.py \
        --out rt/test/ref/qwen3vl_ref2va --layers 50
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fixtures" / "h3"))
sys.path.insert(0, str(ROOT / "rt" / "tools"))
import qwen3vl_ref as q  # noqa: E402
from ref2va_common import (  # noqa: E402
    FPS, MODEL, NUM_FRAMES, PROMPT, decode_reference_frames,
)

SELECTED_LAYERS = (0, 1, 2, 3, 50)


def bf16_bits(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(torch.bfloat16).cpu().view(torch.uint16).numpy()


def load_video_inputs():
    from diffusers.modular_pipelines.minimax_h3.before_encoder import (
        MiniMaxH3Ref2VASetupStep,
    )
    from diffusers.modular_pipelines.minimax_h3.encoders import (
        MiniMaxH3Ref2VATextEncoderStep,
    )
    from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3VideoReference
    from transformers import Qwen2TokenizerFast, Qwen3VLProcessor

    raw = decode_reference_frames()
    frames = MiniMaxH3Ref2VASetupStep._normalize_video_condition(
        raw, fps=float(FPS), num_frames=NUM_FRAMES, canvas_multiple=32,
        canvas_short_edge=768, canvas_max_pixels=768 * 1344, target_fps=float(FPS))
    reference = MiniMaxH3VideoReference(frames=frames, fps=float(FPS), audio=None)
    processor = Qwen3VLProcessor.from_pretrained(str(MODEL / "processor"))
    tokenizer = Qwen2TokenizerFast.from_pretrained(str(MODEL / "tokenizer"))
    step = MiniMaxH3Ref2VATextEncoderStep(video_sample_fps=2.0)
    vision_inputs, image_counts, video_counts, timestamps = (
        step._gather_vision_features(processor, [reference], float(FPS)))
    ids, tags = step._build_presentation(
        tokenizer, PROMPT, [reference], image_counts, video_counts, timestamps,
        text_tag=1, video_tag=0)
    mm = processor.create_mm_token_type_ids([ids])
    mm = np.asarray(mm, dtype=np.int32).reshape(-1)
    return vision_inputs, np.asarray(ids, dtype=np.int32), tags, mm, processor, tokenizer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=ROOT / "rt/test/ref/qwen3vl_ref2va")
    ap.add_argument("--layers", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-vision-write", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.set_grad_enabled(False)

    vision_inputs, ids, tags, mm, processor, tokenizer = load_video_inputs()
    video_grid = vision_inputs["video_grid_thw"].to(torch.int64)
    pix = vision_inputs["pixel_values_videos"].to(torch.bfloat16)
    print(f"[ref2va-ref] presentation {len(ids)} tokens "
          f"({sum(t == 1 for t in tags)} text, {sum(t == 0 for t in tags)} vision), "
          f"pixels {tuple(pix.shape)} grid {video_grid.tolist()}", flush=True)

    model, lm, vis = q.build_meta_model(a.layers, dev)
    reader = q.ShardReader(q.TE)
    q.load_static(vis, "model.visual.", reader, dev, torch.bfloat16)
    q.load_static(lm.embed_tokens, "model.language_model.embed_tokens.", reader, dev,
                  torch.bfloat16)
    q.load_static(lm.norm, "model.language_model.norm.", reader, dev, torch.bfloat16)

    if not a.skip_vision_write:
        np.save(a.out / "vision_image_pixels.npy",
                bf16_bits(pix).reshape(-1, 1536))
        np.save(a.out / "vision_image_grid.npy", video_grid.cpu().numpy().astype(np.int64))
        ref = q.run_vision(model, vis, pix, video_grid, dev)
        np.save(a.out / "vision_image_pooler.npy", ref["pooler"])
        for i, d in enumerate(ref["deepstack"]):
            np.save(a.out / f"vision_image_deepstack{i}.npy", d)
        print(f"[ref2va-ref] vision pooler {ref['pooler'].shape} "
              f"deepstack {[d.shape for d in ref['deepstack']]}", flush=True)

    # positions for the presentation (the video grid is consumed per frame block)
    ids_t = torch.tensor(ids, dtype=torch.long)[None]
    mm_t = torch.tensor(mm, dtype=torch.long)[None]
    pos, _ = model.model.get_rope_index(
        ids_t, mm_t, image_grid_thw=None, video_grid_thw=video_grid)
    if pos.ndim == 3:
        pos = pos[:, 0, :]
    pos = pos.cpu().numpy().astype(np.int64)
    video_pad = tokenizer.convert_tokens_to_ids("<|video_pad|>")
    visual = np.full(len(ids), -1, dtype=np.int32)
    vmask = ids == video_pad
    visual[vmask] = np.arange(int(vmask.sum()), dtype=np.int32)
    np.save(a.out / "text_image_ids.npy", ids)
    np.save(a.out / "text_image_positions.npy", pos)
    np.save(a.out / "text_image_visual_pos.npy", visual)
    np.save(a.out / "text_image_mm_token_type_ids.npy", mm)

    q.stream_language_layers(lm, reader, dev, torch.bfloat16)
    ids_td = torch.tensor(ids, dtype=torch.long, device=dev)[None]
    pos_td = torch.tensor(pos, dtype=torch.long, device=dev)[:, None, :]
    mm_td = torch.tensor(mm, dtype=torch.long, device=dev)[None]
    pix_d = pix.to(dev, torch.bfloat16)
    grid_d = video_grid.to(dev)
    with torch.inference_mode():
        t0 = time.time()
        out = model.model(input_ids=ids_td, position_ids=pos_td,
                          attention_mask=torch.ones_like(ids_td),
                          pixel_values_videos=pix_d, video_grid_thw=grid_d,
                          mm_token_type_ids=mm_td,
                          output_hidden_states=True, use_cache=False,
                          tie_last_hidden_states=False)
        torch.cuda.synchronize()
        hs = out.hidden_states
        print(f"[ref2va-ref] language {len(hs)-1} layers in {time.time()-t0:.1f}s", flush=True)
        wanted = sorted(set(list(SELECTED_LAYERS) + [a.layers]))
        for k in wanted:
            if k <= a.layers:
                np.save(a.out / f"text_image_hidden_l{k}.npy", bf16_bits(hs[k][0]))
                print(f"[ref2va-ref]   wrote text_image_hidden_l{k}.npy", flush=True)

    (a.out / "meta.json").write_text(json.dumps({
        "source": "Ref2VA LineartAnime presentation + HF BF16 streaming conditioner",
        "layers": a.layers,
        "tokens": int(len(ids)),
        "text_tokens": int(sum(t == 1 for t in tags)),
        "vision_tokens": int(sum(t == 0 for t in tags)),
        "video_grid_thw": video_grid.tolist(),
        "note": "hidden_states[k] before final norm (tie_last_hidden_states=False); "
                "vision pooler/deepstack are BF16 widened to f32",
    }, indent=2) + "\n")
    print(f"[ref2va-ref] done -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
