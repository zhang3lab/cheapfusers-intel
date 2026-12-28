#!/usr/bin/env python3
"""Generate BF16 Qwen3-VL vision/text references for the native C++ towers.

The native runtime (rt/src/qwen3vl_*.cpp) implements Qwen3-VL-32B's vision tower
and the first 50 language layers in BF16.  This script produces the inputs and
upstream outputs those tests compare against:

  vision_image_*   -- the case-I2VA keyframe through the HF vision tower (t=1)
  vision_video_*   -- a synthetic 4-plane video with the same h/w (t=4, the
                      Ref2VA grid width/height); planes differ so a tDP order
                      bug cannot hide
  text_t2va_*      -- the 26-token SGLang T2VA prompt through language layers
  text_image_*     -- the 1935-token I2VA presentation (image + prompt) through
                      the vision tower and language layers

Inputs are saved exactly as the native tests read them:
  * pixel_values as uint16 BF16 bits, [patches, 1536]
  * token ids int32 / position_ids int64 [3, S] / visual_pos int32 [S]
  * feature outputs (pooler + 3 deepstack) float32
  * language hidden_states[k] as uint16 BF16 bits, [S, 5120]

The HF language layers are streamed one at a time from the 63 GB checkpoint;
the vision tower, embedding and final norm stay resident.  This mirrors the
official hidden_states[50] tap (final norm is never used).

Run with the CUDA environment (16 GB is enough for BF16 streaming):

    .venv-cuda/bin/python rt/tools/qwen3vl_ref.py \
        --out rt/test/ref/qwen3vl --layers 50
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL = Path("/mnt/dache/models/MiniMax-H3")
TE = MODEL / "text_encoder"
FX = Path(__file__).resolve().parents[2] / "fixtures" / "h3"
DEFAULT_IMAGE = FX / "case-I2VA" / "keyframe.png"
DEFAULT_PROMPT = FX / "case-T2VA-sglang-5s" / "prompt.txt"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "test" / "ref" / "qwen3vl"
SELECTED_LAYERS = (0, 1, 2, 3, 50)


def log(msg: str) -> None:
    print(f"[qwen3vl-ref] {msg}", flush=True)


def bf16_bits(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(torch.bfloat16).cpu().view(torch.uint16).numpy()


def save_array(path: Path, a: np.ndarray) -> None:
    np.save(path, a)
    log(f"  wrote {path.name} {a.shape} {a.dtype}")


class ShardReader:
    def __init__(self, repo: Path):
        idx = json.loads((repo / "model.safetensors.index.json").read_text())["weight_map"]
        self.map = idx
        self.repo = repo
        self._open: dict[str, object] = {}

    def _f(self, name: str):
        from safetensors import safe_open

        rel = self.map[name]
        if rel not in self._open:
            self._open[rel] = safe_open(str(self.repo / rel), framework="pt", device="cpu")
        return self._open[rel]

    def names_under(self, prefix: str) -> list[str]:
        return sorted(n for n in self.map if n.startswith(prefix))

    def get(self, name: str) -> torch.Tensor:
        return self._f(name).get_tensor(name)


def build_meta_model(layers: int, dev: torch.device):
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    cfg = Qwen3VLConfig.from_pretrained(str(TE))
    with torch.device("meta"):
        model = Qwen3VLForConditionalGeneration(cfg)
    lm = model.model.language_model
    # rotary inv_freq buffers are init-time state, not checkpoint tensors
    with torch.device("cpu"):
        lm.rotary_emb = type(lm.rotary_emb)(lm.config)
    lm.rotary_emb = lm.rotary_emb.to(dev)
    vis = model.model.visual
    with torch.device("cpu"):
        vis.rotary_emb = type(vis.rotary_emb)(vis.config)
    vis.rotary_emb = vis.rotary_emb.to(dev)
    keep = list(lm.layers)[:layers]
    lm.layers = torch.nn.ModuleList(keep)
    return model, lm, vis


def load_static(module: torch.nn.Module, prefix: str, reader: ShardReader, dev, wd) -> None:
    sd = {n[len(prefix):]: reader.get(n).to(wd).to(dev) for n in reader.names_under(prefix)}
    if not sd:
        raise SystemExit(f"no checkpoint tensors under {prefix}")
    module.load_state_dict(sd, strict=True, assign=True)
    log(f"loaded {len(sd):3d} tensors into {prefix[:-1]}")
    del sd


def _param_specs(layer):
    """(submodule name, parameter name, shape, dtype) for a meta layer."""
    specs = []
    for mod_name, mod in layer.named_modules():
        for pname, p in mod._parameters.items():
            if p is not None:
                specs.append((mod_name, pname, tuple(p.shape), p.dtype))
    return specs


def _free_layer_to_meta(layer, specs) -> None:
    # Empty tensors cannot be assigned a checkpoint with a different shape, and
    # the next forward must be able to reload the layer.  A meta tensor has the
    # right shape but no storage, so assign=True works again.
    for mod_name, pname, shape, dtype in specs:
        mod = layer.get_submodule(mod_name)
        mod._parameters[pname] = torch.nn.Parameter(
            torch.empty(shape, dtype=dtype, device="meta"), requires_grad=False)


def stream_language_layers(lm, reader: ShardReader, dev, wd) -> None:
    keep = list(lm.layers)
    id_map = {id(m): i for i, m in enumerate(keep)}
    specs = {id(m): _param_specs(m) for m in keep}
    layer_cls = type(keep[0])
    orig_forward = layer_cls.forward

    def streaming_forward(self, *args, **kwargs):
        i = id_map[id(self)]
        pre = f"model.language_model.layers.{i}."
        t = time.time()
        sd = {n[len(pre):]: reader.get(n).to(wd).to(dev) for n in reader.names_under(pre)}
        self.load_state_dict(sd, strict=True, assign=True)
        del sd
        out = orig_forward(self, *args, **kwargs)
        _free_layer_to_meta(self, specs[id(self)])
        log(f"language layer {i:2d}/{len(keep)-1} {time.time()-t:5.1f}s")
        return out

    layer_cls.forward = streaming_forward


def run_vision(model, vis, pixels: torch.Tensor, grid: torch.Tensor, dev):
    with torch.inference_mode():
        t0 = time.time()
        out = vis(pixels.to(dev, torch.bfloat16), grid_thw=grid.to(dev))
        torch.cuda.synchronize()
        log(f"vision forward {time.time()-t0:.1f}s grid={grid.tolist()}")
    return {
        "pooler": out.pooler_output.float().cpu().numpy(),
        "deepstack": [d.float().cpu().numpy() for d in out.deepstack_features],
    }


def save_vision(outdir: Path, tag: str, pixels_bf16: torch.Tensor, grid: torch.Tensor,
                ref: dict) -> None:
    save_array(outdir / f"vision_{tag}_pixels.npy", bf16_bits(pixels_bf16).reshape(-1, 1536))
    save_array(outdir / f"vision_{tag}_grid.npy", grid.cpu().numpy().astype(np.int64))
    save_array(outdir / f"vision_{tag}_pooler.npy", ref["pooler"])
    for i, d in enumerate(ref["deepstack"]):
        save_array(outdir / f"vision_{tag}_deepstack{i}.npy", d)


def run_language(model, lm, ids: np.ndarray, positions: np.ndarray,
                 pixels: torch.Tensor | None, grid: torch.Tensor | None,
                 mm: np.ndarray | None, layers: int, dev,
                 all_layers: bool = False) -> dict[int, np.ndarray]:
    ids_t = torch.tensor(ids, dtype=torch.long, device=dev)[None]
    pos_t = torch.tensor(positions, dtype=torch.long, device=dev)
    if pos_t.ndim == 2:
        pos_t = pos_t[:, None, :]
    kwargs = dict(
        input_ids=ids_t,
        position_ids=pos_t,
        attention_mask=torch.ones_like(ids_t),
        output_hidden_states=True,
        use_cache=False,
        # H3 consumes the raw hidden stream after 50 layers.  The capture
        # decorator otherwise overwrites hidden_states[-1] with the final
        # (post-norm) last_hidden_state.
        tie_last_hidden_states=False,
    )
    if pixels is not None:
        kwargs["pixel_values"] = pixels.to(dev, torch.bfloat16)
        kwargs["image_grid_thw"] = grid.to(dev)
    if mm is not None:
        kwargs["mm_token_type_ids"] = torch.tensor(mm, dtype=torch.long, device=dev)[None]
    with torch.inference_mode():
        t0 = time.time()
        out = model.model(**kwargs)
        torch.cuda.synchronize()
        hs = out.hidden_states
        log(f"language forward {len(hs)-1} layers {time.time()-t0:.1f}s, "
            f"hidden_states={len(hs)}")
        wanted = list(range(layers + 1)) if all_layers else sorted(
            set(list(SELECTED_LAYERS) + [layers]))
        wanted = [k for k in wanted if k <= layers]
        result = {k: bf16_bits(hs[k][0]) for k in wanted}
    del out, hs
    torch.cuda.empty_cache()
    return result


def make_presentation(processor, tokenizer, prompt: str, grid: torch.Tensor, tag: str):
    from transformers import Qwen3VLProcessor  # noqa: F401  (type hint only)

    merge = processor.image_processor.merge_size**2
    n_tok = int(grid.prod()) // merge
    label = tokenizer("<Picture 1>: ", add_special_tokens=False)["input_ids"]
    vs = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    ve = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    ids = label + [vs] + [pad] * n_tok + [ve] + tokenizer(prompt, add_special_tokens=False)["input_ids"]
    mm = processor.create_mm_token_type_ids([ids])
    if isinstance(mm, torch.Tensor):
        mm = mm.cpu().numpy()
    mm = np.asarray(mm, dtype=np.int32).reshape(-1)
    return np.asarray(ids, dtype=np.int32), n_tok, mm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--layers", type=int, default=50)
    ap.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    ap.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    ap.add_argument("--image-prompt", type=Path, default=FX / "case-I2VA" / "prompt.txt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-vision", action="store_true", help="text references only")
    ap.add_argument("--skip-text", action="store_true", help="vision references only")
    ap.add_argument("--skip-t2va", action="store_true")
    ap.add_argument("--skip-image", action="store_true")
    ap.add_argument("--skip-video", action="store_true")
    ap.add_argument("--ids", type=Path, default=None,
                    help="use an explicit int token id file instead of --prompt")
    ap.add_argument("--video-planes", type=int, default=4,
                    help="synthetic video t planes (default 4; 15 = 15s pressure)")
    ap.add_argument("--all-layers", action="store_true",
                    help="save every hidden_states[k] (debug)")
    a = ap.parse_args()
    if not (1 <= a.layers <= 50):
        raise SystemExit("--layers must be in 1..50")
    if a.video_planes < 1:
        raise SystemExit("--video-planes must be >= 1")
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.set_grad_enabled(False)

    from transformers import Qwen2TokenizerFast, Qwen3VLProcessor

    processor = Qwen3VLProcessor.from_pretrained(str(MODEL / "processor"))
    tokenizer = Qwen2TokenizerFast.from_pretrained(str(MODEL / "tokenizer"))

    model, lm, vis = build_meta_model(a.layers, dev)
    reader = ShardReader(TE)

    # ---- vision tower -----------------------------------------------------
    need_vision = not a.skip_vision or (not a.skip_text and not a.skip_image)
    if need_vision:
        load_static(vis, "model.visual.", reader, dev, torch.bfloat16)
        load_static(lm.embed_tokens, "model.language_model.embed_tokens.", reader, dev,
                    torch.bfloat16)
        load_static(lm.norm, "model.language_model.norm.", reader, dev, torch.bfloat16)

    pix_img = None
    grid_img = None
    if need_vision and (a.image.exists() if hasattr(a.image, "exists") else True):
        img = Image.open(a.image).convert("RGB")
        # case-I2VA's official 1344x768 canvas: the vision grid is [1,48,84].
        img = img.resize((1344, 768), Image.Resampling.LANCZOS)
        vision_inputs = processor.image_processor(images=[img], return_tensors="pt")
        pix_img = vision_inputs["pixel_values"].to(torch.bfloat16)
        grid_img = vision_inputs["image_grid_thw"].to(torch.int64)
        log(f"image grid {grid_img.tolist()} patches {tuple(pix_img.shape)}")
        if not a.skip_vision:
            ref = run_vision(model, vis, pix_img, grid_img, dev)
            save_vision(a.out, "image", pix_img, grid_img, ref)
            del ref
            gc.collect()
            torch.cuda.empty_cache()

        if not a.skip_video and not a.skip_vision:
            # Synthetic t=4 video with the same h/w as the Ref2VA grid.  Each
            # plane is a differently scaled copy so the t-order is testable.
            reps = []
            for i in range(a.video_planes):
                reps.append((pix_img * (1.0 + 0.01 * i) + (0.003 * i)).to(torch.bfloat16))
            pix_vid = torch.cat(reps, dim=0)
            grid_vid = torch.tensor([[a.video_planes, int(grid_img[0, 1]), int(grid_img[0, 2])]],
                                    dtype=torch.int64)
            log(f"video grid {grid_vid.tolist()} patches {tuple(pix_vid.shape)}")
            ref = run_vision(model, vis, pix_vid, grid_vid, dev)
            save_vision(a.out, "video", pix_vid, grid_vid, ref)
            del ref, pix_vid, reps
            gc.collect()
            torch.cuda.empty_cache()

    # ---- language layers (streamed) --------------------------------------
    stream_language_layers(lm, reader, dev, torch.bfloat16)
    if a.ids is not None:
        prompt_ids = np.load(a.ids).astype(np.int64).reshape(-1).astype(np.int32)
        log(f"text-only ids: {len(prompt_ids)} tokens from {a.ids}")
    else:
        prompt_ids = np.asarray(
            tokenizer(a.prompt.read_text(), add_special_tokens=False)["input_ids"],
            dtype=np.int32)
    if not a.skip_text and not a.skip_t2va:
        log(f"text-only prompt: {len(prompt_ids)} tokens")
        pos = np.tile(np.arange(len(prompt_ids), dtype=np.int64)[None], (3, 1))
        ref = run_language(model, lm, prompt_ids, pos, None, None, None, a.layers, dev,
                           a.all_layers)
        save_array(a.out / "text_t2va_ids.npy", prompt_ids)
        save_array(a.out / "text_t2va_positions.npy", pos)
        save_array(a.out / "text_t2va_visual_pos.npy",
                   np.full(len(prompt_ids), -1, dtype=np.int32))
        for k, h in ref.items():
            save_array(a.out / f"text_t2va_hidden_l{k}.npy", h)
        del ref
        gc.collect()
        torch.cuda.empty_cache()

    if (not a.skip_text and not a.skip_image and pix_img is not None):
        ids, n_image_tokens, mm = make_presentation(
            processor, tokenizer, a.image_prompt.read_text(), grid_img, "image")
        log(f"image presentation: {len(ids)} tokens, {n_image_tokens} image tokens")
        ids_t = torch.tensor(ids, dtype=torch.long)[None]
        mm_t = torch.tensor(mm, dtype=torch.long)[None]
        pos, _ = model.model.get_rope_index(
            ids_t, mm_t, image_grid_thw=grid_img, video_grid_thw=None)
        if pos.ndim == 3:
            pos = pos[:, 0, :]
        pos = pos.cpu().numpy().astype(np.int64)
        visual = np.full(len(ids), -1, dtype=np.int32)
        visual[mm == 1] = np.arange(int((mm == 1).sum()), dtype=np.int32)
        save_array(a.out / "text_image_ids.npy", ids)
        save_array(a.out / "text_image_positions.npy", pos)
        save_array(a.out / "text_image_visual_pos.npy", visual)
        save_array(a.out / "text_image_mm_token_type_ids.npy", mm)
        ref = run_language(model, lm, ids, pos, pix_img, grid_img, mm, a.layers, dev,
                           a.all_layers)
        for k, h in ref.items():
            save_array(a.out / f"text_image_hidden_l{k}.npy", h)
        del ref
        gc.collect()
        torch.cuda.empty_cache()

    meta = {
        "model": str(TE),
        "layers": a.layers,
        "precision": "bfloat16",
        "device": str(dev),
        "image": str(a.image),
        "prompt": str(a.prompt),
        "image_prompt": str(a.image_prompt),
        "selected_layers": sorted(set(list(SELECTED_LAYERS) + [a.layers])),
        "vision_images": f"image grid [1,48,84], video synthetic grid [{a.video_planes},48,84]",
        "note": "hidden_states[k] is BF16 before final norm; "
                "vision outputs pooler+deepstack are BF16 widened to f32",
    }
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    log(f"done -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
