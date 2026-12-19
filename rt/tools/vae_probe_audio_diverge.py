#!/usr/bin/env python3
"""Find the first module where the audio decoder's activations blow up when the
weights are cast to fp16 / bf16.  Diagnostic for `vae_probe_audio.py`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vae_probe_audio import load_audio_vae

ROOT = Path(__file__).resolve().parents[2]
AUDIO_DIR = Path("/mnt/dache/models/MiniMax-H3/audio_vae")
LATENTS = ROOT / "fixtures/h3/case-I2VA/denoise_steps_57_b50/a_x_out_48.npy"


def run(model, lat, device, dtype, tag):
    rec = {}
    handles = []

    def hook(name):
        def fn(_m, _i, out):
            o = out[0] if isinstance(out, (tuple, list)) else out
            if torch.is_tensor(o) and o.is_floating_point():
                v = o.detach().float()
                rec[name] = (float(v.abs().max()), int((~torch.isfinite(v)).sum()))
        return fn

    for name, mod in model.named_modules():
        if len(list(mod.children())) == 0 and name:
            handles.append(mod.register_forward_hook(hook(name)))
    with torch.no_grad():
        y = model.decode(lat.to(device=device, dtype=dtype if dtype else torch.float32), return_dict=False)[0]
    for h in handles:
        h.remove()
    print(f"{tag}: out absmax={float(y.abs().max()):.4g} nan={int((~torch.isfinite(y)).sum())}", flush=True)
    return rec, y.float().cpu()


def main():
    torch.set_num_threads(32)
    model = load_audio_vae(fold_weight_norm=True)
    cfg = json.loads((AUDIO_DIR / "config.json").read_text())
    mean = torch.tensor(cfg["latents_mean"]).view(1, -1, 1)
    std = torch.tensor(cfg["latents_std"]).view(1, -1, 1)
    rows = np.load(LATENTS)
    lat = torch.from_numpy(rows).reshape(2, 320, 32).permute(0, 2, 1).contiguous() * std + mean
    lat = lat[:1]  # one stereo channel is enough to localise the blow-up

    ref, yref = run(model, lat, "cpu", None, "fp32")
    for dtype, tag in ((torch.float16, "fp16"), (torch.bfloat16, "bf16")):
        m = load_audio_vae(fold_weight_norm=True)
        m.to(dtype).to("xpu")
        rec, y = run(m, lat, "xpu", dtype, tag)
        del m
        torch.xpu.empty_cache()
        print(f"\n--- {tag}: modules whose absmax is >4x or nan vs fp32 ---")
        bad = []
        for k, (mx, nan) in rec.items():
            rmx, rnan = ref.get(k, (0.0, 0))
            if nan or (rmx > 0 and (mx / rmx > 4 or mx / rmx < 0.25)):
                bad.append((mx / rmx if rmx else float("inf"), k, rmx, mx, nan))
        bad.sort(reverse=True)
        for ratio, k, rmx, mx, nan in bad[:25]:
            print(f"  {k:60s} fp32={rmx:10.4g} {tag}={mx:10.4g} ratio={ratio:9.3g} nan={nan}")
        print(f"  total flagged {len(bad)}")


if __name__ == "__main__":
    main()
