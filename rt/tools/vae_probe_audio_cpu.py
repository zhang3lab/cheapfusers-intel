#!/usr/bin/env python3
"""One-off: clean-fixture fp16/bf16 audio SNR on CPU (short slice, avoids the XPU
long-sequence fp16 bug documented in RESEARCH_vae_decode.md §5.2)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vae_probe_audio import load_audio_vae

AUDIO_DIR = Path("/mnt/dache/models/MiniMax-H3/audio_vae")
LATENTS = Path("fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder/a_x_out_48.npy")


def main() -> None:
    torch.set_num_threads(8)
    cfg = json.loads((AUDIO_DIR / "config.json").read_text())
    mean = torch.tensor(cfg["latents_mean"]).view(1, -1, 1)
    std = torch.tensor(cfg["latents_std"]).view(1, -1, 1)
    rows = np.load(LATENTS)
    lat = torch.from_numpy(rows).reshape(2, 320, 32).permute(0, 2, 1).contiguous() * std + mean
    lat = lat[:1, :, :20]
    m = load_audio_vae(True)
    with torch.no_grad():
        ref = m.decode(lat, return_dict=False)[0].float()
    print(f"fp32 peak {float(ref.abs().max()):.4f}", flush=True)
    for dt in (torch.float16, torch.bfloat16):
        mc = load_audio_vae(True).to(dt)
        with torch.no_grad():
            y = mc.decode(lat.to(dt), return_dict=False)[0].float()
        d = y - ref
        snr = 10 * np.log10(float((ref ** 2).sum()) / max(float((d ** 2).sum()), 1e-30))
        print(f"{dt} cpu: peak {float(y.abs().max()):.4f} snr {snr:.2f} dB "
              f"maxabs {float(d.abs().max()):.3g}", flush=True)


if __name__ == "__main__":
    main()
