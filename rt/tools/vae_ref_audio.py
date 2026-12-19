#!/usr/bin/env python3
"""Per-stage fp32 reference for the audio VAE decoder (M4-C).

`vae_probe_audio.py` measured the dtypes; this dumps *every module's output* of the
decode path so the C++ port can be checked one op at a time:

  dec_in_proj -> decoder.conv_pre -> 7 x (ConvTranspose1d + 3 AMPBlocks)
              -> activation_post (alias-free SnakeBeta) -> conv_post -> clamp

The checkpoint's `weight_norm` is folded in fp32 first (what an inference engine
materialises), and the model runs in fp32 on the CPU.

  .venv-xpu/bin/python rt/tools/vae_ref_audio.py --out /tmp/vae_audio_ref

Writes <out>/stages.npz (one float32 array per module, C-order) plus
<out>/lat.npy (the denormalised latents) and <out>/audio.npy (2,1,256000).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

AUDIO_DIR = Path("/mnt/dache/models/MiniMax-H3/audio_vae")
LATENTS = Path("fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder/a_x_out_48.npy")


def load_audio_vae():
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import AutoencoderKLMiniMaxH3Audio

    cfg = json.loads((AUDIO_DIR / "config.json").read_text())
    cfg.pop("_class_name", None)
    cfg.pop("_diffusers_version", None)
    model = AutoencoderKLMiniMaxH3Audio(**cfg)
    state = load_file(str(AUDIO_DIR / "diffusion_pytorch_model.safetensors"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"state dict mismatch: missing={missing[:4]} unexpected={unexpected[:4]}")
    model.eval()
    folded = 0
    for mod in model.modules():
        if "weight_g" in mod._parameters and "weight_v" in mod._parameters:
            torch.nn.utils.remove_weight_norm(mod)
            folded += 1
    print(f"folded {folded} weight_norm convolutions", flush=True)
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/vae_audio_ref")
    ap.add_argument("--latents", default=str(LATENTS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(32)
    model = load_audio_vae()

    cfg = json.loads((AUDIO_DIR / "config.json").read_text())
    mean = torch.tensor(cfg["latents_mean"]).view(1, -1, 1)
    std = torch.tensor(cfg["latents_std"]).view(1, -1, 1)
    rows = np.load(args.latents)                         # (640, 32) channel-major
    lat = torch.from_numpy(rows).reshape(2, 320, 32).permute(0, 2, 1).contiguous()   # (2, 32, 320)
    lat = lat * std + mean
    np.save(out / "lat.npy", lat.numpy())
    print(f"latents {tuple(lat.shape)}", flush=True)

    stages: dict[str, np.ndarray] = {}

    def hook(name: str):
        def f(_mod, _inp, outp):
            if isinstance(outp, torch.Tensor):
                stages[name] = outp.detach().float().cpu().numpy()
        return f

    # dec_in_proj + the modules whose output we compare against.  The anti-aliased
    # activations have three tensors each x 126 of them, which is 10 GB of dump for
    # no extra information: keep the full set for resblocks.0.activations.0 only.
    import re
    keep_re = re.compile(r"decoder\.(ups\.\d+\.0|resblocks\.\d+|activation_post\..*|conv_pre|conv_post"
                         r"|resblocks\.0\..*)$")
    model.dec_in_proj.register_forward_hook(hook("dec_in_proj"))
    for name, mod in model.decoder.named_modules():
        if not name or list(mod.children()) and not re.match(r"decoder\.resblocks\.\d+$", "decoder." + name):
            continue
        if name == "" or keep_re.match("decoder." + name):
            mod.register_forward_hook(hook("decoder." + name))

    with torch.no_grad():
        y = model.decode(lat, return_dict=False)[0]
    print(f"decoded {tuple(y.shape)}  rms={float(y.pow(2).mean().sqrt()):.5f} "
          f"peak={float(y.abs().max()):.5f}", flush=True)

    np.save(out / "audio.npy", y.numpy())
    nbytes = sum(v.nbytes for v in stages.values())
    print(f"stage dump {nbytes / 2**20:.1f} MiB in {len(stages)} tensors", flush=True)
    # one .npy per module: the C++ test looks a stage up by name, and a single npz
    # of 0.5 GB would have to be rescanned for every comparison
    sdir = out / "stages"
    sdir.mkdir(exist_ok=True)
    for k, v in stages.items():
        np.save(sdir / (k + ".npy"), v)
    meta = {"lat_shape": list(lat.shape), "audio_shape": list(y.shape),
            "stages": {k: list(v.shape) for k, v in stages.items()}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {len(stages)} stage tensors to {out}/stages.npz", flush=True)
    for k in sorted(stages):
        print(f"  {k:52s} {list(stages[k].shape)}")


if __name__ == "__main__":
    main()
