# Native video VAE encoder (TODO_20 P0-3)

Status: **video encoder implemented / validated**.  The audio encoder is implemented separately in [`AUDIO_ENCODER.md`](AUDIO_ENCODER.md).
This is the independent operator entry for P0-3, not yet wired into the `rt`
phase manager (P0-4; see [`PHASE_ENCODE.md`](PHASE_ENCODE.md)).

The implementation is `src/vae_encode.cpp` / `src/vae_encode.h`, with companion
GPU kernels in `kernels/vae_enc.cl` and the reference test in
`test/vae_encoder_test.cpp`.

## What it implements

- Released `AutoencoderKLMiniMaxH3` encoder path: `encoder.*` + `quant_conv.*`,
  every tensor **FP32** (`_keep_in_fp32_modules` semantics).
- Causal 3D convolution via oneDNN's direct **FP32 3D convolution** on the Level
  Zero engine, with no TF32/FP16 setting.  Spatial padding is reflection;
  temporal padding is causal zero (`kernel_t - 1` frame).  Downsample3d uses the
  asymmetric bottom/right reflect pad (stride 2).
- Per-frame GroupNorm(32, eps 1e-6) + SiLU, ResnetBlock3d and shortcut, the 3x3x3
  in/out convolutions, and the 1x1x1 `quant_conv`.
- Official temporal geometry: `clip_length=17`, pad by repeating the last frame
  to a multiple of 17, encode clips independently, concatenate the latent frames,
  then drop `token_drop=3`.  A single frame uses the spatial-only path.
- Official spatial tiling: 256 px tiles with 64 px minimum overlap, latent-space
  linear blend using the same `_split_tiles` / `_stitch_tiles` semantics as
  diffusers (including its raw-neighbour blend order).
- Posterior `sample(seed=42)` with PyTorch CPU MT19937 + Box–Muller order, fp16
  round-to-nearest-even, then `latents_mean` / `latents_std` normalization.
- Official `(clip, tile)` units are scheduled dynamically over the requested
  cards; there is no inter-card communication because the units are independent.
- The test entry reports raw 48-channel moments and final normalized 24-channel
  latents, so errors can be attributed to the encoder/stitching rather than the
  posterior draw.

Not in this video-only slice: raw media/FFmpeg front end, tokenizer or layout,
15s/reference UI, and phase manager integration.  The audio encoder is in
[`AUDIO_ENCODER.md`](AUDIO_ENCODER.md).  The video decoder is unchanged (still the
existing f16 decoder).

## API

```cpp
#include "vae_encode.h"

vae::EncoderOptions opt;
opt.cards = 4;
opt.posterior = vae::PosteriorMode::Sample; // default, seed 42
opt.keep_moments = true;                    // optional raw comparator

vae::EncoderOutput out;
vae::EncoderStats st;
std::string err;
bool ok = vae::encode_video(ze, "/mnt/dache/models/MiniMax-H3/vae",
                            pixels_nchw, frames, height, width, opt, out, st, err);
```

`pixels_nchw` is a host fp32 `(3, frames, height, width)` tensor already in the
VAE's ImageNet-normalized pixel space (`(pixel/255 - mean) / std`).  Height and
width must be multiples of 16, matching the VAE's spatial compression ratio.  The
output is `(24, latent_frames, height/16, width/16)` C-order.  All paths and
metadata are owned by the caller; there is no hidden fixture or Python process.

## Building and running the reference test

```bash
cd rt
make -j8 kernels build/vae_encoder_test

./build/vae_encoder_test \
  --pixels test/ref/vae_encoder/keyframe_pixels_norm.npy \
  --ref test/ref/vae_encoder/keyframe_cpu_latent.npy \
  --ref-moments test/ref/vae_encoder/keyframe_cpu_moments.npy \
  --cards 4
```

`--cards` uses the official units on that many cards.  `--mean` selects the
posterior mean, `--no-tiling` is a debug switch, and `--ref-moments` is optional.
The test exits non-zero on a numerical failure.  To run the whole checked-in set
(keyframe CPU, video22, video90) at once:

```bash
cd rt && ./test/vae_encoder_refs.sh           # CARDS=4 by default
# WITH_GPU_KEYFRAME=1 ./test/vae_encoder_refs.sh  # also run the CUDA keyframe reference
```

See `test/ref/vae_encoder/README.md` for the fixture list and regeneration
commands.

## Geometry

| item | value |
|---|---|
| temporal compression | 4 (`temporal_downsample_factors` 1,2,2,1,1,1) |
| spatial compression | 16 (four stride-2 downsamples) |
| clip length / token drop | 17 pixel frames / 3 latent frames |
| target relation | `17n+5` frames -> `5n+2` latent frames |
| tile geometry | 256 px / 64 px min overlap, 4 rows x 7 cols at 768x1344 |
| latent shape, 90x768x1344 | `[24,27,48,84]` |
| moments shape, 90x768x1344 | `[48,27,48,84]` |

## Validation (2026-12-27)

Native (oneDNN direct FP32, 4xA750) against released diffusers 0.43.0.  The
reference tool is `tools/vae_encoder_ref.py`; the model is materialized with only
`encoder.*` + `quant_conv.*`, and the CPU and CUDA reference runs use 4 threads.

| case | reference | moments rel | latent rel | latent max abs |
|---|---|---:|---:|---:|
| keyframe 768x1344 | CPU FP32 | 5.61e-7 | 1.85e-5 | 1.26e-3 |
| keyframe 768x1344 | CUDA FP32 | 1.37e-3 | 6.74e-3 | 4.41e-1 |
| video 22x128x128 | CUDA FP32 | 2.58e-4 | 7.28e-4 | 3.67e-2 |
| video 90x64x64 | CUDA FP32 | 2.33e-4 | 4.52e-4 | 1.56e-2 |
| video 90x768x1344 (full Ref2VA) | CUDA FP32 | 1.71e-3 | 5.24e-3 | 6.96e-1 |

The full 90-frame result uses the 6 temporal clips x 28 tiles = 168 official
units.  Raw reference latent from `out/case-Ref2VA-lineart/reference_latents.npy`
is reproduced with the same 0.52% final relative error (the fresh CUDA reference
and the stored one are consistent).  The CPU/CUDA reference spread is itself
0.674% relative for this keyframe, i.e. the native encoder reproduces the CPU
reference to 1.85e-5 relative (moments 5.61e-7) and is within the
CUDA-vs-CPU algorithm spread for the same FP32 model.  This is why the test's
default envelope is relative < 2% for the final latent and < 1% for the raw
moments, while the reported numbers are much smaller.

1-card and 4-card native outputs are **bitwise identical** for the keyframe and
22-frame cases (same units, same deterministic per-unit arithmetic).  The P0-4
phase integration still needs to validate a 1-card vs 4-card full-size model in
one executable; the P0-4 phase manager now does this (`rt --encode-phase`).  The audio encoder is documented in
[`AUDIO_ENCODER.md`](AUDIO_ENCODER.md).

### Performance observed (90x768x1344)

P=4, 4xA750: weights 0.60 s, init 0.18 s, encode 54.3 s, stitch 0.07 s, post
0.13 s (about 58 s total in the test).  Host RSS was ~2.6 GB.  During the 90-frame
run `xpu-smi` showed ~7.38 GiB in use on one A750 (near the ~7.5 GiB budget), so
the P0-4 phase manager should still record/optimize peak memory rather than assume
the earlier 3-4 GiB estimate.  The 4070 Ti Super CUDA reference took 57 s for the
same encode, so the native 4-card path is already in the same range while
matching the FP32 CPU reference.

## Known limits / notes

- The input must already be normalized and NCHW; media decode/resize and the
  SGLang/diffusers pipeline's frame selection are P1.
- The checkpoint architecture is fixed to the released MiniMax-H3 video VAE
  configuration; unsupported geometry is rejected with an explicit error.
- The first implementation chooses oneDNN `convolution_direct` with strict FP32
  and deterministic attributes.  It matches the CPU reference tightly; the GPU
  reference difference is cuDNN's different FP32 accumulation order.
- GPU weights are packed in oneDNN's preferred layout once per geometry and
  reused for all tiles/clips.  Activation buffers are kept per card and reused
  across units; peak memory is therefore per-tile and independent of reference
  duration (the host-side latent grows with duration).
