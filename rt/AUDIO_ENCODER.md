# Native audio VAE encoder (TODO_20 P0-3)

Status: **audio encoder implemented / validated on one A750** (the `pre_block`
runs on the host); the video encoder is documented in
[`VAE_ENCODER.md`](VAE_ENCODER.md).  This is the independent operator entry for
P0-3; the P0-4 `rt --encode-phase` flow now invokes this encoder
(see [`PHASE_ENCODE.md`](PHASE_ENCODE.md)).

Files:

- [`src/audio_encode.cpp`](src/audio_encode.cpp) / [`src/audio_encode.h`](src/audio_encode.h)
- two encoder kernels appended to [`kernels/audio.cl`](kernels/audio.cl):
  `aud_im2col_s` (strided Conv1d im2col) and `aud_snake1`
- fold/GEMM path reuses the existing `aud_store` + `oneDNN` plain f32 GEMM and
  the existing audio decoder module (`build/kernels/audio_dg2.bin`)
- fixed-tensor test: [`test/audio_encoder_test.cpp`](test/audio_encoder_test.cpp),
  run script [`test/audio_encoder_refs.sh`](test/audio_encoder_refs.sh)
- reference tools: [`tools/audio_encoder_ref.py`](tools/audio_encoder_ref.py),
  [`tools/audio_encoder_inputs.py`](tools/audio_encoder_inputs.py)

## What it implements

- Released FP32 DAC-lineage encoder:
  `encoder.block.0` Conv1d(1→64, k7), five `MiniMaxH3AudioEncoderBlock`s with
  three Snake1d + dilated ResnetUnit(dilation 1/3/9) units each, a Snake1d and
  strided channel-doubling Conv1d (`rates 2,4,4,5,5`), then final Snake1d +
  Conv1d(2048→2048, k3).
- Every `weight_norm` (`weight_g`/`weight_v`) pair is folded in FP32 exactly like
  the existing audio decoder loader; all `Snake1d` alphas are loaded directly
  (the encoder uses `x + 1/(alpha+1e-9) * sin(alpha*x)^2`, not SnakeBeta).
- Conv1d goes through `aud_im2col_s` + oneDNN f32 GEMM, so dilation, stride and
  padding are the released operator's semantics.  Residual add is folded into
  `aud_store`.
- `pre_block`: LayerNorm, causal self-attention (8 heads, head_dim 256, fused
  qkv with q/zero-k/v biases, causal mask), head mean-pool, adaptive average
  pool 256→32, `attn.proj`, `pre_block.proj`, GeGLU MLP (including the inner
  LayerNorm).  This small block runs on the host in FP32.
- `mean_proj` (1x1 Conv1d 32→32) and optional `latents_mean/std` normalization to
  channel-major rows.  `logs_proj` is intentionally not evaluated; MiniMax-H3
  consumes the audio posterior **mean**, never a sampled audio latent.
- Input is a 32 kHz waveform `[batch][samples]`, stereo passed as batch=2; it is
  right-padded with zeros to a multiple of `hop_length=800`, exactly like
  `AutoencoderKLMiniMaxH3Audio.encode`.

Not in this P0 slice: media decode/FFmpeg, resampling/truncation/channel
selection, a Python-free CLI for raw audio files, and phase-manager integration.
The existing audio decoder is unchanged.

## API

```cpp
#include "audio_encode.h"

audio::EncoderOptions opt;
opt.card = 0;                 // single card
opt.normalize_rows = true;    // normalized [B*T,32] rows for the packed layout

audio::EncoderOutput out;
audio::EncoderStats st;
std::string err;
bool ok = audio::encode_audio(ze, "/mnt/dache/models/MiniMax-H3/audio_vae",
                              waveform, /*batch=*/2, /*samples=*/120832,
                              opt, out, st, err);
```

`out.mean` is the model-space posterior mean `[batch,32,T]`.
`out.rows` is the normalized channel-major `[batch*T,32]` layout consumed by the
audio decoder's `latents_from_rows`.  `out.trunk` is an optional diagnostic copy
of the pre-`pre_block` encoder output (`[batch,2048,T]`, `keep_trunk=true`).

## Build and test

```bash
cd rt
make -j8 kernels build/audio_encoder_test
./test/audio_encoder_refs.sh
```

The run script checks both the real 3.75 s example soundtrack and a 15 s repeated
version against CPU-FP32 and CUDA-FP32 diffusers references.  Inputs/references
are in [`test/ref/audio_encoder/`](test/ref/audio_encoder/).

## Validation (2026-12-27)

Diffusers `AutoencoderKLMiniMaxH3Audio.encode(...).latent_dist.mode()` (FP32),
compared on the same waveform.  CPU references run 4 threads; CUDA references
use the RTX 4070 Ti Super.  The native path uses the A750 for the Conv1d trunk
and the host for `pre_block`/`mean_proj`.

| waveform | ref device | mean rel | rows rel |
|---|---|---:|---:|
| example_1 audio, 2x120832 (pads to 2x121600, T=152) | CPU | 2.00e-6 | 2.42e-6 |
| example_1 audio | CUDA | 1.56e-3 | 1.88e-3 |
| repeated 15 s, 2x480000 (T=600) | CPU | 3.85e-6 | 4.67e-6 |
| repeated 15 s | CUDA | 2.24e-3 | 2.68e-3 |

The native Conv1d trunk alone matches the CPU diffusers `encoder` output at
3.74e-6 relative (max abs 1.86e-3).  The CUDA-vs-CPU reference spread itself is
0.156% for example1 and 0.224% for the 15 s waveform; the native encoder is on
the CPU side of that spread, i.e. the CUDA difference is cuDNN vs oneDNN/pt-CPU FP32 accumulation,
not a separate native path.  The test threshold is relative < 1% for both mean
and rows.

Performance observed on one A750:

| waveform | weights | init | Conv1d trunk | pre_block+mean_proj | total |
|---|---:|---:|---:|---:|---:|
| 3.75 s example | 0.82 s | 0.15 s | 1.46 s | 0.18 s | ~2.6 s |
| 15 s | 0.81 s | 0.15 s | 4.28 s | 0.54 s | ~5.8 s |

The 15 s run uses about 0.8 GB host RSS in the test process.  The audio encoder
is single-card; P0 does not propose multi-card audio parallelism.  Weight-norm
folding + device upload is paid per call in this standalone entry; a resident
phase in P0-4 can keep the 0.3 GiB arena loaded.

## Known limits / notes

- `pre_block` is host FP32.  Its qkv linear is 1200x2048x6144 for 15 s and takes
  roughly 0.5 s on the host; the Conv1d trunk is the GPU part.  If P0-4 wants the
  whole phase on the card, the existing video `Gemm` path can be used for the
  linear layers and the causal attention can be ported separately.
- The encoder's audio `Snake1d` uses direct alpha; the decoder's existing
  `aud_snake` is SnakeBeta and is not used by this path.
- The output is posterior mean only.  There is no audio posterior sampling in the
  MiniMax-H3 reference pipeline.
- Input must already be 32 kHz float stereo (or mono, batch=1); resampling and
  media decoding belong to P1.
- 15 s is the largest tested duration.  Attention is O(T^2), but T=600 is small
  compared with the Conv1d trunk.
