# `rt/` — async Ulysses v1 (host staging, no compute/copy overlap)

> **CLI default (2026-12-28).** `rt` runs the real input path.  The old synthetic
> kernel/performance harness has been removed.  `--encode-phase` and `--pkg-info`
> are standalone modes; an explicit `--real` after `--encode-phase` chains into
> the DiT phase in the same process.

## SGLang H3 modes (quick start)

`rt` consumes the `minimax_h3.request/v1` request subset used by SGLang.  The
SGLang public tasks are `t2va`, `fl2va` and `ref2va`; I2VA and FL2VA are both
`fl2va` keyframe variants (our preprocessor also accepts the legacy task alias
`i2va` and normalizes it to `fl2va`).

| Mode | request `task` | `conditions` |
|---|---|---|
| T2VA | `t2va` | no conditions (`[]`) |
| I2VA | `fl2va` | one keyframe image: `{"type":"image","uri":"first.png","role":"keyframe","frame_index":0}` |
| FL2VA | `fl2va` | keyframe image(s): `frame_index` `0`, `-1` or first+last `0`/`-1` |
| Ref2VA | `ref2va` | at least one `role:"reference"` image/video/video_audio/audio; keyframes may be added, but keyframe-only requests must use `fl2va` |

A minimal request (T2VA) is:

```json
{
  "schema": "minimax_h3.request/v1",
  "task": "t2va",
  "prompt": "A short description of the video and its soundtrack.",
  "conditions": [],
  "target": {
    "short_edge": 768,
    "aspect_ratio": "16:9",
    "duration_seconds": 5.0
  },
  "seed": 0,
  "num_inference_steps": 49,
  "flow_shift": 12.0,
  "audio_flow_shift": 3.0
}
```

For I2VA/FL2VA use `"task": "fl2va"` and the keyframe conditions from the
table.  For Ref2VA use `"task": "ref2va"` and reference conditions, for example
`[{"type":"video","uri":"reference.mp4","role":"reference"}]`.  Relative URIs
resolve against the request file; URLs are rejected.  With
`target.aspect_ratio: "auto"`, `fl2va` derives the canvas from the first
keyframe, while `t2va`/`ref2va` resolve to the policy default `16:9`.  See
[MEDIA_PACK.md](MEDIA_PACK.md) for the complete condition/target subset.

All four modes then use the same three stages:

```bash
# from the repository root: raw media -> media pack
python3 rt/tools/h3_preprocess.py --request request.json --out media_pack

# prompt/vision/reference audio/video -> input pack (encode phase only)
rt/build/rt --encode-phase --cards 4 --media-pack media_pack --encode-out input_pack \
    --qwen-pkg out/qwen3vl_w.cinfba \
    --text-encoder /mnt/dache/models/MiniMax-H3/text_encoder \
    --vae /mnt/dache/models/MiniMax-H3/vae \
    --audio-vae /mnt/dache/models/MiniMax-H3/audio_vae

# DiT + VAE decode.  T2VA/I2VA/FL2VA use the fl2va transformer:
rt/build/rt --case input_pack \
    --model /mnt/dache/models/MiniMax-H3/transformer --model-variant fl2va \
    --resident 50 --blocks 50 --rollout --vae-decode --real-out out/my_run
```

Ref2VA uses the reference-specialist weights instead
(`--model /mnt/dache/models/MiniMax-H3/transformer_ref --model-variant ref2va`).
`--weight-pkg`/`--adaln-pkg`/`--vae-image` are optional speedups and their
task/schedule-specific defaults are shown in the wrappers
`run_t2va_sglang.sh` and `run_ref2va_lineart.sh`; for a custom schedule omit
`--adaln-pkg` or generate a matching one.  To run encode and DiT in one process,
append `--real` plus the DiT flags to the encode command.  Input-pack sizes,
schedule steps and rollout settings are stored in the pack, so `--nsteps`/`--step`
can normally be left to the pack.

## Build

```bash
# oneDNN with the Level Zero runtime + the gemmstone kernel-override hook
cmake -S ../oneDNN -B ../build/onednn-ze -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DDNNL_GPU_RUNTIME=ZE -DDNNL_GPU_VENDOR=INTEL \
      -DONEDNN_BUILD_GRAPH=OFF -DONEDNN_DEV_MODE=ON \
      -DDNNL_BUILD_TESTS=OFF -DDNNL_BUILD_EXAMPLES=OFF
ninja -C ../build/onednn-ze dnnl

cd rt
source /opt/intel/oneapi/setvars.sh
make kernels           # ocloc: rt/build/kernels/pack_dg2.bin
make -j               # build/rt, build/pack_test, build/attn_test
```

## Precomputed packages and VAE image

The quickrun's `--weight-pkg`, `--adaln-pkg` and `--vae-image` are optional
caches.  Generate the first two with the provided scripts (they select the
official case/model/schedule and stop after the AdaLN dump):

```bash
# FL2VA/T2VA: out/pkg_t2va_w.cinfba, out/pkg_t2va_a.cinfba, out/pkg_t2va_a49.cinfba
rt/dump_t2va_packages.sh
# Ref2VA: out/pkg_ref2va_w.cinfba, out/pkg_ref2va_a20.cinfba
rt/dump_ref2va_packages.sh
```

The underlying flags are:

```bash
# from rt/
RT_ADALN_DUMP_ONLY=1 ./build/rt ... --dump-weight-pkg <weight> --dump-adaln-pkg <adaln>
```

For a custom case/schedule, for example:

```bash
cd rt
COMMON=(--real --cards 4 \
  --model /mnt/dache/models/MiniMax-H3/transformer --model-variant fl2va \
  --case ../fixtures/h3/case-T2VA-sglang-5s \
  --steps-dir ../fixtures/h3/case-T2VA-sglang-5s/denoise_steps_37_b50 \
  --resident 50 --blocks 50 --step 0)

# first pass: checkpoint -> weight package + a small 2-step AdaLN package
env RT_ADALN_DUMP_ONLY=1 ./build/rt "${COMMON[@]}" --nsteps 2 \
  --dump-weight-pkg ../out/pkg_t2va_w.cinfba \
  --dump-adaln-pkg ../out/pkg_t2va_a.cinfba

# later schedule: reuse the weight package, dump the 49-step AdaLN package
env RT_ADALN_DUMP_ONLY=1 ./build/rt "${COMMON[@]}" --nsteps 49 \
  --weight-pkg ../out/pkg_t2va_w.cinfba \
  --dump-adaln-pkg ../out/pkg_t2va_a49.cinfba
```

Load the results with `--weight-pkg <weight>` and `--adaln-pkg <adaln>`.  An
AdaLN package records its timestep schedule, so it must be regenerated when the
schedule/slot count changes; omit `--adaln-pkg` to compute it on the fly.  A
weight package is tied to the model variant/checkpoint.

`--vae-image` is a different cache and has no separate dump flag: the first
`--vae-decode` run with `--vae-image <path>` builds and saves it from `--vae`
when the file is missing or corrupt, and later runs reuse it.  The T2VA and
Ref2VA run scripts already default to `out/vae_w16.bin`.  Delete the image to
force a rebuild.

> **Real input (2026-12-10).** `rt/` also runs the *real* MiniMax-H3 fl2va ladder
> (S = 61,039 rows) from the checkpoint and the recorded fixtures, in the same
> pure-C++/Level-Zero style — weights streamed as 12-bit cinfba streams, real
> per-row AdaLN tables, packing, both output heads and the Euler scheduler. This
> is now the CLI path (`src/real*`); the former synthetic harness was removed on
> 2026-12-28. Usage, the S=61039 padding
> trick (K=V=0 pad rows + an exact denominator correction in `attn_combine`), the
> stage-by-stage verification and the four bugs found during real-input bring-up
> are in [`REAL_INPUT.md`](REAL_INPUT.md).

> **SGLang T2VA 5 s, P=4 (2026-12-16).** `--real` now also runs a T2VA sample
> (`fixtures/h3/case-T2VA-sglang-5s`): the SGLang MiniMax-H3 cookbook request with
> `num_inference_steps=49` (49 updates over 50 sigma points), seed 1101, shifts 12/3,
> 124 frames / 37 video latents and 207 audio latents. Two additions made it
> runnable: `--rollout` feeds `x_out_k` back as `x_in_{k+1}` (a new sample needs
> only `x_in_0`), and the M5 VAE decode now takes a runtime latent length. On
> 4xA750 the 49 steps + decode took **1146.3 s** (prelude 80.6 + AdaLN 23.8 +
> steps 1000.0 + decode 34.8) and produced a 1344x768 / 24 fps / 124-frame MP4
> with a 32 kHz stereo AAC track. The case, timings, validation and the reference
> generator's block-43 caveat are in [`REAL_INPUT.md`](REAL_INPUT.md), "SGLang
> T2VA cookbook case".

> **AdaLN cache (2026-12-17, `TODO_12`; default changed 2026-12-18).** The
> precomputed per-timestep AdaLN projection is stored as **bf16 pre-fold**
> (T2VA's 97 slots 0.87 GiB / 938,649,600 B, down from 1.75 GiB f32; I2VA 98
> slots 0.88 GiB). By default the runtime then encodes it as cinfba-12 linear
> records (about 0.66 GiB) and uses the GPU decode-to-table path (next note);
> `RT_ADALN_GPU_DECODE=0` disables both and keeps the bf16 cache for the host
> f32-table path. The p=1/4 norm weights are folded in `real_adaln_assemble`
> (host) or `adaln_decode_layer` (GPU), so all 49-step outputs stay bitwise
> identical. The offline probe and exact numbers are in
> [`../research/adaln_cinfba/`](../research/adaln_cinfba/) and `TODO_12`.

> **AdaLN GPU decode (`TODO_13`, 2026-12-18).** A per-token cinfba-decode kernel
> fused into `rms_ada_rows`/`res_gate_rows` is feasible and bitwise (keep the
> original sum-pass order), but it is slower than plain vectorized f32-table
> kernels: at 9472x5376 the gate is 1.080 ms vs 0.742 ms per call. The runtime
> now **defaults to host encode + GPU decode** (`RT_ADALN_GPU_DECODE=1`; set
> `RT_ADALN_GPU_DECODE=0` to disable): host gathers the active cinfba rows once per
> step, the GPU decodes each layer into the f32 table (`adaln_decode_layer`), and
> the vectorized f32 norm/gate kernels are used. The 2-step default and the full
> 49-step GPU-encode+GPU-decode run are bitwise; the default host-encode+GPU-decode
> path was validated by the 2-step and the 97-slot host encoder, not by a second
> full 49-step run; `ada` 0.57-0.61 -> 0.04 ms/layer, package upload ~4 ms/step. The
> full 49-step GPU-encode+GPU-decode run sums 1016.9 s vs 1022.4 s for the cinfba baseline
> (that baseline predates this binary and used `RT_TRACE=1`; the 2-step per-op
> A/B is the clean comparison), max RSS 59.43 vs 59.61 GiB. `RT_ADALN_GPU_ENCODE=1`
> is experimental: the GPU bit-packing kernel is 0.01 s, but the 704 MB rec
> zero-init and per-layer bf16 upload/rec download make it currently slower than
> the host encoder (outer 1.2 s vs 1.0 s). Details/logs in
> [`../research/adaln_gpu_decode/`](../research/adaln_gpu_decode/) and `TODO_13`.

> **Precomputed cinfba packages (`TODO_14`, 2026-12-18).** `--weight-pkg <path>`
> and `--adaln-pkg <path>` load a precomputed cinfba weight reservoir and/or
> cinfba-12 AdaLN cache; without them the runtime computes on the fly. A supplied
> weight package is mmap-backed read-only and skips the exponent scan + reservoir
> encode; a supplied AdaLN package skips the AdaLN precompute/compression. Both
> validate checkpoint metadata signature, geometry and H; the AdaLN package also
> stores and validates its timestep schedule. `--dump-weight-pkg` and
> `--dump-adaln-pkg` write packages (`RT_ADALN_DUMP_ONLY=1` exits after the AdaLN
> phase). T2VA 2-step: both packages 80.1 s vs 118.8 s on-the-fly (3-slot
> package, cold file pages; 64.0 s with the 97-slot package and warm pages),
> outputs bitwise; 2-step with the 97-slot AdaLN package (674 MiB) matches the
> full 49-step baseline's steps 0/1. Weight package 26.92 GiB. Details in
> [`TODO_14_precomputed_cinfba_packages.md`](TODO_14_precomputed_cinfba_packages.md)
> and [`../research/precomputed_packages/`](../research/precomputed_packages/).

> **Package generation tags (`TODO_19`, 2026-12-25).** Package format v2 adds an
> explicit checkpoint variant, composition (`base`/`lora_merged`/`weight_mixed`),
> a shared `model_tag` (weight state) and per-package `generation_tag` (kind,
> format, geometry/schedule), plus a sidecar `<pkg>.manifest.json`. v2 loaders
> reject a wrong variant/composition and verify weight/AdaLN pairs share a model
> tag; the v1 package format is retired and v1 files are rejected. The variant is
> resolved from `--model-variant`, `h3_variant.json`, or the parent
> `model_index.json`; `--pkg-info` prints identity without loading a checkpoint.
> `RT_PKG_DIGEST=1` records a payload SHA-256; `RT_VERIFY_PKG_DIGEST=1` verifies
> it on load. Ref2VA packages: `out/pkg_ref2va_w.cinfba` +
> `out/pkg_ref2va_a20.cinfba` (generated by `dump_ref2va_packages.sh`);
> `run_ref2va_lineart.sh` uses them when present. FL2VA active packages
> (`out/pkg_t2va_w.cinfba`, `pkg_t2va_a.cinfba`, `pkg_t2va_a49.cinfba`) are
> regenerated as v2 by `dump_t2va_packages.sh`.
> Ref2VA 50-block/1-step with both packages: **38.6 s** after the 2026-12-25
> 04:07 card3 link recovery (root port back to x16 Gen3; copy_bench ~10 GB/s;
> T2VA 1-step 19.2 s). The earlier 140.1 s was limited by card3's PCIe x1 link
> (the other cards wait ~1.1 s/layer at the A2A barrier); dropping card3
> (`--cards 3`) gave 52.2 s. See
> [`RESEARCH_a2a_wait.md`](RESEARCH_a2a_wait.md). The LoRA/mix recipe design is in
> [`TODO_19_package_generation_tags.md`](TODO_19_package_generation_tags.md).
> Diagnostics: `RT_CARD_STATS=1` prints per-card phase averages; `build/copy_bench`
> measures per-card pinned H2D/D2H bandwidth. The full Ref2VA 20-step sample is
> now complete: **823.7 s** (prelude + 20 steps + VAE/audio decode), 90 frames /
> 3.75 s audio; see [out/ref2va_lineart/README.md](../out/ref2va_lineart/README.md)
> and [ref2va_lineart_full20.mp4](../out/ref2va_lineart/ref2va_lineart_full20.mp4).

> **Native self-contained inputs (`TODO_20`, 2026-12-25 decision).** Next goal:
> put prompt + reference image/video/audio computation into the native C++/`rt`
> executable, default precision BF16, multi-reference/audio and target 4-15s.
> P0 is the missing operators + model parallelism. Current pieces: T2VA text and
> I2VA image conditioning stream on XPU (BF16); Ref2VA video conditioning uses
> the CUDA 4070 Ti Super (NF4) and diffusers VAE/layout/schedule. Memory:
> Qwen3-VL is ~48 GiB BF16 / **36.64 GiB cinfba v4** (including the compressed
> token embedding), still larger than 4xA750's
> ~30 GiB, so host/disk layer streaming is required; text package 35.98 GiB +
> DiT 26.92 GiB also exceeds 62 GiB host RAM, so model phases must unload/remap.
> A/B budgets and the capacity report are in
> [`RESEARCH_native_encoder_budgets.md`](RESEARCH_native_encoder_budgets.md).
> **v1: A+tDP = text A (Ulysses) + vision temporal DP (tDP), P=2-8; text weights/
> embedding replicated, token sequence split + merged via host QKV/O A2A, no text
> all-reduce; vision has no TP, holds the full tower per card, splits at
> temporal-patch planes (attention is per `h*w` segment, not across t), has no
> vision all-reduce/A2A/KV exchange, and only does a final feature gather. VAE
> encoders v1 all FP32, video decoder stays f16 (decoder unchanged), video encoder
> uses oneDNN 3D convolution directly (no TF32). GQA operator verified (P=2-8,
> partial/full groups, causal, 4xA750 bit-identical); it is now wired into the
> native text tower. **Decision: all workloads use A+tDP; the text A and vision
> tDP towers are implemented (2026-12-25); the native VAE encoders (2026-12-27)
> and P0-4 encode phase are now in `rt`, with `--encode-phase --real` handing
> off to the DiT/Ulysses phase in the same process (fixed-tensor validation in
> [`PHASE_ENCODE.md`](PHASE_ENCODE.md)). The raw-request front-end remains P1;
> text B and vision B are historical/comparison only.**
> **Native Qwen3-VL towers (2026-12-25/26):** `src/qwen3vl_*` + `kernels/qwen.cl`
> implement the 27-layer vision tower (tDP) and the 50-layer language tower
> (text A); the GEMM weights now come from a cinfba scheme-B 12-bit **escape**
> package (format v4, `out/qwen3vl_w.cinfba`, 36.64 GiB, 45.00M escapes /
> 0.671 GiB sidecar, 12.2237 bpw; the token embedding is now cinfba too;
> biases/norms/pos stay BF16).
> Escape is lossless: the text tower now matches the BF16-weight tower
> (T2VA 0.41%, I2VA 0.90%, Ref2VA 2.54%, all tight; the previous clamp package
> was 0.50%/15.98%/5.85%).  Vision image pooler varies 5.15-5.93% across
> processes (ordered list + LayerNorm input barrier + gemm_bf16 output barriers 5.457% both processes; within-process repeat bit-exact; BF16 5.3% inside),
> 5.35% synthetic video, 5.16% 15s synthetic, 10.45% actual Ref2VA (BF16
> 5.4%/5.4%/10.3%).  The first differing operator across processes is the
> vision LayerNorm: a stale-cache read of its x input after the patch GEMM and
> in-place pos add.  The regular command lists also needed
> `ZE_COMMAND_LIST_FLAG_IN_ORDER`, and the oneDNN GEMM outputs needed range
> barriers before/after the custom `k_bias`; with those the image is
> bit-identical across processes (5.457%).  The multi-task video repeat still
> differs.  The escape GEMM weights are exact (native qkv real dims match
> the old expanded BF16 qkv with 0 worddiff); the only plain-auto worddiff is
> the vision fc2 shape's gemmstone-vs-JIT-Xe implementation (46/54 words), but
> switching the fc2 to plain BF16 left the image unchanged.  The 5.3 vs 5.46
> difference is the vision LayerNorm stale-cache input read plus the more accurate `rope72` kernel.  The
> end-to-end metric is chaotic (image P=4 59-77%, P=1 46-70%, Ref2VA 56-62%;
> BF16-weight path 36-41%/21.8%/45-57%; HF SDPA→eager vision baseline 37-39%)
> because the massive activations amplify the LayerNorm-cache/rope/run-state
> difference; the tower tests are the precision checks.  See
> [`QWEN3VL.md`](QWEN3VL.md) for the table, escape builder, commands and open
> issues (vision LayerNorm/GEMM-output cache, end-to-end chaos, P=1→P=4 module
> reload, embedding/phase manager).
> **Step-1 vision attention measured (2026-12-25):** S=4032, 16 heads, D72 padded to
> D128: 16 heads ~2.3 ms/layer, 96 head-segments ~12.6 ms/layer; effective 32-36
> TF/s/card (padded 57-63). Replacing only attention gives provisional tDP W1/W2
> 2.87/12.16 s; text allreduce is still the W2 dominant term. See
> `RESEARCH_vision_temporal_dp.md` §5.4.
> **Step-1 collectives measured (2026-12-25):** vision gather W1/W2 22.7/131.6 ms;
> text allreduce host-sum AVX2 NT 1.64/8.46 s for 100 calls (scalar 1.71/8.81;
> copy-only 0.91/5.13 s). AVX2 regular stores give no gain; AVX2 + non-temporal
> stores cut host sum from ~27 to ~23.5 ms, still memory-bound. The host path is
> additive (no D2H/H2D overlap), and ~16 threads is enough. Old 0.70/4.10 s models
> are low by ~2.1-2.4x. Provisional tDP W1/W2 3.81/16.55 s; text A A2A measured
> 225/1,182 ms (text+vision 352/1,921 ms), so A W1/W2 ~5.55/12.93 s. **A+tDP
> is better: W1/W2 ~5.45/12.32 s (A is dominated; vision gather replaces vision
> A2A). Final decision: all workloads A+tDP** (W1 tDP is faster but not chosen).
> See `RESEARCH_vision_temporal_dp.md` §5.5/§5.7.
> 15s T2VA target alone now measured at 26.69 GiB / 90.5 s per step; **v1 does
> not support 15s target + 15s reference**; future TODO adds cards and
> latent-resident cinfba. Multi-ref/audio runtime layout is P1; FFmpeg is invoked
> by a preprocessing script, not linked. See
> [`RESEARCH_native_input_encoders.md`](RESEARCH_native_input_encoders.md),
> [`RESEARCH_vision_temporal_dp.md`](RESEARCH_vision_temporal_dp.md),
> [`SPEC_gqa_attention.md`](SPEC_gqa_attention.md),
> [`GQA_ATTN.md`](GQA_ATTN.md),
> [`TODO_20_self_contained_inputs.md`](TODO_20_self_contained_inputs.md) §11/§12.

> **Native video VAE encoder (`TODO_20` P0-3, 2026-12-27).** `src/vae_encode.*`
> + `kernels/vae_enc.cl` implement the released causal 3D CNN **video** encoder
> (`encoder.*` + `quant_conv.*`) in **FP32**: oneDNN direct 3D convolution,
> reflected spatial padding, per-frame GroupNorm+SiLU, ResnetBlock3d/Downsample3d,
> the official `clip_length=17` / `token_drop=3` temporal chunks, the 256/64
> spatial tiling + `_stitch_tiles` blend, posterior sample(seed=42) -> fp16 ->
> latent normalization.  The independent `(clip,tile)` units run over 4 cards;
> outputs for P=1 and P=4 are bitwise identical (keyframe and 22-frame checks).
> The fixed-tensor entry is `build/vae_encoder_test`; `test/vae_encoder_refs.sh`
> runs the checked-in keyframe/video22/video90 fixtures.  Against the FP32 CPU
> diffusers reference the keyframe matches at latent rel 1.85e-5 (moments
> 5.61e-7); the CUDA FP32 reference itself differs from CPU by 6.74e-3, and the
> native output is within that spread.  The full 90x768x1344 Ref2VA reference
> runs on 4 cards in ~54 s encode (168 units; ~7.38 GiB/card observed) and
> matches the stored CUDA reference latent at rel 5.24e-3.  `rt` phase
> integration remains open; details and tolerance discussion are in
> [`VAE_ENCODER.md`](VAE_ENCODER.md).  The audio encoder is now implemented as
> well (see the next note).

> **Native audio VAE encoder (`TODO_20` P0-3, 2026-12-27).** `src/audio_encode.*`
> + `kernels/audio.cl` implement the released FP32 DAC-lineage Conv1d trunk
> (weight_norm folding, Snake1d, dilation 1/3/9 residual units, stride
> 2/4/4/5/5 downsample), the causal-attention + GeGLU `pre_block` (host FP32) and
> `mean_proj`, with the model's right-pad-to-800 / stereo batch semantics.  The
> fixed-tensor entry is `build/audio_encoder_test`; `test/audio_encoder_refs.sh`
> runs the 3.75 s example soundtrack and a 15 s repeated case against CPU and
> CUDA diffusers references.  Native matches the CPU-FP32 reference at mean rel
> 2.0e-6 (example1) / 3.85e-6 (15 s); the CUDA reference itself differs from CPU
> by 1.56e-3 / 2.24e-3 for those waveforms.  One A750 is used for the Conv1d trunk;
> `pre_block` runs on the host.  The 15 s case encodes in ~5.8 s (~4.3 s Conv1d,
> ~0.54 s pre_block).  Media decode/resample and `rt` phase integration remain
> open.  Details are in [`AUDIO_ENCODER.md`](AUDIO_ENCODER.md).

> **Cache warm + step0 host warm (`TODO_16`, 2026-12-19).** Cache warm now
> streams through the existing pinned fetch ring (host memcpy + async copy-queue
> H2D), and a mapped `--weight-pkg` is page-cache/PTE-warmed from a background
> thread before cache warm so step0 does not read cold file pages. The prelude
> also builds every step GEMM primitive up front (oneDNN JIT). T2VA P=4 2-step
> with warm package pages: prelude 8.3 s, per-card cache warm ~1.2 s, step0 =
> step1 = 19.2 s, total 47.6 s (was 135.4 s cold / ~64 s warm with the old
> pageable warm path), outputs bitwise. With the rewritten package (fresh
> extents), cold P=3 1-step has host package warm 10.8 s for 26.92 GiB (~2.5
> GiB/s), prelude 15.5 s and step0 24.1 s. `run_t2va_sglang.sh` now enables the
> precomputed weight/AdaLN packages by default (set `WEIGHT_PKG=` / `ADALN_PKG=`
> to disable either); `RT_NO_PKG_WARM=1` keeps the old step0-cold behavior and
> `RT_NO_WARM_PIN=1` restores pageable cache warm. Details and logs in
> [`TODO_16_cache_warm_parallel.md`](TODO_16_cache_warm_parallel.md).

> **Community H3 LoRA (2026-12-21, `TODO_17`).** `--real` now accepts one
> safetensors adapter via `--lora <path[:strength]>` and applies it as a runtime
> side branch, without merging into the base checkpoint: block/refiner
> QKV/out/fc1/fc2 add `strength * (alpha / rank) * B @ (A @ x)` to the base
> GEMM output, and `BlockAdaLN`/`FinalAdaLN` deltas are computed on the host for
> the run's timesteps and added in pre-fold / pre-bias space. The base
> `--adaln-pkg` remains base-only; v1 does not write a per-LoRA AdaLN package.
> The host parser detects `H3_NATIVE`, `MUSUBI_KOHYA`, `DIFFSYNTH_PEFT`
> (per-head QKV + fc1 swap) and `DIFFUSERS_PEFT` (split `to_q/k/v`) from the key
> envelope, applies the canonical row transforms, reads per-module or metadata
> alpha, and prints the plan with `--lora-inspect`. Auto compute preserves F32
> factors, otherwise BF16. `run_t2va_sglang.sh` accepts `LORA=/path` plus the
> optional `LORA_STRENGTH`, `LORA_QKV_LAYOUT` and `LORA_COMPUTE` overrides.
>
> v1 is one adapter and supports block/refiner QKV/out/fc1/fc2 plus
> `BlockAdaLN`/`FinalAdaLN`. Standalone patch/context/time/head targets are
> rejected rather than silently ignored; `--lora-delta-dtype bf16` and the
> canonical manifest are not implemented yet. `--lora-qkv-layout` is a
> declaration, not an override: it must match the envelope's unique inference
> (or the envelope must be ambiguous); a conflict errors. The provided
> `minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` is H3_NATIVE
> (624 keys, 208 modules, rank 128 with a fused rank-384 block-diagonal QKV,
> 1.865 GiB host factors, 35.9 MiB max slot). `strength=0` is bitwise identical
> to base. Four synthetic dialects representing the same rank-1 LoRA produce
> bitwise-identical `x_out`; the T1 full 50-block strength-1 step took 32.8 s
> (step 21.6 s; LoRA layer 359.7 ms/layer vs the base 49-step reference
> 321.5 ms/layer, +12 %; the block-diagonal fused QKV is currently kept as one
> rank-384 group). The host cinfba AdaLN decode used by
> `RT_ADALN_GPU_DECODE=0` was fixed for a strict-aliasing UB (the generated
> bf16 words are now read through `memcpy`), which had shown up as
> optimization-dependent NaNs in the host assembly path.
> Details and the P1/P2 list are in [`TODO_17_h3_lora.md`](TODO_17_h3_lora.md).

> **VAE decode (2026-12-12).** The last Python stage — the visual VAE's 36-layer ViT decoder
> and the audio VAE — now runs in `rt/`: fp16 GEMMs on resident weights, a 36-block driver,
> and the denoiser's attention kernel reused with the 64-dim heads zero-padded to 128
> (measured 0.87 ms/block). Plan, measurements and the revised geometry are in
> [`RESEARCH_vae_decode.md`](RESEARCH_vae_decode.md); the D64 attention mode
> (stage A; [`TODO_09_attn_d64.md`](TODO_09_attn_d64.md)) is now **the default**
> (`VAE_ATTN=d128` restores the padded path; its output is byte-identical); stage B
> (native D64 layout) is not worth doing; the denoiser's attention O rounding is now RNE too
> ([`TODO_10_attn_rne_denoiser.md`](TODO_10_attn_rne_denoiser.md)): `split_combine` and both
> combine kernels no longer take an `rne` flag, and the RNE 49-step ladder is
> `fixtures/h3/case-I2VA/rt_ladder49_p3_rne`.
> **The whole VAE decode runs in `rt` now** (2026-12-12). Video: 28 tiles x 11 clips is the
> 768×1344 instance; the driver now derives the reference `_split_tiles(axis, 256, 64)`
> plan from any target latent (each axis ≥256 px). Temporal blend on
> the card, the reference's spatial stitch on the host — **21.9-22.0 s** on 3 cards (pass-level
> scheduling, 2 clips per block pass, D64 attention, pad kernels writing the attention planes
> directly) for 79.95 dB vs the fp32 reference (98.70 % of 8-bit pixels identical; two runs of the
> same binary are byte-identical). Audio: the BigVGAN decoder (`dec_in_proj` -> 7
> upsamplers -> 21 AMPBlocks -> alias-free SnakeBeta -> `conv_post`), all f32, **2.5-2.8 s**
> end-to-end including the one-time runner init, for **119.72 dB** SNR vs the fp32 reference.
> The audio stage and alias-free buffers are sized from the target latent count (the 320-latent /
> 8 s case is the default; 405- and 603-latent target audio were also verified). Run
> `build/vae_m4_test <vae_dir> <x_out_48.npy> <out_dir> 3 ../out/vae_ref` (set `VAE_AUDIO_DIR`,
> `VAE_AUDIO_LATENTS`, `VAE_AUDIO_REF` to decode/compare audio); plan and numbers in
> [`RESEARCH_vae_decode.md`](RESEARCH_vae_decode.md) §17-§18 and
> [`TODO_11_m4_remaining.md`](TODO_11_m4_remaining.md) §4. The fp32 reference was rebuilt and
> the acceptance re-run on 2026-12-14 (decode 21.9-22.0 s after the §4 close-out, float 79.95 dB,
> 98.70 % identical); the former run-to-run difference was the missing
> `ZE_COMMAND_QUEUE_FLAG_IN_ORDER` (RESEARCH §16.10). **M5 is wired in**: `--real ...
> --vae-decode` runs the denoise steps, frees the denoise device/host state, then decodes the
> last `x_out_<step>` and writes `<real-out>/decode_<step>/{pixels_rt.npy,pixels_rt_fp32.npy,audio_rt.npy}`;
> `rt/tools/mux_mp4.py` muxes them with ffmpeg. See [`REAL_INPUT.md`](REAL_INPUT.md), "M5:
> decode the last denoise step in the same process".
>
> **VAE weight image cache (2026-12-20).** `--vae-image PATH` (the T2VA run script defaults
> to `out/vae_w16.bin`, `vae_m4_test` uses `VAE_IMAGE=`) loads a precomputed 4.85 GB
> f16/f32 image instead of reading and transposing the 9.7 GB safetensors on every run;
> a missing/corrupt image is rebuilt from the checkpoint and saved (delete it if `--vae`
> points at a different checkpoint). `RT_VAE_CHECKSUM=1` verifies the image payload hash
> on load. The decode host buffers (`tile/out/stitch`) are
> now uninitialised allocations (written before read), so the hidden zero-fill is gone.
> T2VA 5 s / 4 cards, same output: M5 video **32.5 → 20.2 s** (build 14.6 → 4.9, hidden prep
> 2.9 → 0.3), audio 2.8 → 2.6. Details and the 192-frame I2VA comparison are in
> [`PERF_vae_time.md`](PERF_vae_time.md) §6.

> **A2A cinfba compression (QKV-only prototype, 2026-12-15; default-on 2026-12-16).** The
> QKV-only prototype is integrated and **enabled by default**; disable it with
> `--no-qkv-cinfba` or `RT_QKV_CINFBA=0`. It uses the
> static 50×3 per-layer/per-tensor H table, 12 B payload records + 16 B bit-exact escape
> sidecars, and falls back to raw if the sidecar capacity would overflow. Real 49-step
> histograms still show the table drops record escapes from 1.52 % (fixed H=59) to 0.255 %.
> Measured: real step 0 layer 899.2 → 874.8 ms (−24.4 ms, −2.71 %), QKV d2h+h2d
> 116.7 → 92.0 ms, all outputs bitwise identical; synthetic cached-weight 3×1 A/B
> 353.0 → 340.3 ms (−3.6 %). O is not compressed. Findings, implementation and logs are in
> [`RESEARCH_a2a_cinfba.md`](RESEARCH_a2a_cinfba.md) §10 and
> [`../out/a2a_cinfba/qkv_only_proto/`](../out/a2a_cinfba/qkv_only_proto/); the 49-step
> histograms and H table remain in [`../research/a2a_cinfba/real_hist/`](../research/a2a_cinfba/real_hist/).

Implementation of `DESIGN_ulysses_timing_v4_async.md`: the per-card asynchronous
Ulysses pipeline with **host-staged** all-to-all and **no compute/copy overlap on
a card**.  Everything is C++ + Level Zero; there is no torch, no Python in the
launch path.

* **Weights**: resident in host DRAM as cinfba scheme-B 12-bit streams
  (1.5 B/value), one stream per tensor.  Each card keeps a static cache of a
  fixed prefix of every tensor of every resident layer, and fetches the rest
  from host memory once per layer (host staging for weights).
* **A2A**: the sender packs the destination's Q/K/V attention-plane slices on
  its own GPU, D2H's them into a pinned staging buffer, the receiver H2D's them
  straight into its attention planes.  The O direction goes back the same way.
* **Attention**: the production H3 kernel (`cheapattention-intel-xe_hpg/prod`,
  native nGEN zebin) loaded with `zeModuleCreate(ZE_MODULE_FORMAT_NATIVE)`.
  Default is **scheme A**: 4 independent `first` partials per head (each over its
  own key range, own checkpoint slot) reduced by the `attn_combine` kernel, so
  no dispatch waits on another; `RT_ATTN_SCHEME=chain` selects the checkpointed
  first/middle/middle/last chain (`--attn-segments 1` = the `whole` kernel).
  Both are **compatibility / A-B paths only** — the measured and default path is
  the split scheme: `whole` is the pre-split reference (~11 ms/layer slower) and
  `chain` is the bit-identical variant used to cross-check the reduce
  (`split(N)` is ~1 bf16 ULP off `whole` because the summation order differs).
* **GQA attention (Qwen3-VL text)**: the `SPEC_gqa_attention.md` v1 core is now a
  separate operator (`src/gqa_attn.*`, `kernels/gqa_pack.cl`, device kernel
  `cheapattention-intel-xe_hpg/release/xe_hpg/out_gqa/gqa_whole_def.bin`); see
  [`GQA_ATTN.md`](GQA_ATTN.md). It is wired into the native Qwen3-VL text tower
  (`src/qwen3vl_text.cpp`) and, through the P0-4 encode phase, into `rt`; it is
  still not a DiT `CardRun` block.
* **GEMM**: the latest cinfba-escape gemmstone kernel
  (`bench_cinfba_escape_qkv_out.sh` token), executed by oneDNN on a **Level Zero
  engine built from the runtime's own driver/device/context/command list**, with
  the runtime's own USM pointers (`dnnl::ze_interop::make_memory`).
* **Schedule**: one host thread per card, one immediate command list for oneDNN
  and one regular command list for the runtime's kernels.  Every op is
  submitted and waited on before the next one starts on that card, so a card
  never computes and copies at the same time; cards run independently and only
  meet at the two A2A rendezvous points.

## Run

The real DiT/VAE path is the only runtime path.  The normal entry points are the
wrappers (for example `run_t2va_sglang.sh` and `run_ref2va_lineart.sh`) or direct
`--case`/input-pack invocations documented in [`REAL_INPUT.md`](REAL_INPUT.md).

```bash
source /opt/intel/oneapi/setvars.sh

# real generation: see the wrappers (packages/VAE/LoRA defaults are in them)
./run_t2va_sglang.sh
./run_ref2va_lineart.sh

# standalone utility/front-end modes
./build/rt --pkg-info ../out/pkg_t2va_a49.cinfba
./build/rt --encode-phase --media-pack media_pack --encode-out out/encode_pack
```

Packages, real models, input packs, VAE/audio decode, LoRA and the noise policy
flags are described in [`REAL_INPUT.md`](REAL_INPUT.md), [`INPUT_PACK.md`](INPUT_PACK.md)
and [`MEDIA_PACK.md`](MEDIA_PACK.md).

## Correctness

* `rt/test/pack_test.cpp` — the three plane packers reproduce
  `prod/packer.py`'s `q_panels`/`k_tiles`/`v_tiles` **bit for bit**.
* `rt/test/attn_test.cpp` + `rt/test/attn_ref.py` — one head through the same
  `Attn` code the runtime uses.  It runs the chosen scheme twice (same process),
  dumps `o` for a cross-process comparison (`ATTN_DUMP=`), checks five query
  blocks (0, 1, 4, middle, last) against `packer.fp64_reference` with
  `prod/verify_real.py`'s band (`2e-3 + 6e-3|v|`, `cos > 0.9999`), and runs the
  `whole` kernel on the same planes for comparison.  At S=4096, 8192 and 32768
  with `--segments 4`: every block passes for the split scheme and for `whole`,
  three separate processes produce the same `o` plane byte for byte, and
  split-vs-whole differs by at most one bf16 ULP (`max|diff|` 1.2e-4 at S=8192,
  6.1e-5 at S=32768).  With `--scheme chain` the segmented result is
  **bit-identical** to `whole` instead (the checkpoint chain is exact fp32).

Level Zero details that cost real debugging time and are now encoded in the
runtime:
* a command list does **not** order a memory copy against a surrounding kernel
  across engines — an explicit `zeCommandListAppendBarrier` is required between
  a copy and a dependent kernel (otherwise the attention/gather read stale
  data);
* **it does not order two kernel dispatches against each other either**, even on
  the same engine.  The 4-segment attention hands an fp32 checkpoint from one
  dispatch to the next, so the segments need a `zeCommandListAppendBarrier`
  between them (`src/attn.cpp`) — without it the next segment reads a
  half-written accumulator.  The real-input path hit
  the same thing in `real_heads()`: the output-head norm (`rms_ada_rows`) and
  the bf16→f32 cast that reads it are two dispatches, and when the norm grid is
  small enough to fit one wave (~640 rows and below) the cast work-groups start
  *with* the norm and convert the previous chunk.  One `dev_barrier` fixed it
  ([`REAL_INPUT.md`](REAL_INPUT.md), "Interlude: the last head chunk",
  `test/head_norm_race.cpp`).  Without the barrier the damage depends on the grid
  size — certain while the producer grid fits in one wave, rare above it — so the
  rule of thumb stays one dependency per command list (`submit_wait`), which is
  what the block path already does everywhere else;
* the immediate command list does **not** capture kernel arguments at append
  time — either use a regular list for batched launches (as here) or barrier
  before changing arguments;
* **the command queue itself must be created with `ZE_COMMAND_QUEUE_FLAG_IN_ORDER`.**
  oneDNN's `stream_impl_t::init_flags()` marks whatever command list it is handed as
  in-order unconditionally (the ZE API cannot query the queue's flag), so its internal
  pack kernel and the GEMM that consumes the packed panel get no event between them.
  Our queue was created with `flags = 0`; the VAE's gate+up GEMM (big enough that oneDNN
  repacks A and B into a scratchpad) then occasionally read a panel that was still
  being written — sparse 4-row bands in `ff1`, and two runs of the same binary differed
  by 1 LSB.  The missing dependency is *inside* oneDNN, after our last append, so no
  barrier of ours can fix it: one flag does (`src/l0.cpp`).  Isolated end-to-end in
  [`RESEARCH_vae_decode.md`](RESEARCH_vae_decode.md) §16.10; full evidence chain in
  [`SUSPECT_vae_ffn_staleness.md`](SUSPECT_vae_ffn_staleness.md).

## Layout

```
rt/
  src/rt.h, rt.cpp        config, shapes, timing, logging
  src/l0.{h,cpp}          Level Zero: devices, contexts, lists, USM, kernels
  src/gemm.{h,cpp}        cinfba scheme-B matmul on oneDNN's ZE engine
  src/attn.{h,cpp}        production attention zebin dispatch
  src/gqa_attn.{h,cpp}    Qwen3-VL text GQA operator (SPEC_gqa_attention.md v1)
  src/qwen3vl_common.{h,cpp}  Qwen3-VL checkpoint access, geometry, rope, embedding gather, cinfba escape
  src/qwen3vl_pkg.{h,cpp}     Qwen3-VL cinfba escape package (v4 table/sidecar + embedding, mmap loader + builder)
  src/qwen3vl_vision.{h,cpp}  native 27-layer Qwen3-VL vision tower (cinfba-escape GEMMs, native qkv + rope72, tDP)
  src/qwen3vl_text.{h,cpp}    native 50-layer Qwen3-VL language tower (cinfba-escape GEMMs, text A)
  src/phase_encode.{h,cpp}    P0-4 native Qwen3-VL + VAE encode phase in `rt`
  run_encode_phase.sh         wrapper for the encode phase (append `--real ...` to hand off)
  src/weights.{h,cpp}     cinfba weight cache layout and pinned staging
  src/card.{h,cpp}        per-card buffers, A2A layout, the layer pipeline
  src/main.cpp            CLI and mode dispatch
  kernels/pack.cl         f32->bf16, silu-mul (both 8-wide), unshard, pack_q/k/v,
                          attn_combine, usm_copy (the TX/RX probe's shader copy)
  kernels/gqa_pack.cl     GQA head-major Q/K/V -> H3 planes and O unpack
  kernels/qwen.cl         Qwen3-VL BF16 norms/GELU/SwiGLU/rope/rope72/bias/transposes/pack
  test/gqa_attn_test.cpp  runtime GQA operator: maps P=1..8, full/partial groups, padding
  test/qwen_ops_test.cpp  Qwen3-VL per-token kernels vs CPU references
  test/qwen3vl_vision_test.cpp  native vision tower vs HF BF16 (image/video/Ref2VA)
  test/qwen3vl_text_test.cpp    native language tower vs HF BF16 (T2VA/I2VA/Ref2VA)
  test/qwen3vl_encoder_test.cpp native vision -> text end-to-end
  test/phase_encode_compare.py  compare two encode-phase output directories
  test/qwen3vl_cinfba_test.cpp  11 Qwen GEMM shapes inside+escape vs plain BF16
  test/qwen_gemm_det.cpp  historical plain BF16 GEMM determinism (pre-cinfba)
  tools/qwen3vl_pkg.cpp       builds the escape package out/qwen3vl_w.cinfba + manifest
  tools/qwen3vl_ref.py        HF BF16 reference generator (image/video/text)
  tools/qwen3vl_ref2va_ref.py actual Ref2VA LineartAnime BF16 reference
  test/pack_ref.py        packer.py reference for pack_test
  test/attn_ref.py        fp64 attention reference for attn_test
  test/attn_test.cpp      one head through L0: determinism, fp64 band, seg vs whole
  test/vision_attn_ref.py D72->D128 padded vision planes + fp64 reference
  test/vision_attn_bench.cpp  vision attention layer microbench (S=4032, 16 heads)
  test/vision_gather_bench.cpp host-staged vision feature all-gather microbench
  test/allreduce_bench.cpp    host-sum text all-reduce microbench
  test/text_a2a_bench.cpp    host-staged text Ulysses/A2A microbench
  test/attn_ck_test.cpp   one segment with an explicit checkpoint in/out (the
                          stage-by-stage replay used to localise the bug)
  test/txrx_test.cpp      can d2h and h2d overlap?  queue / engine / chunk / card
                          sweep; the measurement behind TODO_03
  test/pin_copy_test.cpp  CPU fill rate of a pinned buffer (the ring producer)
  test/h3_ops_test.cpp    rms_ada / res_gate against a CPU reference, bit for bit
  test/ck_chain.sh        replays the 4-segment chain stage by stage
```
