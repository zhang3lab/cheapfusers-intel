# Qwen3-VL native text and vision towers (TODO_20 P0-1/P0-2)

> 2026-12-25 (2026-12-26: vision GEMM bias epilogue, §5.1).  Native C++/Level Zero
> BF16 towers in `rt/`, using the existing
> H3 attention/KV and GQA operators.  The model is MiniMax H3's Qwen3-VL-32B
> conditioner truncated to **50 language layers**, with the **pre-final-norm**
> residual stream as the conditioning output.  No tokenizer, media front-end,
> VAE encoders or DiT phase manager are part of this step; the P0-4 encode phase
> now invokes these towers (see [`PHASE_ENCODE.md`](PHASE_ENCODE.md)).

## 1. Scope and decisions

- **Vision tower**: full 27-layer tower per card; GEMM weights are cinfba 12-bit
  escape streams from the package, activations are BF16.
  The only parallelism is temporal-patch-plane DP (tDP): every `grid_thw` t
  plane is an independent `h*w` attention segment, so one task per plane is
  lossless.  A card runs its assigned tasks sequentially; the final pooler and
  three deepstack streams are written into host buffers at t-order offsets.
- **Text tower**: 50 language layers; GEMM weights and the token-embedding table
  are cinfba 12-bit escape streams, while activations and the gathered BF16 rows
  are BF16.  Text A (Ulysses) for P=1..8: weights/embeddings replicated, token
  sequence split, host-staged QKV/O A2A,
  full-sequence GQA attention for the card's local Q heads/KV groups, no text
  all-reduce.  Output is gathered once to the host.
- **Deepstack**: vision blocks 8/16/24 produce three features; language layers
  **0/1/2** inject them (the historical XPU I2VA fixture note about 8/16/24 is
  not used).
- **Weight format**: every tower GEMM and the token-embedding row decoder read
  cinfba scheme-B **escape** streams from the v4 Qwen package (section 5); the
  escape sidecar is lossless.  BF16 checkpoint weights remain only for biases,
  norms and the position table.
- **No final norm / lm_head**: references are `hidden_states[50]` from a
  50-layer stack.  HF's `capture_outputs` ties `hidden_states[-1]` to the
  post-final-norm `last_hidden_state` by default; the reference generator
  passes `tie_last_hidden_states=False` to get the raw H3 stream.
- **P=1..8 code paths**, hardware-verified on the 4-card host for P=1,2,3,4.
  P=5..8 use the same map/A2A code but were not run on hardware.

## 2. Files

| file | role |
|---|---|
| `src/qwen3vl_common.{h,cpp}` | checkpoint index/safetensors access, cinfba encode/escape, model signature, vision task geometry, learned position interpolation, 2D vision RoPE, 3D text mRoPE, token→embedding gather |
| `src/qwen3vl_vision.{h,cpp}` | 27-layer vision tower, native qkv + rope72, t-plane scheduler, patch/position/MLP/merger, H3 attention wiring, deepstack extraction, final gather |
| `src/qwen3vl_text.{h,cpp}` | 50-layer language tower, text-A A2A, GQA wiring, mRoPE/SwiGLU/deepstack injection, final gather |
| `src/qwen3vl_pkg.{h,cpp}` | cinfba escape weight package (v4 table/sidecar, embedding rows), mmap loader, model identity, builder |
| `kernels/qwen.cl` | BF16 RMSNorm/LayerNorm, GELU tanh/exact, SwiGLU, add, bias add (test/reference only; tower GEMMs fuse the bias), deepstack add, vision/text RoPE (incl. rope72), head/token transposes, head packing/slicing, vision O unpack |
| `test/qwen_ops_test.cpp` | kernel unit tests vs CPU references |
| `test/qwen3vl_vision_test.cpp` | vision tower vs HF BF16 (image, synthetic t=4/t=15 video, actual Ref2VA video, multi-grid W2 24-plane) |
| `test/qwen3vl_text_test.cpp` | language tower vs HF BF16 (T2VA 26, I2VA 1935, Ref2VA 4113; P=1..4) |
| `test/qwen3vl_encoder_test.cpp` | native vision → text end-to-end |
| `test/qwen_gemm_det.cpp` | historical plain BF16 GEMM determinism check (pre-cinfba) |
| `test/qwen3vl_cinfba_test.cpp` | 11 Qwen GEMM shapes in inside + escape modes, with and without bias, vs plain BF16 |
| `tools/qwen3vl_pkg.cpp` | CLI for building the escape package `out/qwen3vl_w.cinfba` |
| `tools/qwen3vl_ref.py` | HF BF16 reference generator (image/video/text, optional `--video-planes`, `--ids`, `--all-layers`) |
| `tools/qwen3vl_ref2va_ref.py` | actual Ref2VA LineartAnime presentation + HF BF16 vision/text reference |
| `tools/qwen3vl_vis_accum.py` | per-operator native vs HF CUDA vision error accumulation (consumes `RT_QWEN_VISION_DEBUG` dumps) |

Build (the vision tests also need `build/den` from `make attn-bins`; the text
tests need the GQA release binary in the default `gqa_bins` path):

```sh
cd rt
make attn-bins kernels build/qwen_ops_test build/qwen3vl_cinfba_test \
     build/qwen3vl_pkg build/qwen3vl_vision_test build/qwen3vl_text_test \
     build/qwen3vl_encoder_test
```

References are committed under `test/ref/qwen3vl` (image and synthetic video
plus T2VA/I2VA text) and `test/ref/qwen3vl_ref2va` (actual Ref2VA video and the
4113-token presentation).  The 15s synthetic video reference used for the
pressure test is kept at `.tmp/qwen3vl_ref_15s` and can be regenerated with
`rt/tools/qwen3vl_ref.py --video-planes 15 --skip-text --out ...`.

## 3. Vision tower details

- patch embed: Conv3d(3→1152, k=temporal 2×16×16) is flattened to a BF16 GEMM
  `[N,1536] × [1152,1536]ᵀ + bias`; the checkpoint `[1152,3,2,16,16]` already has
  the input flatten order.
- **Bias epilogue**: every vision GEMM (patch, qkv, proj, fc1, fc2, merger
  fc1/fc2) passes its checkpoint bias to `Gemm::run(..., bias_dev)`.  The cinfba
  gemmstone kernel adds it with oneDNN's `binary_add` post-op *before* the BF16
  destination rounding.  This replaces the separate `qwen_add_bias_bf16` kernel
  (now only covered by `qwen_ops_test`), removing one BF16 rounding and one
  command-list handoff per GEMM.  The text GEMMs have no bias.
- learned position embedding: host bilinear interpolation of the 48×48 table
  with `align_corners=True`, in spatial-merge-block order; this was bit-exact
  against HF in the tests.
- LayerNorm: f32 mean/variance with two-pass reduction, BF16 weights/bias, plus a
  local barrier after reading the first sum before the same `red[]` is reused for
  the second reduction.  Without that barrier (the same hazard as `vae_layer_norm`,
  RESEARCH_vae_decode.md §14.3/§16.9.8(a)) the vision image/video repeat is not
  bit-exact.
- QKV: the GEMM uses the native `[3456][1152]` checkpoint weight/bias.  The
  `qwen_vision_rope72_bf16` kernel expands Q/K/V to the H3 D128 planes (zero
  upper dims), applies the 2D axial RoPE and the `sqrt(128/72)=4/3` Q scale so
  the kernel's `1/sqrt(128)` becomes vision's `1/sqrt(72)`, and writes the
  separate V128 plane for the V pack.
- attention: per t plane, one `h*w` segment (non-causal, 16 heads, head_dim 72
  padded to 128).  The H3 `first` partial plus the VAE all-head combine is used
  with the `pad_keys` correction for the power-of-two KV tile allocation.
- MLP: `fc1(1152→4304)+bias`, GELU tanh, `fc2(4304→1152)+bias`.
- merger: pooler is pre-shuffle LayerNorm(1152) → 2×2 grouping (4×1152) →
  fc1 → GELU exact → fc2(→5120); deepstack mergers use post-shuffle
  LayerNorm(4608) instead.
- tDP: tasks are flattened over all references and t planes, LPT-scheduled by
  `27*N*(30.449664e6 + 4*N*1152)`.  The output streams are written directly at
  the task's token offset (the gather is a host write).
- Weight uploads use one submit per copy; this was required to avoid a rare
  device-lost/hang when several pageable copies were queued together.
- Debug (`RT_QWEN_VISION_DEBUG=dir`): per task dumps patch, pos, l0, per-layer
  n/qkv/qk/a/p/r/nn/f1/g/m/l, and merger mn/mf1/mg/mo; `tools/qwen3vl_vis_accum.py`
  compares those against the HF CUDA tower (§6.1).  A single-layer probe can be
  run with `RT_QWEN_VISION_LAYER=<1-based>` + `RT_QWEN_VISION_LAYER_IN=<raw BF16
  [N,1152] file>`; it injects the HF hidden state and stops after that layer
  (§6.3).

## 4. Text tower details

- embedding rows decoded from the cinfba package's token-embedding stream on
  the host + optional vision pooler scatter; padding rows are zero.
- 50 layers, each: input RMSNorm → QKV (replicated weights, one `[tpc,10240]`
  GEMM) → q/k RMSNorm + interleaved mRoPE `[24,20,20]` → Q/K/V packing.
- text A: P=1 packs directly into head-major planes; P>1 packs into
  per-destination `[n_heads][tpc][128]` device buffers, D2H to pinned host
  buffers, all-to-all host gather into `[local heads][S_pad][128]`, H2D, GQA
  attention on full sequence for the card's local KV groups, then O pack,
  D2H/host gather into `[64][tpc][128]`, H2D and a head→token transpose before
  o_proj.  No text all-reduce.
- GQA operator: the existing `GqaAttn` from `SPEC_gqa_attention.md`; the map
  builder was extended to P=1 for the single-card correctness path.
- MLP: `gate_up` in one BF16 GEMM (`[tpc,51200]`, gate first), SwiGLU kernel,
  `down` GEMM; residual adds are separate BF16 kernels.
- deepstack injection: after language layers 0/1/2, `qwen_add_rows_bf16` adds
  the matching vision stream at the local visual rows.
- The output is BF16 words; `TextRunInput::output_f32` additionally fills
  `TextRunOutput::hidden_f32` with the valid `[n_text,5120]` f32 stream for the
  runtime's `prompt_embeds` (the widening is exact).

## 5. cinfba weight package (escape mode)

All Qwen3-VL GEMM weights now come from the cinfba scheme-B 12-bit package
`out/qwen3vl_w.cinfba` with the **escape sidecar**
(`lossless_gemm_a750/docs/CINFBA_ESCAPE_PLAN.md`).  The package is format v4:
**36.64 GiB** (39,344,197,664 B), **12.2237 bit/value**.  Escape makes the
encoding **lossless**: in-window records use the normal 12-bit decode; records
with any value outside `[H, H+7]` (or the rare normal record whose code would
collide with the `0xFFFFFFFF` sentinel) are written as sentinels carrying a
32-bit global sidecar index in `lo_x`; the sidecar stores the original 16 B.
Each GEMM weight blob is `[stream: 1.5*K*N][escval]`; the kernel locates the
sidecar at `stream + 1.5*K*N` without a new kernel argument, and the
`cinfba_token` already carries `ci esc`.

Package contents and sizes:

| component | stream | escape sidecar | total |
|---|---:|---:|---:|
| 50 text layers | 36,569,088,000 B | 687,074,288 B | 34.697 GiB |
| token embedding | 1,166,868,480 B | 24,155,952 B | 1.109 GiB |
| vision (patch + 27 blocks + 4 mergers) | 888,219,648 B | 8,782,112 B | 0.835 GiB |
| **payload** | | | **36.640 GiB** |

There are **45,000,772 escaped records** (text layers 42,942,143; embedding
1,509,747; vision 548,882), 720,012,352 B of sidecar (0.671 GiB).  The H chosen
for the embedding is 56.  The tensor table is 318 x 16 B = 5,088 B; the file is
36.64 GiB.  The previous v3 package without embedding was 35.53 GiB.  The BF16
token embedding (1.449 GiB) is no longer read from the checkpoint; biases,
norms and the vision position table stay there.  The research budget's
35.98 GiB included a cinfba embedding and did not include an escape sidecar.

Vision qkv is now the **native [3456][1152]** layout, not the expanded
[6144][1152] one; the zero-padded rows would otherwise all escape.  A new
`qwen_vision_rope72_bf16` kernel expands Q/K/V to the H3 D128 planes, applies
the 2D RoPE and Q scale, and writes the V128 plane.  The qkv GEMM is N=3456
instead of 6144.

Format v4 file layout:

- 4096 B header: magic/version/geometry, H values (vision roles, global text
  summary, 50x4 per-layer text H, embedding H), embedding byte size, model
  signature, fixed stream sizes, payload/vision/text totals, table
  offset/size/count, reserved fields.
- tensor blobs in order: patch; 27 blocks (qkv, proj, fc1, fc2); 4 mergers
  (fc1, fc2); 50 text layers (qkv, o, gate_up, down); token embedding.  Each
  blob is `[stream][escval]`.
- padding to 16 B, then a 318-entry tensor table (16 B/entry: file offset,
  stream bytes, escval bytes).

The loader validates the header, every table entry's expected stream size
(against the fixed layout), contiguity, sidecar alignment and totals, and the
file size.  It also checks `qwen_model_signature` (FNV-1a over the checkpoint
index map, shard sizes and config.json) against the checkpoint.  The manifest
`out/qwen3vl_w.cinfba.manifest.json` records the H values, per-layer text H,
escape counts, sidecar/stream sizes and the model signature.

Exponent bases (cinfba `ch`): vision patch 54, qkv 56, proj 56, fc1 55, fc2 56,
merger 55; text per layer qkv 55..56, o 55..56, gate_up 55..56, down 56..57
(global summary 56/56/56/57); embedding 56.  Escape is lossless for any H; H only
changes the escape rate/size.  The current H has 45.00M total escaped records
(text layers 42.94M, embedding 1.51M, vision 0.55M) and 12.2237 bpw.

Build:

```sh
cd rt
make build/qwen3vl_pkg
./build/qwen3vl_pkg --model /mnt/dache/models/MiniMax-H3/text_encoder \
    --out ../out/qwen3vl_w.cinfba
```

The builder scans exponents, picks the H values, encodes each tensor in escape
mode (two-pass per row range: count/write normal records, then
sentinel+sidecar), writes the table and manifest.  It took about three minutes
on this host (page-cache warm; cold disk longer).  `qwen3vl_cinfba_test` now
tests 11 shapes in inside-window and escape modes, each with and without a bias
(44 runs; the escape mode forces ~1% of records out of window, and the bias is
passed as the cinfba GEMM's binary post-op); all pass.  The only non-zero
worddiff is the fc2 shape (N=1152,K=4304): tens of 1-ULP words versus the plain
BF16 auto GEMM (the exact count depends on the random data).  This is a
GEMM-implementation difference, not the encoder: the cinfba path is pinned to
gemmstone (`cinfba_token` with `ci esc`), while the plain tower's `run_plain`
auto selects oneDNN's JIT Xe GEMM.  Padding K to 4352 or 4608 does not remove
it (N=1536/2304 also differ; N>=3456 match), and the 4352-padded package image
pooler was 5.468% (no improvement), so it was reverted.  The test also prints
an informational `qkv_legacy` line: the native N=3456 qkv's real dims match
the old expanded N=6144 BF16 qkv with 0 worddiff.  `qwen_ops_test` covers
`qwen_vision_rope72_bf16`.  The bias fusion itself is described in §5.1.

The sidecar adds 1.8% to the GEMM weight bytes; the escape branch is taken for
1.41% of text records.  No separate Qwen runtime benchmark was run (the DiT
escape plan measured ~1-3% GEMM overhead at 0.39% escaped records).

The text tower with the escape package now matches the BF16-weight tower:
T2VA 0.41%, image 0.90%, Ref2VA 2.54%, all under the tight threshold; the
previous clamp package was 0.50% / 15.98% / 5.85%.  Text P=1 and P=4 metrics
are identical.  The escape GEMM weights themselves are exact: the qkv real dims match
the old expanded BF16 qkv (0 worddiff), and the only plain-auto worddiff is the
fc2 GEMM implementation difference above.

### 5.1 Vision GEMM bias fusion (2026-12-26)

Every vision GEMM now adds its bias inside the cinfba gemmstone epilogue via
oneDNN's `binary_add` post-op (`Gemm::run(..., bias_dev)`).  The old separate
`qwen_add_bias_bf16` pass is gone from the tower; it is still covered by
`qwen_ops_test`.  `qwen3vl_cinfba_test` runs 11 shapes × inside/escape ×
bias/no-bias (44 runs); all pass, and the only non-zero worddiff remains the
fc2 implementation difference (tens of 1-ULP words, data-dependent).

An A/B of the same binary with the old separate-bias path (same weights) gives
(after the LayerNorm barrier fix below): image P=4 5.32% fused versus 5.46%
old; synthetic video 5.33% versus 5.35%; 15s 5.38% versus 5.18%; actual Ref2VA
10.32% versus 10.45%.  Deepstack values are in §6.  The tower metric therefore
moves both ways (not monotonic), but the end-to-end metric improves much more:
image P=4 and P=1 are both 27.82% fused versus 77.17% old (the two P values are
now identical), and Ref2VA P=4 is 47.63% versus 62.94%.  This is consistent with
the fused epilogue matching HF's fp32-accumulate + bias + BF16-round order; the
old path rounded the GEMM output to BF16 before adding the bias.

The residual run-to-run spread was the vision LayerNorm, not the GEMM: after
`mean = red[0]/d`, `qwen_layer_norm_bf16` reused `red[]` for the second
reduction without a barrier, so a fast lane can overwrite `red[0]` while a slow
lane reads it.  That is the same missing-barrier bug as `vae_layer_norm`
(RESEARCH_vae_decode.md §14.3 and §16.9.8(a)).  Adding the barrier makes the
image and synthetic-video repeats bit-exact across processes and makes image
P=1 equal P=4; the earlier "LayerNorm stale-cache input" attribution was a
misdiagnosis.  It is also not the VAE §16.9 root cause (oneDNN's own packed
operand panel + missing `ZE_COMMAND_QUEUE_FLAG_IN_ORDER`): the Qwen queue and
lists already carry `IN_ORDER`, and every tower GEMM uses the cinfba gemmstone
kernel override (`jit:gemm:any`; oneDNN's systolic pack implementation rejects
kernel overrides, so that pack path is never used).  The old 5.457% image anchor
is the race-free old separate-bias result; fused bias is 5.317%.  The remaining
gap to the old BF16 tower's 5.3% is the rope-kernel change and the GEMM
implementation difference, not the cinfba weight encoding; the fc2 plain-BF16
switch left the image unchanged (5.457% both) and was reverted.

## 6. Validation (HF BF16 reference unless noted)

Reference generation used HF transformers 5.27 on the CUDA 4070 Ti SUPER, with
language layers streamed one at a time.  Forward metrics are on the final
pre-norm stream (text) or pooler/deepstack (vision).  The current package is
the escape package (v3 GEMM weights; v4 adds the bit-identical embedding stream); the BF16-weight baseline is the same tower with BF16
checkpoint GEMMs.

| test | configuration | escape package (current) | BF16-weight baseline |
|---|---|---|---|
| kernels (`qwen_ops_test`) | norms/GELU/SwiGLU/transposes/pack/unpack/rope72/add_bias | bit-exact vs CPU | same |
| cinfba GEMM (`qwen3vl_cinfba_test`) | 11 shapes × inside/escape × no-bias/bias (44 runs) | PASS; only fc2 N=1152 has a data-dependent tens-of-words vs plain auto (gemmstone vs JIT Xe); `qkv_legacy` 0 | n/a |
| vision image | 1008 tokens, P=4 | fused bias: pooler 5.32% (P=1=P=4), deepstack 1.44/2.60/3.87% (old separate-bias 5.46%, 1.44/2.73/4.07%) | 5.3%, 1.4/2.6/3.9% |
| vision synthetic video | 4032 tokens, t=4, P=4 | fused bias: pooler 5.33%, deepstack 1.41/2.91/4.29% (old 5.35%, 1.41/2.57/3.95%) | 5.4%, 1.4/2.9/4.3% |
| vision 15s synthetic | 15120 tokens, t=15, P=4 | fused bias: pooler 5.38%, deepstack 1.44/2.92/4.23% (old 5.18%, 1.43/2.77/4.11%) | 5.4%, 1.4/2.9/4.2% |
| vision Ref2VA actual video | 4032 tokens, t=4, P=4 | fused bias: pooler 10.32%, deepstack 1.78/4.99/6.73% (old 10.45%, 1.76/4.92/6.94%) | 10.3%, 1.8/5.0/6.7% |
| text T2VA | 26 tokens, P=1/2/3/4, 50 layers | rel 0.41%, cos 0.999999 (tight) | 0.41% |
| text I2VA image | 1935 tokens, P=4, HF vision features | rel 0.90%, cos 0.99996 (tight) | 0.90% |
| text Ref2VA | 4113 tokens, P=4, HF vision features | rel 2.54%, cos 0.99968 (tight) | 2.54% |
| end-to-end image | P=4, 50 layers | fused bias rel 27.82% (P=1 identical; old separate-bias 77.17%) | 0.36-0.41 |
| end-to-end image | P=1, 50 layers | fused bias rel 27.82% (=P=4; old separate-bias 77.17%) | 0.218 |
| end-to-end Ref2VA | P=4, 50 layers | fused bias rel 47.63%; old separate-bias 62.94% | 0.45-0.57 |

The HF SDPA→eager vision-feature baseline is 4.17% pooler on the image and
7.53% / 1.39/3.66/5.22% on the actual Ref2VA video.  The end-to-end HF
eager-feature baselines were 0.369 (image) and ~0.389 (Ref2VA), measured before
the cinfba package by running the BF16-weight native text tower on HF's eager
vision outputs.

The escape package fixes the text-weight regression completely: the text tower
now matches the BF16-weight tower on every presentation (0.41% / 0.90% / 2.54%,
all tight).  T2VA, image and Ref2VA all pass the tight 5% threshold; the
previous clamp package was 0.50% / 15.98% / 5.85%.  Text P=1 and P=4 metrics
are identical.  The escape encoder is lossless and the text GEMM shapes are
multiples of 64; the cinfba GEMMs match the plain BF16 GEMMs exactly (0 word
differences for all text shapes).

The vision tower's pooler is within the BF16 implementation-noise envelope.
The first differing operator was the vision LayerNorm, but the cause was the
missing local barrier inside `qwen_layer_norm_bf16` (same as `vae_layer_norm`);
after the fix the image and synthetic-video repeats are bit-exact and P=1 equals
P=4.  The only actual plain-auto GEMM worddiff is the fc2 GEMM implementation
difference (tens of 1-ULP words; gemmstone vs JIT Xe), which does not determine
the tower metric: switching the fc2 to plain BF16 left the image pooler
unchanged (5.457% both), and the native N=3456 qkv real dims match the old
expanded N=6144 BF16 qkv with 0 worddiff.  The old BF16 tower (5.3%) used the
old rope kernel (maxabs 9.8e-4 vs the CPU formula); the current
`qwen_vision_rope72_bf16` is 7.6e-6 (more accurate).  With fused bias and the
LayerNorm fix, synthetic video/15s are 5.33%/5.38% (old 5.35%/5.18%); the
actual Ref2VA is 10.32% versus 10.45%.

The **end-to-end with native vision features is sensitive to small tower
changes**.  The escape package matches the BF16 text tower and the vision tower
is within the HF noise, yet the metric is non-monotonic in the tower error.
With fused bias and the LayerNorm fix the image P=4 and P=1 are both 27.82%
(old separate-bias 77.17%), and the Ref2VA P=4 is 47.63% (old 62.94%); the
BF16-weight path was 36-41% / 21.8% / 45-57% and the HF eager vision-feature
baseline is 37-39%.  The Qwen3-VL massive activations amplify the vision
tower's small BF16 implementation difference into a different residual pattern,
so the end-to-end metric is not monotonic in the tower accuracy.  The
tower-level tests are the precision checks; the encoder test uses a sanity
envelope (default cos>0.5/rel<0.90, loose cos>0.4/rel<0.95).  A full DiT/video
evaluation is needed for product-level acceptance.

Reproducibility: after the LayerNorm barrier, all four vision references are
bit-exact on repeat: the image and synthetic-video streams match across
processes, and 15s/actual Ref2VA match within a process (`--repeat 2`).  Image
P=1 equals P=4 (tower 5.317%, end-to-end 27.82%); the text P=1/P=4 metrics are
identical.  The tDP split is mathematically exact.  The earlier ~1e-4 spread was
the LayerNorm missing barrier, not execution/card-state noise.

### 6.1 Per-operator error accumulation vs HF CUDA (2026-12-26)

The native debug dumps (`RT_QWEN_VISION_DEBUG`) cover every stage of a block
(patch, pos, l0, n, qkv, qk [rope], a, p, r, nn, f1, g, m, l) and the merger
chain (mn, mf1, mg, mo).  `tools/qwen3vl_vis_accum.py` runs the same pixels/grid
through the HF vision tower on CUDA, hooks the corresponding modules, and
compares each tensor with the native BF16 dump.  For Q/K after RoPE, the native
Q carries the 4/3 scale of the `qwen_vision_rope72_bf16` kernel, so the HF Q is
multiplied by 4/3 for the comparison.

`l[L]` is the hidden state after block L (L=1..27); L9/17/25 are the taps fed to
the three deepstack mergers.  Values are relative L2 error vs HF BF16; maxabs is
the largest element error.  The full per-layer/per-stage CSV is written by the
tool.

| L | image rel% | image maxabs | actual Ref2VA rel% | Ref2VA maxabs |
|---:|---:|---:|---:|---:|
| 1 | 0.376 | 0.0625 | 0.403 | 0.0625 |
| 2 | 0.855 | 0.0679 | 0.907 | 0.0781 |
| 4 | 1.413 | 0.3125 | 1.688 | 0.25 |
| 8 | 1.821 | 0.8125 | 2.466 | 0.781 |
| 9 | 1.961 | 1.172 | 2.708 | 0.8125 |
| 10 | 2.945 | 41.38 | 6.514 | 124.2 |
| 16 | 3.137 | 34 | 6.406 | 117 |
| 17 | 3.213 | 34 | 6.470 | 116.5 |
| 20 | 3.537 | 38 | 6.666 | 116.5 |
| 24 | 2.952 | 39.5 | 5.075 | 118.5 |
| 25 | 3.048 | 38 | 5.076 | 115 |
| 26 | 4.824 | 40.5 | 8.086 | 118.5 |
| 27 | 7.532 | 4592 | 14.251 | 8083 |

Before the first block the position embedding is bit-identical (rel 0); patch
embed rel is 0.19% (image) / 0.21% (Ref2VA), and l0 is 0.18% / 0.21%.  The
error is not strictly cumulative (image L20 -> L24 drops from 3.54% to 2.95%),
but the trend and the two jumps at L10 and L27 dominate.  The maxabs jumps at
L10 and L27 (41 -> 4592 on the image, 124 -> 8083 on Ref2VA) are the Qwen3-VL
massive activations; the relative error stays moderate while the absolute scale
explodes.

Within a block at L1 and L27 (image / actual Ref2VA):

| stage | image L1 | image L27 | Ref2VA L1 | Ref2VA L27 |
|---|---:|---:|---:|---:|
| n (LayerNorm1) | 0.297 | 5.691 | 0.266 | 9.827 |
| qkv (GEMM+bias) | 0.176 | 4.820 | 0.169 | 8.623 |
| q_rope (Q, 4/3 scale) | 0.280 | 4.172 | 0.280 | 7.408 |
| k_rope | 0.248 | 4.354 | 0.222 | 7.835 |
| a (attention, pre-proj) | 0.275 | 5.568 | 0.270 | 9.926 |
| p (proj GEMM+bias) | 0.179 | 4.679 | 0.202 | 8.637 |
| r (after attn residual) | 0.299 | 4.718 | 0.302 | 8.114 |
| nn (LayerNorm2) | 0.594 | 5.456 | 0.512 | 9.461 |
| f1 (fc1 GEMM+bias) | 0.192 | 4.703 | 0.198 | 9.236 |
| g (GELU) | 0.671 | 7.497 | 0.522 | 14.185 |
| m (fc2 output) | 0.277 | 7.612 | 0.276 | 14.420 |
| l (block output) | 0.376 | 7.532 | 0.403 | 14.251 |

The block-level picture is consistent across layers: the LayerNorm stages
(`n`, `nn`) and GELU increase the relative error, while the GEMMs (`qkv`, `p`,
`f1`) often reduce it; attention/proj mostly track the input.  GELU is the
largest single amplifier in the last layer (image 4.70% -> 7.50%, Ref2VA
9.24% -> 14.19%).  By L8, ~87% (image) / ~89% (Ref2VA) of BF16 words already
differ even though the relative error is only ~1.8% / ~2.5%: this is the normal
BF16 last-bit rounding spread, not localized corruption.

Final merger chain (`mn` norm, `mf1` fc1, `mg` GELU, `mo` output) at L28:

| stage | image | actual Ref2VA |
|---|---:|---:|
| mn | 8.082 | 15.711 |
| mf1 | 5.795 | 11.266 |
| mg | 5.416 | 10.526 |
| mo (pooler) | 5.317 | 10.316 |

The deepstack outputs (`mo` at L9/17/25) are 1.441 / 2.604 / 3.865% on the image
and 1.780 / 4.993 / 6.727% on actual Ref2VA.  The final merger reduces the
pooler relative error (8.08% -> 5.32% image, 15.71% -> 10.32% Ref2VA); the tower
result is dominated by the L27 massive-activation layer, then partially
contracted by the final norm/merger.

Reproduce (from `rt/`):

```sh
RT_QWEN_VISION_DEBUG=/mnt/dache/cheapfusers/.tmp/qwvis_img \
  ./build/qwen3vl_vision_test --which image --cards 4
../.venv-cuda/bin/python tools/qwen3vl_vis_accum.py \
  --native-dir /mnt/dache/cheapfusers/.tmp/qwvis_img --tasks 1

RT_QWEN_VISION_DEBUG=/mnt/dache/cheapfusers/.tmp/qwvis_ref2va \
  ./build/qwen3vl_vision_test --ref test/ref/qwen3vl_ref2va --which image \
  --cards 4 --loose
../.venv-cuda/bin/python tools/qwen3vl_vis_accum.py \
  --native-dir /mnt/dache/cheapfusers/.tmp/qwvis_ref2va \
  --ref-dir test/ref/qwen3vl_ref2va --tasks 4
```

### 6.2 HF FP32 reference (2026-12-26)

`tools/qwen3vl_vis_accum.py --hf-dtype fp32` loads the vision weights in FP32
and runs the same BF16 pixels (cast to FP32) on CUDA.  The final outputs are
compared three ways: native BF16 vs HF BF16 (the usual metric), native BF16 vs
HF FP32, and HF BF16 vs HF FP32.  HF FP32 is the more accurate reference.

| case / stream | native BF16 vs HF BF16 | native BF16 vs HF FP32 | HF BF16 vs HF FP32 |
|---|---:|---:|---:|
| image pooler | 5.317% | 6.291% | 5.926% |
| image deepstack 0/1/2 | 1.441/2.604/3.865% | 1.431/3.101/4.585% | 1.464/2.999/4.314% |
| actual Ref2VA pooler | 10.316% | 11.586% | 10.941% |
| actual Ref2VA deepstack 0/1/2 | 1.780/4.993/6.727% | 1.879/5.437/7.527% | 1.854/5.345/7.351% |

The native BF16 error against FP32 is only **0.36pp (image) / 0.65pp (Ref2VA)**
larger than HF's own BF16 error against FP32 at the pooler.  The native-vs-HF-BF16
error (5.32% / 10.32%) is smaller than either BF16-vs-FP32 number because the
two BF16 implementations round similarly.  Most of the "gap to HF" is therefore
the common BF16 rounding, not an extra native error.

HF's own BF16-vs-FP32 accumulation has the same two jumps:

| L | image HF BF16 vs FP32 | Ref2VA HF BF16 vs FP32 |
|---:|---:|---:|
| 1 | 0.421 | 0.433 |
| 4 | 1.482 | 1.812 |
| 8 | 1.881 | 2.594 |
| 9 | 2.038 | 2.845 |
| 10 | 3.787 | 6.601 |
| 16 | 3.739 | 6.759 |
| 20 | 4.088 | 7.131 |
| 24 | 3.289 | 5.453 |
| 26 | 5.379 | 8.687 |
| 27 | 9.025 | 16.175 |
| pooler | 5.926 | 10.941 |

### 6.3 Single-layer injection probes: L9→L10 and L26→L27 (2026-12-26)

`RT_QWEN_VISION_LAYER=<1-based layer>` plus `RT_QWEN_VISION_LAYER_IN=<raw BF16
[N,1152] file>` makes the native tower skip patch embedding and all earlier
layers, load the HF hidden state for the current task (rows at `pixel_row`), run
exactly that one layer, and stop.  `RT_QWEN_VISION_NO_COMPARE=1` suppresses the
vision test's comparison of the unfilled final streams.  The input files are the
HF l9/l26 block outputs saved by `tools/qwen3vl_vis_accum.py --save-hidden`.

| probe | full tower native l[L] | A750 single layer from HF input | HF input |
|---|---:|---:|---|
| image L9 → L10 | 2.945% | **0.172%** | HF BF16 l9 |
| image L26 → L27 | 7.532% | **0.224%** | HF BF16 l26 |
| actual Ref2VA L9 → L10 | 6.514% | **0.160%** | HF BF16 l9 |
| actual Ref2VA L26 → L27 | 14.251% | **0.174%** | HF BF16 l26 |

With HF **FP32** l9/l26 (cast to BF16) as input and HF FP32 as reference, the
single-layer errors are 0.216% / 0.269% (image L10 / L27) and 0.280% / 0.270%
(actual Ref2VA L10 / L27).  The absolute error also collapses: image L27 maxabs
4592 -> 64 and Ref2VA L27 8083 -> 64; L10 41/124 -> 2/2.  Therefore the L10 and
L27 jumps in the full tower are **amplification of the accumulated input
difference by the massive-activation layers**, not a large error generated by
those layers themselves.

Within the single probe layer (relative error vs HF BF16):

| stage | image L10 | image L27 | Ref2VA L10 | Ref2VA L27 |
|---|---:|---:|---:|---:|
| n (LayerNorm1) | 0.004 | 0.001 | 0.001 | 0.001 |
| qkv (GEMM+bias) | 0.010 | 0.009 | 0.009 | 0.010 |
| q_rope (Q, 4/3 scale) | 0.237 | 0.236 | 0.238 | 0.236 |
| k_rope | 0.011 | 0.010 | 0.010 | 0.010 |
| a (attention, pre-proj) | 0.244 | 0.300 | 0.260 | 0.282 |
| p (proj GEMM+bias) | 0.251 | 0.291 | 0.269 | 0.270 |
| r (after attn residual) | 0.198 | 0.172 | 0.205 | 0.168 |
| nn (LayerNorm2) | 0.243 | 0.209 | 0.253 | 0.204 |
| f1 (fc1 GEMM+bias) | 0.187 | 0.204 | 0.189 | 0.198 |
| g (GELU) | 0.219 | 0.179 | 0.251 | 0.173 |
| m (fc2 output) | 0.158 | 0.221 | 0.142 | 0.172 |
| l (block output) | 0.172 | 0.224 | 0.160 | 0.174 |

The `q_rope` row is dominated by the native attention's Q×4/3 representation
(the HF Q is multiplied by 4/3 for this comparison) and its BF16 rounding; the
qkv GEMM and K rope are at 0.01%, so the arithmetic core of the probe layer is
very accurate.  The remaining single-layer error is the expected BF16 rounding
of attention/proj/MLP, not a structural mismatch.

## 7. Known issues / follow-ups

1. **Vision LayerNorm local-barrier bug (fixed 2026-12-26; not the VAE §16.9
   GEMM cause).**  The cross-process spread first pointed at the vision
   LayerNorm (`qwen_layer_norm_bf16`): patch/pos/x (l0) were bit-identical but
   n1 differed.  The cause was inside the kernel: after `mean = red[0]/d`, the
   same `red[]` was reused for the sum-of-squares reduction without a barrier;
   a fast lane can overwrite `red[0]` while a slow lane is still reading it.
   This is the same missing-barrier bug as `vae_layer_norm`
   (`RESEARCH_vae_decode.md` §14.3 and §16.9.8(a)).  The earlier "LayerNorm
   stale-cache input" attribution and the range-barrier experiments were a
   misdiagnosis for this spread; the range barriers remain in the code.  Adding
   the local barrier makes the image and synthetic-video repeats bit-exact
   across processes and makes image P=1 equal P=4.  The VAE §16.9 final root
   cause is different: oneDNN's own packed operand panel + missing
   `ZE_COMMAND_QUEUE_FLAG_IN_ORDER`.  Qwen's queue and regular command lists
   already carry `IN_ORDER` (`l0.cpp`), and every tower GEMM is pinned to
   cinfba gemmstone (`cinfba_token`, `impl=jit:gemm:any`); oneDNN's
   `jit_xe_hp_systolic` pack path rejects kernel overrides and is never used.
   The GEMM implementation difference is separate: the cinfba path is
   gemmstone, the plain BF16 auto path is JIT Xe; the fc2 N=1152 shape differs
   by tens of 1-ULP words (data-dependent; K=4352/4608 padding does not remove
   it; N=1536/2304 also differ, N>=3456 match), but replacing the vision fc2
   with plain BF16 left the image pooler unchanged (5.457% both).  The native
   N=3456 qkv's real dims match the old expanded N=6144 BF16 qkv with 0
   worddiff.  The old BF16 tower used the old rope kernel (maxabs 9.8e-4 vs the
   CPU formula); the current `qwen_vision_rope72_bf16` is 7.6e-6 (more
   accurate).  The old 5.457% image anchor is the race-free old separate-bias
   result; fused bias is 5.317%.  The padding and plain-fc2 experiments were
   reverted; the package is the unpadded v3/v4 escape package (35.53 GiB before embedding; 36.64 GiB with it).  To
   reproduce the old 5.3% exactly would require restoring the expanded qkv BF16
   + old rope path (383 MB BF16, abandoning the native qkv cinfba); not
   recommended.
2. **End-to-end sensitivity.**  The text tower with fixed HF features matches
   the BF16-weight tower exactly, but the native-vision end-to-end is
   non-monotonic (fused bias + LayerNorm fix: image P=4=P=1 27.82%, Ref2VA P=4
   47.63%; old separate-bias: 77.17%/62.94%) versus the BF16-weight path
   (36-41%, 21.8%, 45-57%) and the HF eager vision baseline (37-39%).  The
   massive activations amplify the small vision implementation difference
   (rope-kernel/the LayerNorm fix; the fc2 GEMM difference does not move the
   image).  The fused bias epilogue improved the end-to-end metric
   substantially because it matches HF's fp32-accumulate + bias + BF16-round
   order.  The encoder test is a sanity envelope; the tower tests are the
   precision checks.  A full DiT/video run is required for product acceptance.
3. **Vision determinism.**  After the LayerNorm barrier all four vision
   references are bit-exact on repeat: image and synthetic-video across
   processes, 15s/actual Ref2VA within a process (`--repeat 2`); image P=1
   equals P=4 (tower 5.317%, end-to-end 27.82%).  The multi-task video repeat is
   bit-exact too.  The package itself is immutable and deterministic.  The
   earlier ~1e-4 spread was the LayerNorm race, not the tDP split or card state.
4. **Repeated vision runs in one process must keep the card count constant.**
   Running P=1 and then P=4 in one process corrupts the second run (Level Zero
   module/engine reload lifecycle).  Separate processes work, and repeated
   runs at the same P work.  The tests therefore run P=1 and P=4 in separate
   invocations; the phase manager should either keep the tower resident or fix
   the lifecycle.
5. **No tokenizer / media / multi-reference / reference-audio / VAE encoder.**
   The P0 towers take prepared pixel values, token ids, positions, and
   deepstack features.  P1 (raw request, ffmpeg front-end, tokenizer, 3D
   positions from the presentation, target geometry) remains.
6. **Embedding and phase manager.**  The v4 escape package is 36.64 GiB,
   including the cinfba token-embedding stream (1.19 GB) with 0.671 GiB total
   escape sidecar; biases, norms and position table stay BF16.  The P0-4
   encode phase releases the package and checkpoint before the VAE/DiT phases;
   the 4113-token P=4 prompt embeds are bitwise identical to the v3/BF16
   embedding path.  See `PHASE_ENCODE.md`.
7. **Text-only long prompts share the massive-activation sensitivity.**  A
   synthetic 4113-token text-only run using the Ref2VA ids with all-text
   positions diverged at the layer-44 outlier (rel ~32%) in the BF16 path; the
   real Ref2VA 3D-position presentation with video features is 2.54% with the
   escape package.  This is a model property to watch for long text-only
   prompts.

## 8. Commands used for the final run

Build the package once (from `rt/`):

```sh
cd rt
make build/qwen3vl_pkg
./build/qwen3vl_pkg --model /mnt/dache/models/MiniMax-H3/text_encoder \
    --out ../out/qwen3vl_w.cinfba
```

The tower tests default to `../out/qwen3vl_w.cinfba`; pass `--pkg FILE` to
override.  The escape package passes the tight text thresholds (T2VA/image/
Ref2VA), so the text commands no longer use `--loose`.  `--loose` remains for
the actual Ref2VA **vision** reference (HF's SDPA->eager pooler spread is 7.5%
on that video) and as an optional wider sanity envelope for the encoder.

```sh
./build/qwen_ops_test
./build/qwen3vl_cinfba_test
./build/qwen3vl_vision_test --which image --cards 4
./build/qwen3vl_vision_test --which video --cards 4
./build/qwen3vl_vision_test --ref ../.tmp/qwen3vl_ref_15s --which video --cards 4
./build/qwen3vl_vision_test --ref test/ref/qwen3vl_ref2va --which image --cards 4 --loose
./build/qwen3vl_text_test --which t2va --cards 4 --layers 50
./build/qwen3vl_text_test --which image --cards 4 --layers 50
./build/qwen3vl_text_test --ref test/ref/qwen3vl_ref2va --which image --cards 4 --layers 50
./build/qwen3vl_encoder_test --cards 4 --layers 50
./build/qwen3vl_encoder_test --ref test/ref/qwen3vl_ref2va --cards 4 --layers 50
```

Per-operator error-accumulation dumps, the HF CUDA BF16/FP32 reference, and the
single-layer injection probes: see §6.1–§6.3.  Example (from `rt/`, image; add
`--ref-dir test/ref/qwen3vl_ref2va --tasks 4` for Ref2VA):

```sh
# HF BF16/FP32 hidden states + final outputs
../.venv-cuda/bin/python tools/qwen3vl_vis_accum.py --hf-dtype bf16 \
  --save-hidden /tmp/hf_bf16 --save-layers 9,10,26,27 --save-output /tmp/hf_bf16/out
../.venv-cuda/bin/python tools/qwen3vl_vis_accum.py --hf-dtype fp32 \
  --save-hidden /tmp/hf_fp32 --save-layers 9,10,26,27 --save-output /tmp/hf_fp32/out
# feed HF L9 into A750 L10 (single layer)
RT_QWEN_VISION_DEBUG=/tmp/inj_L10 RT_QWEN_VISION_LAYER=10 \
  RT_QWEN_VISION_LAYER_IN=/tmp/hf_bf16/hf_l9.bf16.bin \
  RT_QWEN_VISION_NO_COMPARE=1 ./build/qwen3vl_vision_test --which image --cards 4
../.venv-cuda/bin/python tools/qwen3vl_vis_accum.py \
  --native-dir /tmp/inj_L10 --tasks 1 --only-layers 10
```

P=1 checks (separate processes, because of the module-reload issue):

```sh
./build/qwen3vl_vision_test --which image --cards 1
./build/qwen3vl_text_test --which t2va --cards 1 --layers 50
./build/qwen3vl_text_test --which image --cards 1 --layers 50
./build/qwen3vl_encoder_test --cards 1 --layers 50
```
