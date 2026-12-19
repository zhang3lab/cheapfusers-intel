# `rt/` — async Ulysses v1 (host staging, no compute/copy overlap)

> **Real input (2026-12-10).** `rt/` also runs the *real* MiniMax-H3 fl2va ladder
> (S = 61,039 rows) from the checkpoint and the recorded fixtures, in the same
> pure-C++/Level-Zero style — weights streamed as 12-bit cinfba streams, real
> per-row AdaLN tables, packing, both output heads and the Euler scheduler. This
> is a separate entry point (`--real`, `src/real*`); the synthetic harness below
> is unchanged and still the performance reference. Usage, the S=61039 padding
> trick (K=V=0 pad rows + an exact denominator correction in `attn_combine`), the
> stage-by-stage verification and the four bugs it found in the synthetic path are
> in [`REAL_INPUT.md`](REAL_INPUT.md).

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
> **The whole VAE decode runs in `rt` now** (2026-12-12). Video: 28 tiles x 11 clips, temporal blend on
> the card, the reference's spatial stitch on the host — **21.9-22.0 s** on 3 cards (pass-level
> scheduling, 2 clips per block pass, D64 attention, pad kernels writing the attention planes
> directly) for 79.95 dB vs the fp32 reference (98.70 % of 8-bit pixels identical; two runs of the
> same binary are byte-identical). Audio: the BigVGAN decoder (`dec_in_proj` -> 7
> upsamplers -> 21 AMPBlocks -> alias-free SnakeBeta -> `conv_post`), all f32, **2.5-2.8 s**
> end-to-end including the one-time runner init, for **119.72 dB** SNR vs the fp32 reference. Run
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
* **GEMM**: the latest cinfba-escape gemmstone kernel
  (`bench_cinfba_escape_qkv_out.sh` token), executed by oneDNN on a **Level Zero
  engine built from the runtime's own driver/device/context/command list**, with
  the runtime's own USM pointers (`dnnl::ze_interop::make_memory`).
* **Schedule**: one host thread per card, one immediate command list for oneDNN
  and one regular command list for the runtime's kernels.  Every op is
  submitted and waited on before the next one starts on that card, so a card
  never computes and copies at the same time; cards run independently and only
  meet at the two A2A rendezvous points.

## Build

```bash
# oneDNN with the Level Zero runtime + the gemmstone kernel-override hook
cmake -S third_party/oneDNN -B build/onednn-ze -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DDNNL_GPU_RUNTIME=ZE -DDNNL_GPU_VENDOR=INTEL \
      -DONEDNN_BUILD_GRAPH=OFF -DONEDNN_DEV_MODE=ON \
      -DDNNL_BUILD_TESTS=OFF -DDNNL_BUILD_EXAMPLES=OFF
ninja -C build/onednn-ze dnnl

cd rt
source /opt/intel/oneapi/setvars.sh
make attn-bins        # D128/D64 nGEN binaries from third_party/cheapattention-intel
make kernels          # ocloc: rt/build/kernels/pack_dg2.bin
make -j               # build/rt, build/pack_test, build/attn_test
```

## Run

```bash
source /opt/intel/oneapi/setvars.sh

# design point: 3 cards, S=32768, 50 resident layers, 1 layer measured
./build/rt --cards 3 --seq 32768 --layers 1 --steps 1 --resident 50 --warmup 1

# quick variant: 4 resident layers with the design's 26.5% cache hit
./build/rt --cards 3 --seq 32768 --layers 2 --steps 1 --resident 4 --cache-gib 0.6 --warmup 1

# correctness: P=1 vs P=3, bitwise (the QKV A2A codec is on by default)
./build/rt --cards 1 --seq 4096 --layers 1 --steps 1 --resident 1 --warmup 1 --out /tmp/c1
./build/rt --cards 3 --seq 4096 --layers 1 --steps 1 --resident 1 --warmup 1 --out /tmp/c3
python3 test/compare.py /tmp/c1/y_p1.bin /tmp/c3/y_p3.bin

# codec-off reference for that A/B (must be bitwise identical to the default path)
RT_QKV_CINFBA=0 ./build/rt --cards 3 --seq 4096 --layers 1 --steps 1 --resident 1 --warmup 1 --out /tmp/c3_off
python3 test/compare.py /tmp/c3/y_p3.bin /tmp/c3_off/y_p3.bin
```

Useful flags: `--vram`, `--cache-gib`, `--chunk`, `--attn-segments` (default 4 —
4 independent key-range partials reduced by `attn_combine`; `1` = the single
`whole` dispatch, compat/A-B only), `--weight-scale`, `--input-scale`, `--out`, `--bins`,
`--attn-bins`; the QKV-only A2A cinfba codec is on by default, and
`--no-qkv-cinfba` (or `RT_QKV_CINFBA=0`) disables it.
Diagnostics (env): `RT_QKV_CINFBA=0` (disable the default-on QKV codec),
`RT_QKV_H=59` (force one H instead of the 50×3 table; the default is the table from the
real histograms),
`RT_QKV_HIST=1` (research QKV exponent histograms, see `RESEARCH_a2a_cinfba.md` §3),
`RT_ADALN_CINFBA=1` (force the cinfba-12 AdaLN cache when GPU decode is disabled; the
default GPU decode path enables cinfba itself),
`RT_ADALN_VEC=1` (optional 8-wide f32-table norm/gate kernels, default off; GPU decode
forces them; saves ~50 ms/step, bitwise),
`RT_ADALN_GPU_DECODE=1` (default on: host encode + GPU decode-to-table, per-step active-row
cinfba package + per-layer decode, forces the vectorized f32 norm/gate kernels, implies
cinfba; set `0` to disable and fall back to the bf16 cache + host f32 table unless
`RT_ADALN_CINFBA=1`),
`RT_ADALN_GPU_ENCODE=1` (experimental GPU encoding of the bf16 cache after precompute; the
simple per-layer transfer is currently slower than the host encoder; default off; with the
default GPU decode this runs GPU encode+GPU decode, set `RT_ADALN_GPU_DECODE=0` to isolate),
`RT_DUMP_ADALN_CACHE=<path>` (write the raw bf16 AdaLN cache + `.json` geometry),
`RT_ADALN_DUMP_ONLY=1` (exit after the AdaLN precompute/compression),
`RT_ADALN_CACHE_ONLY=1` (exit after checkpoint release with the AdaLN cache resident),
`RT_DUMP_STAGE=1`, `RT_DEBUG_GEMM=1`, `RT_TRACE=1`,
`RT_ATTN_SCHEME=chain` (the old first/middle/middle/last chain, A/B only),
`RT_ATTN_BARRIER=0` (drop the inter-segment barrier — only meaningful with
`chain`, and the result is then not reproducible), `--dump-planes`,
`--dump-inter`.
VAE / FFN diagnostics (`VAE_SKIP`, `VAE_JIT_*`, `VAE_NORM_SEQ`, `VAE_SLEEP_US`,
`RT_GEMM_RANGE_BARRIER`, …) are also environment variables, default off; the full
index is in [`SUSPECT_vae_ffn_staleness.md`](SUSPECT_vae_ffn_staleness.md) §5.
VAE decode path switches (A/B): `VAE_ATTN=d128` (padded D128 instead of the default
D64), `VAE_PAD=pack` (old qkv + pack kernels instead of the direct-to-plane pads),
`VAE_NORM_VEC=0` (scalar-store norm), `RT_FFN1_TOKEN=0` (disable the tail-pass w1
token). VAE image cache: `--vae-image PATH` / `VAE_IMAGE=<path>`; `RT_VAE_CHECKSUM=1`
verifies the stored payload checksum on load.

**INT8-QK attention research dump.** `QK8_DUMP_DIR=<base>` with
`QK8_DUMP_LAYERS=0,1` (or `QK8_DUMP_LAYER=0`) and optional
`QK8_DUMP_STEPS=0,1` (or `QK8_DUMP_STEP=0`; unset = every step) makes the real
path write, for each selected `(step, layer, card)`,
`<base>/stepSSS_layerLLL_cardC/{q,k,v,o}_planes.bin` plus `meta.json`.  The q/k/v
files are the packed bf16 attention planes the kernel reads after
`h2d_qkv(layer)`; o is the bf16 output plane after attention.  Layout, token
ranges and head mapping follow the spec at
[`../cheapattention-intel-xe_hpg/qk8/H3_QK8_DUMP_SPEC.md`](../cheapattention-intel-xe_hpg/qk8/H3_QK8_DUMP_SPEC.md).
Only the selected layers need to run, e.g.:

```bash
QK8_DUMP_DIR=/path/to/h3_dump QK8_DUMP_LAYERS=0,1 QK8_DUMP_STEPS=0,1 \
  ./build/rt --real --cards 3 --resident 2 --blocks 2 --nsteps 2 --step 0 \
  --real-out /tmp/qk8_real_out
```

## Measured (3 × A750, 8 GiB, S=32768, 1 layer)

Per-card breakdown (card 0/1/2, ms/layer), `--resident 50` (design config, cache
hit 14.5 %, 494 MB/layer fetched from host), median of 3 runs.  This config runs
a single layer after a warmup of the *same* layer, so its fetch row re-fetches a
warm range — see the 50-distinct-layer table below for the steady state:

| op | `--attn-segments 1` (whole) | `--attn-segments 4` (default) |
|---|---:|---:|
| fetch weights (host -> VRAM) | 75.2 | 73.4 |
| QKV GEMM + cast | 38.8 | 38.8 |
| pack A2A planes (GPU) | 3.5 | 3.5 |
| D2H QKV (tx) | 29.4 | 29.4 |
| rendezvous wait | 1.3 | 2.6 |
| H2D QKV (rx) | 34.0 | 34.0 |
| attention | 169.6 | **149.4** |
| O A2A (d2h + wait + h2d) | 10.4 + 1.1 + 11.8 | 10.4 + 0.2 + 11.8 |
| out GEMM + cast | 12.7 | 12.7 |
| FFN (gate/up, silu, down) | 75.2 | 75.1 |
| **layer (mean over cards)** | **466.3** | **442.2** |
| **layer (max over cards)** | **470.9** | **447.0** |
| **50-layer step** | **23.55 s** | **22.35 s** |
| **30 steps** | **11.77 min** | **11.17 min** |

The default attention is 4 independent 256-tile partials (`prod_first_uc.bin`
dispatched 4× into 4 checkpoint slots, no ordering between them) plus one
`attn_combine` pass per head that reduces them (`kernels/pack.cl`): 5.6 ms/layer
of extra traffic for 4 slots read once (1.3 GB/layer at 236 GB/s).  It is
deterministic (3 runs give a byte-identical `y_p3.bin`) and it is 11.4 ms/layer
faster than the chained variant (`RT_ATTN_SCHEME=chain`: attn 160.8, layer 453.9
mean / 458.6 max, 30 steps 11.47 min) and 24 ms faster than one `whole`
dispatch.  Segment counts 4 and 8 measure the same (attn 149.1 vs 149.4); 2 is
worse (154.6) because an 8 MiB K/V window per segment no longer fits the cache
well.  4 stays the design point — it is the 4 MiB-per-segment H2D granularity
D3 wants.

The design's P=3 number is 402.4 ms/layer (+5 % = 422.5), 10.64 min/30 steps.
If the model's R is made consistent with the v1 rule (TX and RX serialised, the
same assumption as its own §3.2 note) the predicted layer is
`271 + (131 + 629 MB / 6.5 GB/s) = 499 ms`; the runtime is at 442–471 ms because
the A2A copies actually run at 7–14 GB/s, not 6.5.
The gap is almost exactly the copy side: the model's R (131.1 ms) assumes a
full-duplex link and only counts RX, while this version serialises TX and RX
(29.4 + 34.0 + 22.2 = 85.6 ms) and fetches 494 MB instead of 428 MB (lower cache
hit, see below).  C itself is ~290 ms vs the model's 271 ms; the attention is
now 149 ms, i.e. **faster than the 4-segment rate the model assumes** (161 ms).

**That "serialised TX/RX" is not a scheduling bug — the card cannot do better**
(measured 2026-12-08, [`TODO_03_txrx_overlap.md`](TODO_03_txrx_overlap.md)):
d2h and h2d on separate queues, or shader-vs-blitter, or 2 MiB vs 152 MiB chunks
are all exactly additive, and two same-direction copies are additive too, while
`d2d` runs at 207 GB/s.  The per-card host path is one ~10.5 GB/s budget shared
by both directions (three cards at once each still get 10.5), so the A2A copy is
already within 3.7 ms of its floor (85.4 measured vs 81.7 at 10.79/9.80 GB/s).
The fetch is the one copy that is *not* at the floor: a layer that was never
fetched before costs **80–90 ms (5.5–6.2 GB/s) for 494 MB** — pinning the source
(`RT_PIN_GIB`) gives 53 ms / 9.6 GB/s, i.e. **−33 ms per layer (−6.9 %)**, the
largest measured win left on the copy side.  Per-layer fetch averages are very
sensitive to which range is being fetched (the same 1-layer config measures
54.9 ms when the measured layer repeats the warmup fetch, 86–92 when it does
not), so A/B this with `--warmup 0` and distinct layers.

### Design point in steady state: 50 distinct layers

`--cards 3 --seq 32768 --layers 50 --steps 1 --resident 50 --warmup 0`, so every
layer fetches a range that was not touched before.  Both columns are the *same
binary* with only `RT_NO_PIN_RING` changed, so the delta is the ring and nothing
else (the table above is an older single-layer snapshot taken with a different
build and config; it is not directly comparable to this one):

| op (ms/layer) | pageable + THP | pinned ring |
|---|---:|---:|
| fetch weights | 91.6 | **52.1** |
| norm1/norm2 + adaLN | 1.7 | 1.7 |
| QKV GEMM | 33.9 | 33.9 |
| QK-RMSNorm + RoPE | 2.4 | 2.4 |
| pack A2A planes | 3.5 | 3.5 |
| D2H QKV | 29.3 | 29.3 |
| rendezvous wait | 1.0 | 2.8 |
| H2D QKV | 34.1 | 34.0 |
| attention (incl. the O d2h, hidden) | 149.3 | 149.5 |
| O A2A (d2h + wait + h2d) | 0.3 + 0.1 + 11.9 | 0.4 + 0.1 + 11.9 |
| out GEMM | 12.9 | 13.2 |
| FFN | 68.5 | 68.2 |
| gated residuals | 2.8 | 2.8 |
| **layer (max over cards)** | **441.2** | **405.5** |
| **50-layer step** | **22.06 s** | **20.27 s** |
| **30 steps** | **11.03 min** | **10.14 min** |

**−35.8 ms/layer (−8.1 %)**.

* The O-direction d2h row is small because those copies now run inside
  `attention`: each pair of heads' O planes goes to the peers' host staging while
  the next pair's partials run on the XMX, hiding 10.8 ms of copy (attention
  150.1 → 149.5, d2h 10.4 → 0.4).
* The ring is 2 × 494 MB of *host* memory per card (no VRAM), on by default
  (`RT_NO_PIN_RING=1` falls back to the pageable path).  A host thread copies
  layer l+1's miss window into it while `attention` runs — the one long phase
  with no host traffic; issuing that copy right after the fetch instead puts it
  next to the qkv GEMM and the A2A copies and costs +10 ms qkv / +8 ms h2d on this
  DRAM-bound machine (the 8-layer point measures 501 ms that way vs 476 ms).  The
  producer takes 72–86 ms per layer on one core, the fetch lands at the 9.6 GB/s
  pinned ceiling, and the mean ring wait over 50 layers is 1.2–1.7 ms — only the
  first fill shows.
* Both columns also include the QKV/FFN work below (the GEMM writes bf16 instead
  of f32 + a cast kernel), so they are ~15 ms lower than the `--layers 1`
  snapshot at the top, which predates it.

The 50-layer output is **bitwise identical** to the pageable path (352 MB), the
O-overlap switch is bitwise identical on/off, and the P=1/P=3 A2A planes are
unchanged (`test/compare_planes.py`).

**Against the v4 model's P=3 prediction** (now that the layer is a complete H3
block): model `C+R = 402.4 ms` + 5 % = 422.5; measured **405.2 ms**, i.e. 0.7 %
off the floor and 4 % under the planning number.  The two halves err in opposite
directions — C is +3.7 ms because the model does not price pack/QK-RoPE/norm/
residual (10.3 ms of work, offset by an 11.8 ms faster attention), and R is
−3.8 ms because the pinned fetch and the hidden O d2h are worth more than the
full-duplex assumption the model makes for QKV.  Full table:
[`RECONCILE_v4_model.md`](RECONCILE_v4_model.md).

Sweep (same config, `--resident 4 --cache-gib 0.6`, i.e. the design's 26.5 %
hit, measured with the single-dispatch `whole` kernel):

| P | layer ms | 30 steps min | v4 model layer | v4 model 30 steps |
|---:|---:|---:|---:|---:|
| 1 | 934.8 | 23.37 | — | — |
| 2 | 589.7 | 14.74 | 569.2 | 14.30 |
| 3 | 451.2 | 11.28 | 422.5 | 10.64 |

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
* `--dump-planes` — after the host-staged A2A, every head's Q/K/V plane and the
  O planes are **bitwise identical** to a P=1 run (verified for all 56 heads,
  `test/compare_planes.py`).
* End to end, one layer at S=4096/8192/32768 with the same seed and weights:
  **P=1 and P=3 outputs are bitwise identical** (`test/compare.py`), including
  the full-size run (176,160,768 values).
* Three runs of the design point (`--attn-segments 4`, P=3, S=32768) produce a
  **byte-identical `y_p3.bin`** — the whole runtime, not just the kernel, is
  reproducible across processes.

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
  half-written accumulator (see the v1.x experiments).  The real-input path hit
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

## v1.x experiments (measured, mostly negative)

1. **4-segment attention** (`--attn-segments 4`): **fixed, and the default.**
   The old code was non-deterministic because two kernel dispatches on one
   Level Zero command list are not ordered against each other: `middle`/`last`
   start by loading the fp32 O accumulator and the m/l checkpoint that the
   previous segment stored, and during the dispatch overlap some workgroups read
   a half-written one.  At S=8192 (128 workgroups) that corrupts 24–34 of the
   128 query blocks by up to ~50 % of the value, differently on every run.  The
   fix is a `zeCommandListAppendBarrier` between the segments (and between
   heads, which reuse the same checkpoint buffer) plus dropping the per-head
   `fill_zero` of the checkpoint, which was dead work *and* unordered against
   the running kernels.  With the barrier, 4 segments and the `whole` kernel
   produce a **bit-identical** `o` plane (the checkpoint is exact fp32, so the
   segmented chain performs exactly the same arithmetic as one dispatch).
   Cost: the barrier removes the inter-segment overlap, attention 160.8 ms vs
   138.6 ms unbarriered and 169.6 ms for `whole` — i.e. the earlier
   "136.6 vs 160.5, -24 ms/layer" was mostly the overlap that the race was
   exploiting, and the honest win of segmenting is ~9 ms/layer (-1.9 %):
   layer 453.9 vs 466.3 ms, 30 steps 11.47 vs 11.77 min.  Getting the rest back
   needs a dependency-free split (per-segment partial O + a separate combine
   pass) — see
   [`TODO_01_attn_checkpoint.md`](TODO_01_attn_checkpoint.md) §8.
   `RT_ATTN_BARRIER=0` restores the old behaviour for A/B measurement only.
   **v1.2** then removed the dependency itself: the segments are now 4
   independent `first` dispatches, each into its own checkpoint slot, reduced by
   one `attn_combine` pass per head (`kernels/pack.cl`), so nothing has to be
   ordered and the dispatches overlap again — attention 160.8 → **149.4 ms**,
   layer 453.9 → 442.2 ms.  The reduction costs 5.6 ms/layer of extra reads
   (4 slots instead of 1) and needs 2 × segments × 16.5 MiB of checkpoint
   buffers (134 MB at S=32768, two heads ping-ponging so a head's reduce can
   overlap the next head's partials).  It is no longer bit-identical to `whole`
   (the summation order differs: ≤1 bf16 ULP), whereas the chained scheme is;
   `RT_ATTN_SCHEME=chain` keeps the bit-identical variant.
2. **Same-card compute/copy overlap** (`--overlap-fetch`): the next layer's
   weight stream (494 MB) is fetched on a second, copy-only queue (queue group
   1 on DG2) while the current layer computes, with a double-buffered
   `w_scratch`.  The fetch does disappear from the timeline (`fetch 0.0 ms`),
   but the compute slows by almost exactly the same amount (`qkv` 38.8 → 83.6
   ms when issued at the layer start; `pack`/`h2d`/`attn` absorb it when issued
   later), so the layer time is unchanged (456 → 455–461 ms).  This is the same
   "same-card copy is additive" effect the P2P research measured
   (`research/ngen_on_vulkan/P2P_CONCURRENCY.md` §11): the copy engine shares
   the memory/L3 path with compute.  With a smaller cache (2.5 GiB, 8 resident
   layers) the layer is 424 ms, but that comes from fetching less, not from
   hiding it.  The flag stays available; on hardware where the copy path is
   really separate it should pay off.
3. **VRAM is the binding constraint at 8 GiB.**  The fixed buffers (attention
   planes 456 MB, local QKV 470 MB, f32 GEMM outputs, O gather, staging) are
   3.67 GiB/card, so the static weight cache is only 3.9 GiB → 14.5 % hit and
   494 MB fetched per layer.  The design's 26.5 % assumed a 292 MiB activation
   peak; with the attention planes alone at 456 MB that is not reachable on an
   8 GiB card.  Double-buffering the weight scratch for overlap costs another
   578 MB and pushes the hit to 11.6 %.
4. **TX/RX overlap** (`test/txrx_test.cpp`, see
   [`TODO_03_txrx_overlap.md`](TODO_03_txrx_overlap.md)): **negative**.  d2h on
   the main queue + h2d on the copy-only queue is 30.5 ms vs 30.3 ms serial for
   152 MiB each way; two d2h copies are additive (29.8 vs 2 × 14.8); a shader
   copy on the compute engine hits 10 GB/s and is *also* additive against the
   blitter; `d2d` is 207 GB/s and costs nothing alongside an h2d.  The budget is
   per card (three cards at once still get 10.7 each) and it is one pipe for both
   directions, so head-level pipelining cannot help — the A2A copy is 3.7 ms from
   its floor.  The same probe prices the fetch: pageable+THP 5.5–6.2 GB/s vs
   pinned 9.6 GB/s — that became the pinned ring below (−38.5 ms/layer).

## Things the first version deliberately does not do

1. **No compute/copy overlap** (the v1 rule) — and `--overlap-fetch` exists but
   is neutral on this machine (see the experiments below).  Tx and Rx are
   serialised too, so the copy budget here is larger than the design's
   full-duplex R.
2. **The layer is now a real H3 block** (the one deliberate omission that was
   left, and the last piece needed to compare op-by-op with the model):
   `norm1·(1+scale)+shift -> QKV -> QK-RMSNorm -> 3-axis RoPE -> A2A ->
   attention -> A2A -> out -> x+gate·a`, then the same around the SwiGLU FFN.
   Cost **+6.8 ms/layer** (norm 1.7, QK-norm+RoPE 2.4, residuals 2.8), all three
   kernels bit-exact against CPU references.  Only the position ids are synthetic
   (the runtime has no packed sequence).  See
   [`TODO_06_h3_block.md`](TODO_06_h3_block.md).
3. **Attention is 4 independent 256-tile partials plus a reduce pass**
   (`--attn-segments 4`, the default, deterministic).  It is 20 ms/layer faster
   than one `whole` dispatch; the chained variant, which has to serialise the
   segments on its checkpoint, is 12 ms slower than this one.
4. **Weight streaming: pageable reservoir + a pinned staging ring.**  The 26.92
   GiB reservoir cannot be pinned (8 GiB `RLIMIT_MEMLOCK`, and one
   `zeMemAllocHost` above ~3 GiB is refused), so it stays pageable+THP and a host
   thread stages each layer's 494 MB miss window through 2 × 494 MB of pinned
   memory, one layer ahead.  That is worth **~35 ms/layer** at the current design
   point (fetch 88.4 → 51.7 ms); `RT_NO_PIN_RING=1` restores the pageable fetch.
   [`TODO_03_txrx_overlap.md`](TODO_03_txrx_overlap.md) §4 has the A/B.
5. **Cache hit is 16.0%, not 26.5%**, because this implementation's activation
   buffers (full local QKV, attention planes, O gather) are ~3.4 GiB/card versus
   the design's 292 MiB "act_peak" — the GEMM intermediates are bf16 now and the
   cache prefix is packed to 64 KiB, which bought back 1.5 points.  Chunking the
   QKV/O activations would recover most of the rest for ~1 ms.
6. **No P2P** — host staging only, as specified.
7. The oneDNN gemmstone debug print `[GEMM-BO-HOST] ...` comes from the bench
   build; filter stderr when scripting.

## Next

0. ~~Attention ABI~~ — **done**: the partials export the raw per-token
   denominator (`den`) that `finish()` normalizes with, and `attn_combine` uses
   `Σ α_j den_j[token]`.  split(2/4/8) vs `whole` = 1.01/1.01/1.02 ULP mean,
   P=1 vs P=3 bitwise at S=4096/8192/32768, `whole` unchanged bitwise, and no
   measurable cost (attn 149.9 ms, layer 441 ms).  See
   [`TODO_02_den_export.md`](TODO_02_den_export.md).  (The old "one-slot
   self-test" was invalid: `whole` and `first` have different `stateWidth` in
   the generator.)
1. **TX/RX overlap — closed, negative.**  `test/txrx_test.cpp` shows d2h+h2d is
   additive on this card whatever the queue, engine or chunk size, and the A2A
   copy is already 3.7 ms from the hardware floor (85.4 vs 81.7 ms).  Do not
   spend the day on head-level pipelining; see
   [`TODO_03_txrx_overlap.md`](TODO_03_txrx_overlap.md).
2. ~~Pinned fetch ring~~ — **done**: 2 × 494 MB per card, filled one layer
   ahead by a host thread during `attention`; fetch 88.4 → 51.7 ms at the current
   design point, output bitwise identical.  See the table above and
   [`TODO_03_txrx_overlap.md`](TODO_03_txrx_overlap.md) §4.
3. ~~Attention reduce/barriers~~ — **done, and both premises were wrong**: the
   19 per-head barriers measure 0.4 ms (the "~6 ms" was the old chained scheme),
   and the reduce (6.4 ms) does not overlap the partials.  The win came from
   overlapping the *O-direction d2h* with them: those copies are host-bound and
   the partials are XMX-bound, so 10.4 ms of d2h costs 0.4 ms and attention
   +0.1 ms.  Layer −11.7 ms together with the cache granularity below.  See
   [`TODO_05_attn_o_overlap.md`](TODO_05_attn_o_overlap.md).
4. ~~VRAM~~ — **mostly done**: the f32 intermediates are bf16 now (−0.33 GiB) and
   the cached-prefix granularity went 4 MiB → 64 KiB, which stops wasting 0.4 GiB
   of the budget (hit 14.5 → 16.0 %, fetch 494 → 485 MB).  Chunking the QKV/out
   activations for the last ~1 ms is not done and not worth it.
5. ~~GEMM de-sync~~ — **done**, and the premise was wrong: the chunked
   submit/wait costs ~0.1 ms/chunk; the 9 ms gap was the f32 intermediates and
   their cast kernels.  The GEMM now writes bf16 (round-to-nearest instead of the
   cast's truncation: max 1 ULP on the GEMM output) and the cast/silu kernels are
   vectorized.  QKV 40.0 → 33.8, FFN 75.5 → 68.2 (model 66.1), out 14.8 → 13.0,
   layer −15.2 ms.  `RT_GEMM_DST=f32` restores the old bit-exact path.  See
   [`TODO_04_gemm_cast.md`](TODO_04_gemm_cast.md).
6. **P2P** instead of host staging is still the only way to take the 85 ms A2A
   off the critical path (the P2P research showed peer pushes are hidden), but
   it is 3–5 days and high risk; the copy side is otherwise exhausted.
7. ~~H3 block~~ — **done**: pre-norm + per-row adaLN + QK-RMSNorm + 3-axis RoPE
   + gated residuals, +6.8 ms/layer, every kernel bit-exact against a CPU
   reference.  The layer is now complete, so its 405.5 ms can be put next to the
   model's C — see [`TODO_06_h3_block.md`](TODO_06_h3_block.md).

## Layout

```
rt/
  src/rt.h, rt.cpp        config, shapes, timing, logging
  src/l0.{h,cpp}          Level Zero: devices, contexts, lists, USM, kernels
  src/gemm.{h,cpp}        cinfba scheme-B matmul on oneDNN's ZE engine
  src/attn.{h,cpp}        production attention zebin dispatch
  src/weights.{h,cpp}     cinfba stream generation, reservoir, cache layout
  src/card.{h,cpp}        per-card buffers, A2A layout, the layer pipeline
  src/main.cpp            CLI, worker threads, report
  kernels/pack.cl         f32->bf16, silu-mul (both 8-wide), unshard, pack_q/k/v,
                          attn_combine, usm_copy (the TX/RX probe's shader copy)
  test/pack_ref.py        packer.py reference for pack_test
  test/attn_ref.py        fp64 attention reference for attn_test
  test/attn_test.cpp      one head through L0: determinism, fp64 band, seg vs whole
  test/attn_ck_test.cpp   one segment with an explicit checkpoint in/out (the
                          stage-by-stage replay used to localise the bug)
  test/txrx_test.cpp      can d2h and h2d overlap?  queue / engine / chunk / card
                          sweep; the measurement behind TODO_03
  test/pin_copy_test.cpp  CPU fill rate of a pinned buffer (the ring producer)
  test/h3_ops_test.cpp    rms_ada / res_gate against a CPU reference, bit for bit
  test/ck_chain.sh        replays the 4-segment chain stage by stage
  test/compare.py         bitwise output comparison
  test/compare_planes.py  per-head Q/K/V (post-A2A) and O plane comparison
```
