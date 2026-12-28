# cheapfusers-intel

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

A pure C++ / Level Zero runtime for **MiniMax-H3 FL2VA / Ref2VA** on Intel
**Xe-HPG** (tested on Arc A750): the 50-layer denoiser, the Qwen3-VL prompt and
reference encoder, the visual/audio VAE encoders and decoders, and the SGLang
T2VA / I2VA / FL2VA / Ref2VA paths.

The runtime keeps weights in host DRAM, streams cinfba-12 streams into a static
per-card cache, runs host-staged Ulysses attention, and uses oneDNN/gemmstone
for the GEMMs. Attention is the native Xe-HPG nGEN kernel; input encoding, VAE
decode, and audio VAE run entirely in the same process.

This is a source release. Model weights, the fixtures, reference `.npy`
tensors, and the optional precomputed packages are not included.

## Layout

```text
cheapfusers-intel/
├── README.md                 this file
├── build.sh                  one-shot build (oneDNN -> attention -> kernels -> rt)
├── rt/                       the runtime
│   ├── Makefile
│   ├── README.md             architecture, diagnostics and detailed notes
│   ├── REAL_INPUT.md         checkpoint, ladder, SGLang case
│   ├── PERF_*.md             VAE timing / D64-vs-D128 measurements
│   ├── src/                  C++ runtime
│   ├── kernels/              patch/GQA/VAE/Qwen/audio OpenCL kernels
│   ├── test/                 unit tests and reference tools
│   ├── tools/                media preprocess, reference and comparison helpers
│   ├── run_encode_phase.sh   native Qwen3-VL + VAE input encode
│   ├── run_t2va_sglang.sh    SGLang T2VA/FL2VA sample
│   ├── run_ref2va_lineart.sh Ref2VA sample
│   └── dump_*_packages.sh    v2 weight/AdaLN package generation
└── third_party/
    ├── oneDNN/               release/cinfba-gemmstone-rc1 (ZE + gemmstone)
    ├── cheapattention-intel/ Xe-HPG nGEN attention generator and binaries
    └── cinfba/               host-side scheme-B record layout header
```

`rt/README.md` is the full engineering reference (architecture, environment
variables, reproduction commands, measurements). The required data are
external; see [Runtime data](#runtime-data).

## Requirements

- Linux with an Intel Xe-HPG GPU (Arc A750 is the tested part).
- Intel oneAPI Base Toolkit for the Level Zero loader and `ocloc`
  (`source /opt/intel/oneapi/setvars.sh`).
- C++17 compiler, CMake, Ninja, `zlib`, and ICU (`libicu-dev`).
- Python 3 with NumPy for the reference/verification tools; FFmpeg for
  `tools/h3_preprocess.py` media packs.
- Model and fixtures: the MiniMaxAI/MiniMax-H3 FL2VA and Ref2VA checkpoints
  (`transformer/`, `transformer_ref/`, `text_encoder/`, `vae/`, `audio_vae/`),
  the Qwen3-VL weight package, and the case data.

## Build

If the working tree was cloned without dependencies:

```bash
git submodule update --init --recursive
```

Then:

```bash
source /opt/intel/oneapi/setvars.sh
./build.sh
```

`build.sh` does four things:

1. configures/builds `third_party/oneDNN` into `build/onednn-ze` with the ZE
   runtime and `ONEDNN_DEV_MODE=ON` (needed for the gemmstone kernel-override
   hook);
2. runs the nGEN attention generator to produce `rt/build/den` (D128) and
   `rt/build/den64` (D64, the VAE default);
3. compiles the patch, GQA, Qwen, VAE, VAE-encoder, and audio OpenCL kernels
   with `ocloc` into `rt/build/kernels`;
4. builds `rt/build/rt`.

Manual build is the same sequence:

```bash
cmake -S third_party/oneDNN -B build/onednn-ze -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DDNNL_GPU_RUNTIME=ZE -DDNNL_GPU_VENDOR=INTEL \
      -DONEDNN_BUILD_GRAPH=OFF -DONEDNN_DEV_MODE=ON \
      -DDNNL_BUILD_TESTS=OFF -DDNNL_BUILD_EXAMPLES=OFF
ninja -C build/onednn-ze dnnl
make -C rt attn-bins
make -C rt -j"$(nproc)" kernels
make -C rt -j"$(nproc)" build/rt
```

`ONEDNN`/`DNNL_BUILD` can be overridden if oneDNN lives elsewhere:

```bash
ONEDNN=/path/to/oneDNN DNNL_BUILD=/path/to/onednn-build \
  make -C rt -j"$(nproc)" build/rt
```

The attention generator is the prebuilt host tool in
`third_party/cheapattention-intel/xe_hpg/`. To rebuild it from the vendored
nGEN:

```bash
cd third_party/cheapattention-intel && ./build.sh
```

The native Qwen3-VL path additionally loads `gqa_whole_def.bin` from the
cheapattention release checkout (default
`/mnt/dache/cheapattention-intel-xe_hpg/release/xe_hpg/out_gqa`); set
`--qwen-gqa-bins <dir>` if that kernel lives elsewhere.

## Runtime data

The following are not part of the repository:

- MiniMax-H3 checkpoint directories `transformer/`, `transformer_ref/`,
  `text_encoder/`, `vae/`, `audio_vae/`;
- the Qwen3-VL weight package (`out/qwen3vl_w.cinfba`);
- the SGLang T2VA 5 s fixture (`case-T2VA-sglang-5s/`, including
  `denoise_steps_37_b50/`), and the I2VA / Ref2VA fixtures;
- optional LoRA adapters and precomputed weight/AdaLN packages (`*.cinfba`).

The `run_t2va_sglang.sh` path is:

```bash
cd rt
MODEL=/path/to/MiniMax-H3/transformer \
CASE=/path/to/case-T2VA-sglang-5s \
OUT=/path/to/output \
  ./run_t2va_sglang.sh
```

Defaults used by the script (all overridable):

| variable | default | meaning |
|---|---|---|
| `MODEL` | `/mnt/dache/models/MiniMax-H3/transformer` | denoiser checkpoint |
| `MODEL_VARIANT` | `fl2va` | checkpoint variant |
| `CASE` | `<repo>/fixtures/h3/case-T2VA-sglang-5s` | request/case fixture |
| `STEPS_DIR` | `$CASE/denoise_steps_37_b50` | input ladder |
| `CARDS` | `4` | A750 cards |
| `NSTEPS` | `49` | denoising steps |
| `WEIGHT_PKG` | `<repo>/out/pkg_t2va_w.cinfba` | v2 cinfba weight package |
| `ADALN_PKG` | `<repo>/out/pkg_t2va_a49.cinfba` | v2 AdaLN package |
| `VAE_IMAGE` | `<repo>/out/vae_w16.bin` | f16/f32 VAE image cache |
| `LORA` | empty | optional one-adapter LoRA path |

The first `run_t2va_sglang.sh` run creates the 4.85 GB VAE weight image in
`VAE_IMAGE`; subsequent runs load it. Set `VAE_IMAGE=` to disable the cache.
Set `WEIGHT_PKG=` / `ADALN_PKG=` to compute those tables on the fly instead of
using the default package paths. See [Generating `WEIGHT_PKG` and
`ADALN_PKG`](#generating-weight_pkg-and-adaln_pkg).

The Ref2VA path uses `run_ref2va_lineart.sh` and the `transformer_ref/`
checkpoint; the native prompt/reference encode path uses
`run_encode_phase.sh`. Both are documented in `rt/README.md`.

### Generating `WEIGHT_PKG` and `ADALN_PKG`

Both files are produced by `rt` itself with `--dump-weight-pkg` and
`--dump-adaln-pkg`. The current package format is v2: headers and sidecar
`.manifest.json` files carry the checkpoint variant, composition, shared model
tag, and per-package generation tag. `RT_ADALN_DUMP_ONLY=1` exits after the
AdaLN phase, so the same command can create the packages without running any
denoise steps. Run from `rt/` (the attention and kernel paths are relative to
it). The wrappers `dump_t2va_packages.sh` and `dump_ref2va_packages.sh`
automate the FL2VA and Ref2VA cases.

Create the 26.92 GiB cinfba weight package from the checkpoint:

```bash
cd rt
RT_ADALN_DUMP_ONLY=1 ./build/rt --real --cards 4 \
  --model /path/to/MiniMax-H3/transformer --model-variant fl2va \
  --case /path/to/fixtures/h3/case-T2VA-sglang-5s \
  --steps-dir /path/to/fixtures/h3/case-T2VA-sglang-5s/denoise_steps_37_b50 \
  --resident 50 --blocks 50 --nsteps 2 --step 0 \
  --real-out /tmp/t2va_pkg \
  --dump-weight-pkg /path/to/out/pkg_t2va_w.cinfba
```

The AdaLN package is tied to the timestep schedule. For the full 49-step T2VA
sample, generate the 97-slot package by reusing the weight package (so the
reservoir does not have to be encoded a second time):

```bash
RT_ADALN_DUMP_ONLY=1 ./build/rt --real --cards 4 \
  --model /path/to/MiniMax-H3/transformer --model-variant fl2va \
  --case /path/to/fixtures/h3/case-T2VA-sglang-5s \
  --steps-dir /path/to/fixtures/h3/case-T2VA-sglang-5s/denoise_steps_37_b50 \
  --resident 50 --blocks 50 --nsteps 49 --step 0 \
  --real-out /tmp/t2va_pkg \
  --weight-pkg /path/to/out/pkg_t2va_w.cinfba \
  --dump-adaln-pkg /path/to/out/pkg_t2va_a49.cinfba
```

Then point the run script at them:

```bash
WEIGHT_PKG=/path/to/out/pkg_t2va_w.cinfba \
ADALN_PKG=/path/to/out/pkg_t2va_a49.cinfba \
  ./run_t2va_sglang.sh
```

Notes:

- The weight package is **26.92 GiB** and is mmap'd read-only at load time; its
  generation builds that reservoir in host memory first, so allow enough RAM and
  disk. The AdaLN 97-slot T2VA package is **674 MiB**. The runtime refuses to
  build the reservoir if `MemAvailable` is too low.
- `WEIGHT_PKG` is tied to checkpoint metadata, variant, geometry, H and
  `--resident` (the package stores these and validates them). When both a
  weight package and an AdaLN package are supplied, their shared `model_tag`
  must match. `ADALN_PKG` additionally stores and validates the timestep
  schedule; a package whose timesteps are a superset of the run's is usable,
  otherwise regenerate it under the schedule you will use. A checkpoint whose
  metadata is unchanged but whose weights were replaced must also be re-encoded.
- v1 packages are no longer readable; regenerate them with the current runtime.
- The small `--nsteps 2` in the first command only keeps the AdaLN phase short.
  If you also want that 3-slot AdaLN package, add
  `--dump-adaln-pkg /path/to/out/pkg_t2va_a.cinfba` to the first command.
- Without either package the same commands simply omit
  `--weight-pkg` / `--adaln-pkg` and compute the tables in-process.

A direct `rt` invocation uses the same flags; see `rt/README.md` and
`rt/REAL_INPUT.md`. Example:

```bash
source /opt/intel/oneapi/setvars.sh
cd rt
./build/rt --real --cards 4 \
  --model "$MODEL" --vae "$VAE_MODEL" --audio-vae "$AUDIO_VAE_MODEL" \
  --case "$CASE" --steps-dir "$STEPS_DIR" \
  --resident 50 --blocks 50 --nsteps 49 --step 0 --rollout \
  --vae-decode --real-out "$OUT"
```

## Attention binaries

The runtime loads the production split-attention kernels from `rt/build/den`
(D128) and `rt/build/den64` (D64, VAE default). They are generated from
`third_party/cheapattention-intel/xe_hpg/gen_prod.cpp` and match the
`xe_hpg/out` / `xe_hpg/out_d64` sets shipped in the submodule. `make -C rt
attn-bins` regenerates both. The VAE's D64/D128 selection is `VAE_ATTN=d128`
or `pad` for the fallback; the default is D64.

## Documentation

- [`rt/README.md`](rt/README.md) — runtime architecture, environment switches,
  experiment notes, reproduction.
- [`rt/REAL_INPUT.md`](rt/REAL_INPUT.md) — real MiniMax-H3 input, SGLang T2VA
  case, timing and validation.
- [`rt/PERF_vae_time.md`](rt/PERF_vae_time.md) — VAE decode time breakdown.
- [`rt/PERF_vae_d64_vs_d128.md`](rt/PERF_vae_d64_vs_d128.md) — current
  D64/D128 VAE attention A/B.
- [`rt/TODO_14_precomputed_cinfba_packages.md`](rt/TODO_14_precomputed_cinfba_packages.md) —
  precomputed package format and cache-warm path.
- [`rt/TODO_19_package_generation_tags.md`](rt/TODO_19_package_generation_tags.md) —
  v2 package identity, variant/composition, and manifest.
- [`rt/TODO_20_self_contained_inputs.md`](rt/TODO_20_self_contained_inputs.md) —
  native prompt/reference encoding, multi-reference layout, and multi-modal
  inputs.
- [`rt/QWEN3VL.md`](rt/QWEN3VL.md) — Qwen3-VL text/vision towers and the GQA
  operator.
- [`rt/INPUT_PACK.md`](rt/INPUT_PACK.md) and
  [`rt/MEDIA_PACK.md`](rt/MEDIA_PACK.md) — input/media pack formats and the
  preprocessor.

## Third-party

- `third_party/oneDNN` — the `release/cinfba-gemmstone-rc1` branch of oneDNN
  with the cinfba 12-bit gemmstone kernel; see its `LICENSE`.
- `third_party/cheapattention-intel` — the Xe-HPG nGEN attention generator and
  prebuilt D128/D64 binaries; nGEN is vendored under its `third_party/ngen`
  (MIT), see its `README.md` and `TODO.md`.
- `third_party/cinfba` — the host-side scheme-B 12-bit record layout header
  shared by the runtime weight encoder and oneDNN's gemmstone decoder.

These submodules retain their own licenses. The runtime sources are released
under the top-level [`LICENSE`](LICENSE) (MITNC-1.0).
