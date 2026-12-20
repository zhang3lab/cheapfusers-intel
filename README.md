# cheapfusers-intel

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

A pure C++ / Level Zero runtime for **MiniMax-H3 FL2VA** on Intel **Xe-HPG**
(tested on Arc A750): the 50-layer denoiser, the visual VAE decoder, the
audio-VAE decoder, and the SGLang T2VA / I2VA sample paths.

The runtime keeps weights in host DRAM, streams cinfba-12 streams into a static
per-card cache, runs host-staged Ulysses attention, and uses oneDNN/gemmstone
for the GEMMs. Attention is the native Xe-HPG nGEN kernel; VAE and audio VAE
run entirely in the same process.

This is a source release. Model weights, the T2VA/I2VA fixtures, and the
optional precomputed weight/AdaLN packages are not included.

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
│   ├── kernels/              patch/VAE/audio OpenCL kernels
│   ├── test/                 unit tests and reference tools
│   ├── tools/                reference generation / comparison helpers
│   ├── run.sh                synthetic ladder entry point
│   └── run_t2va_sglang.sh    SGLang T2VA 5 s sample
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
- C++17 compiler, CMake, Ninja, `zlib`.
- Python 3 with NumPy for the reference/verification tools.
- Model and fixtures: the MiniMaxAI/MiniMax-H3 FL2VA checkpoint
  (`transformer/`, `vae/`, `audio_vae/`) and the `fixtures/h3/` case data.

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
3. compiles the OpenCL kernels with `ocloc` into `rt/build/kernels`;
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

## Runtime data

The following are not part of the repository:

- MiniMax-H3 checkpoint directories `transformer/`, `vae/`, `audio_vae/`;
- the SGLang T2VA 5 s fixture (`case-T2VA-sglang-5s/`, including
  `denoise_steps_37_b50/`), and the I2VA fixtures;
- optional precomputed weight/AdaLN packages (`*.cinfba`).

The run script takes all paths as environment variables:

```bash
cd rt
MODEL=/path/to/MiniMax-H3/transformer \
VAE_MODEL=/path/to/MiniMax-H3/vae \
AUDIO_VAE_MODEL=/path/to/MiniMax-H3/audio_vae \
FIXTURES=/path/to/fixtures \
OUT=/path/to/output \
  ./run_t2va_sglang.sh
```

Defaults used by the script (all overridable):

| variable | default | meaning |
|---|---|---|
| `MODEL` | `/mnt/dache/models/MiniMax-H3/transformer` | denoiser checkpoint |
| `VAE_MODEL` | `/mnt/dache/models/MiniMax-H3/vae` | visual VAE |
| `AUDIO_VAE_MODEL` | `/mnt/dache/models/MiniMax-H3/audio_vae` | audio VAE |
| `FIXTURES` | `<repo>/../fixtures` | fixture root |
| `CASE` | `$FIXTURES/h3/case-T2VA-sglang-5s` | request/case fixture |
| `STEPS_DIR` | `$CASE/denoise_steps_37_b50` | input ladder |
| `CARDS` | `4` | A750 cards |
| `NSTEPS` | `49` | denoising steps |
| `WEIGHT_PKG` | empty | optional precomputed cinfba weight package |
| `ADALN_PKG` | empty | optional precomputed AdaLN package |
| `VAE_IMAGE` | `<repo>/out/vae_w16.bin` | f16/f32 VAE image cache |

The first `run_t2va_sglang.sh` run creates the 4.85 GB VAE weight image in
`VAE_IMAGE`; subsequent runs load it. Set `VAE_IMAGE=` to disable the cache.
The weight/AdaLN packages are optional: without them the runtime computes those
tables on the fly, which is slower but functional.

### Generating `WEIGHT_PKG` and `ADALN_PKG`

Both files are produced by `rt` itself with `--dump-weight-pkg` and
`--dump-adaln-pkg`. `RT_ADALN_DUMP_ONLY=1` exits after the AdaLN phase, so the
same command can create the packages without running any denoise steps. Run
from `rt/` (the attention and kernel paths are relative to it).

Create the 26.92 GiB cinfba weight package from the checkpoint:

```bash
cd rt
RT_ADALN_DUMP_ONLY=1 ./build/rt --real --cards 4 \
  --model /path/to/MiniMax-H3/transformer \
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
  --model /path/to/MiniMax-H3/transformer \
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
- `WEIGHT_PKG` is tied to checkpoint metadata, geometry, H and `--resident`
  (the package stores these and validates them). `ADALN_PKG` additionally stores
  and validates the timestep schedule; a package whose timesteps are a superset
  of the run's is usable, otherwise regenerate it under the schedule you will
  use. A checkpoint whose metadata is unchanged but whose weights were replaced
  must also be re-encoded.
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

## Third-party

- `third_party/oneDNN` — the `release/cinfba-gemmstone-rc1` branch of oneDNN
  with the cinfba 12-bit gemmstone kernel; see its `LICENSE`.
- `third_party/cheapattention-intel` — the Xe-HPG nGEN attention generator and
  prebuilt D128/D64 binaries; nGEN is vendored under its `third_party/ngen`
  (MIT), see its `README.md` and `TODO.md`.
- `third_party/cinfba` — the host-side scheme-B 12-bit record layout header
  shared by the runtime weight encoder and oneDNN's gemmstone decoder.

These submodules retain their own licenses. No top-level license has been
selected for the runtime sources in this snapshot.
