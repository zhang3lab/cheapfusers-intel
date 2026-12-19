#!/usr/bin/env bash
# rt/run_t2va_sglang.sh -- SGLang MiniMax-H3 cookbook T2VA 5 s sample on rt.
#
# This is the self-feeding (rollout) run: rt reads x_in_0 from the case and
# feeds each x_out_k back as x_in_{k+1}.  It does not need a 49-step reference
# ladder.  The case fixture records the request with num_inference_steps=49,
# i.e. 49 denoising updates over 50 sigma points.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
# Model and fixture paths are not part of the release.  Override them with the
# environment variables below (the direct rt invocation uses --model / --case /
# --steps-dir and the other flags).
MODEL=${MODEL:-/mnt/dache/models/MiniMax-H3/transformer}
VAE_MODEL=${VAE_MODEL:-/mnt/dache/models/MiniMax-H3/vae}
AUDIO_VAE_MODEL=${AUDIO_VAE_MODEL:-/mnt/dache/models/MiniMax-H3/audio_vae}
FIXTURES=${FIXTURES:-$ROOT/../fixtures}
CASE=${CASE:-$FIXTURES/h3/case-T2VA-sglang-5s}
STEPS_DIR=${STEPS_DIR:-$CASE/denoise_steps_37_b50}
OUT=${OUT:-$ROOT/out/t2va_sglang_p4_s49_rollout}
CARDS=${CARDS:-4}
NSTEPS=${NSTEPS:-49}
# Optional precomputed packages (TODO_14/TODO_16): the weight reservoir is
# mmap'd and page/PTE-warmed, and the 97-slot AdaLN cache skips the on-the-fly
# projections.  They are not shipped in this release; set WEIGHT_PKG=/path and
# ADALN_PKG=/path if you have them, otherwise the runtime computes on the fly.
WEIGHT_PKG=${WEIGHT_PKG-}
ADALN_PKG=${ADALN_PKG-}
# Precomputed f16/f32 VAE weight image (4.85 GB).  First use builds it from the
# checkpoint and saves it here; later runs load it instead of reading/transposing
# the 9.7 GB safetensors.  Set VAE_IMAGE= to disable the cache.
VAE_IMAGE=${VAE_IMAGE-$ROOT/out/vae_w16.bin}

set +u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

cd "$HERE"
make -s kernels
if [ ! -f build/den/prod_whole_def.bin ] || [ ! -f build/den64/prod_whole_def.bin ]; then
    make -s attn-bins
fi
make -s -j"$(nproc)" build/rt
mkdir -p "$OUT"
if [ -n "$VAE_IMAGE" ]; then
    mkdir -p "$(dirname "$VAE_IMAGE")"
fi

ARGS=(--real --cards "$CARDS" \
    --model "$MODEL" --vae "$VAE_MODEL" --audio-vae "$AUDIO_VAE_MODEL" \
    --case "$CASE" --steps-dir "$STEPS_DIR" \
    --resident 50 --blocks 50 --nsteps "$NSTEPS" --step 0 --rollout \
    --vae-decode --real-out "$OUT")
if [ -n "$WEIGHT_PKG" ]; then
    if [ ! -f "$WEIGHT_PKG" ]; then
        echo "run_t2va_sglang: weight package not found: $WEIGHT_PKG" >&2
        exit 1
    fi
    ARGS+=(--weight-pkg "$WEIGHT_PKG")
fi
if [ -n "$ADALN_PKG" ]; then
    if [ ! -f "$ADALN_PKG" ]; then
        echo "run_t2va_sglang: AdaLN package not found: $ADALN_PKG" >&2
        exit 1
    fi
    ARGS+=(--adaln-pkg "$ADALN_PKG")
fi
if [ -n "$VAE_IMAGE" ]; then
    ARGS+=(--vae-image "$VAE_IMAGE")
fi
exec ./build/rt "${ARGS[@]}"
