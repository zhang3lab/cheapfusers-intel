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
CASE=${CASE:-$ROOT/fixtures/h3/case-T2VA-sglang-5s}
STEPS_DIR=${STEPS_DIR:-$CASE/denoise_steps_37_b50}
OUT=${OUT:-$ROOT/out/t2va_sglang_p4_s49_rollout}
MODEL=${MODEL:-/mnt/dache/models/MiniMax-H3/transformer}
MODEL_VARIANT=${MODEL_VARIANT:-fl2va}
CARDS=${CARDS:-4}
NSTEPS=${NSTEPS:-49}
# Precomputed packages are the default path (TODO_14/TODO_16): the weight
# reservoir is mmap'd and page/PTE-warmed, and the 97-slot AdaLN cache skips
# the on-the-fly projections.  Set WEIGHT_PKG= or ADALN_PKG= to disable either
# and recompute it in-process.
WEIGHT_PKG=${WEIGHT_PKG-$ROOT/out/pkg_t2va_w.cinfba}
ADALN_PKG=${ADALN_PKG-$ROOT/out/pkg_t2va_a49.cinfba}
# Precomputed f16/f32 VAE weight image (4.85 GB).  First use builds it from the
# checkpoint and saves it here; later runs load it instead of reading/transposing
# the 9.7 GB safetensors.  Set VAE_IMAGE= to disable the cache.
VAE_IMAGE=${VAE_IMAGE-$ROOT/out/vae_w16.bin}
# Optional community H3 LoRA.  LORA is a safetensors path, optionally with
# :strength.  LORA_STRENGTH overrides it when set; otherwise the CLI default
# (1.0, or the path suffix) applies.  v1 accepts one adapter.  The optional
# LORA_QKV_LAYOUT / LORA_COMPUTE values are passed through when set.
LORA=${LORA-}
LORA_STRENGTH=${LORA_STRENGTH-}
LORA_QKV_LAYOUT=${LORA_QKV_LAYOUT-}
LORA_COMPUTE=${LORA_COMPUTE-}

set +u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

cd "$HERE"
make -s kernels
make -s -j"$(nproc)" build/rt

ARGS=(--real --cards "$CARDS" \
    --model "$MODEL" --model-variant "$MODEL_VARIANT" \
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
if [ -n "$LORA" ]; then
    if [ ! -f "$LORA" ]; then
        echo "run_t2va_sglang: LoRA not found: $LORA" >&2
        exit 1
    fi
    ARGS+=(--lora "$LORA")
    if [ -n "$LORA_STRENGTH" ]; then ARGS+=(--lora-strength "$LORA_STRENGTH"); fi
    if [ -n "$LORA_QKV_LAYOUT" ]; then ARGS+=(--lora-qkv-layout "$LORA_QKV_LAYOUT"); fi
    if [ -n "$LORA_COMPUTE" ]; then ARGS+=(--lora-compute "$LORA_COMPUTE"); fi
fi
exec ./build/rt "${ARGS[@]}"
