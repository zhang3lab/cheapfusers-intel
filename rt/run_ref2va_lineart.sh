#!/usr/bin/env bash
# rt/run_ref2va_lineart.sh -- Ref2VA + LineartAnime reference-video sample.
#
# The fixture is built by fixtures/h3/build_ref2va_{prompt,case}.py.  It uses
# transformer_ref (the Ref2VA specialist), NOT the FL2VA transformer.  v2
# packages carry the REF2VA variant tag; v1 packages are retired and FL2VA
# packages are rejected by the variant check.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
CASE=${CASE:-$ROOT/out/case-Ref2VA-lineart}
STEPS_DIR=${STEPS_DIR:-$CASE/denoise_steps_0_b50}
OUT=${OUT:-$ROOT/out/ref2va_lineart}
MODEL=${MODEL:-/mnt/dache/models/MiniMax-H3/transformer_ref}
MODEL_VARIANT=${MODEL_VARIANT:-ref2va}
CARDS=${CARDS:-4}
NSTEPS=${NSTEPS:-20}
BLOCKS=${BLOCKS:-50}
# Tagged Ref2VA packages (TODO_19).  Default to the standard paths when they
# exist; set WEIGHT_PKG= / ADALN_PKG= to force the no-package path.
if [ -z "${WEIGHT_PKG+x}" ]; then
    if [ -f "$ROOT/out/pkg_ref2va_w.cinfba" ]; then
        WEIGHT_PKG=$ROOT/out/pkg_ref2va_w.cinfba
    else
        WEIGHT_PKG=
    fi
fi
if [ -z "${ADALN_PKG+x}" ]; then
    if [ -f "$ROOT/out/pkg_ref2va_a20.cinfba" ]; then
        ADALN_PKG=$ROOT/out/pkg_ref2va_a20.cinfba
    else
        ADALN_PKG=
    fi
fi
# Shared top-level video VAE; the Ref2VA partition uses the same decoder.
VAE_IMAGE=${VAE_IMAGE-$ROOT/out/vae_w16.bin}
# Community Ref2VA LineartAnime adapter (native DIFFSYNTH_PEFT, AdaLN LoRA).
LORA=${LORA-$ROOT/../models/MiniMax-H3-loras/MiniMax-H3-LoRA-LineartAnime/model.safetensors}
LORA_STRENGTH=${LORA_STRENGTH-1.0}
LORA_QKV_LAYOUT=${LORA_QKV_LAYOUT-}
LORA_COMPUTE=${LORA_COMPUTE-}

set +u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

cd "$HERE"
make -s kernels
make -s -j"$(nproc)" build/rt

if [ -n "$WEIGHT_PKG" ] && [ ! -f "$WEIGHT_PKG" ]; then
    echo "run_ref2va_lineart: weight package not found: $WEIGHT_PKG" >&2
    exit 1
fi
if [ -n "$ADALN_PKG" ] && [ ! -f "$ADALN_PKG" ]; then
    echo "run_ref2va_lineart: AdaLN package not found: $ADALN_PKG" >&2
    exit 1
fi
if [ -z "${WEIGHT_PKG}" ]; then
    echo "run_ref2va_lineart: WARNING: no Ref2VA weight package; a 50-block full run is slow (see TODO_18/TODO_19)." >&2
fi
ARGS=(--real --cards "$CARDS" \
    --model "$MODEL" --model-variant "$MODEL_VARIANT" \
    --case "$CASE" --steps-dir "$STEPS_DIR" \
    --resident 50 --blocks "$BLOCKS" --nsteps "$NSTEPS" --step 0 --rollout \
    --vae-decode --real-out "$OUT")
if [ -n "$WEIGHT_PKG" ]; then ARGS+=(--weight-pkg "$WEIGHT_PKG"); fi
if [ -n "$ADALN_PKG" ]; then ARGS+=(--adaln-pkg "$ADALN_PKG"); fi
if [ -n "$VAE_IMAGE" ] && [ -f "$VAE_IMAGE" ]; then ARGS+=(--vae-image "$VAE_IMAGE"); fi
if [ -n "$LORA" ]; then
    if [ ! -f "$LORA" ]; then echo "LoRA not found: $LORA" >&2; exit 1; fi
    ARGS+=(--lora "$LORA" --lora-strength "$LORA_STRENGTH")
    if [ -n "$LORA_QKV_LAYOUT" ]; then ARGS+=(--lora-qkv-layout "$LORA_QKV_LAYOUT"); fi
    if [ -n "$LORA_COMPUTE" ]; then ARGS+=(--lora-compute "$LORA_COMPUTE"); fi
fi
exec ./build/rt "${ARGS[@]}"
