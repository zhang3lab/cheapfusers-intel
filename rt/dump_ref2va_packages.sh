#!/usr/bin/env bash
# rt/dump_ref2va_packages.sh -- build the tagged Ref2VA weight + AdaLN packages.
#
# A weight package is ~27 GiB and the AdaLN package follows the 20-step
# Ref2VA case schedule.  Both are generated from the checkpoint, never from an
# already-loaded package.  The output headers record the ref2va variant and the
# shared model tag; sidecar `.manifest.json` files record the full recipe.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
CASE=${CASE:-$ROOT/out/case-Ref2VA-lineart}
STEPS_DIR=${STEPS_DIR:-$CASE/denoise_steps_0_b50}
MODEL=${MODEL:-/mnt/dache/models/MiniMax-H3/transformer_ref}
MODEL_VARIANT=${MODEL_VARIANT:-ref2va}
CARDS=${CARDS:-4}
NSTEPS=${NSTEPS:-20}
WEIGHT_PKG=${WEIGHT_PKG-$ROOT/out/pkg_ref2va_w.cinfba}
ADALN_PKG=${ADALN_PKG-$ROOT/out/pkg_ref2va_a20.cinfba}
DIGEST=${DIGEST-1}

set +u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

cd "$HERE"
make -s kernels
make -s -j"$(nproc)" build/rt

ARGS=(--real --cards "$CARDS" \
    --model "$MODEL" --model-variant "$MODEL_VARIANT" \
    --case "$CASE" --steps-dir "$STEPS_DIR" \
    --resident 50 --blocks 50 --nsteps "$NSTEPS" --step 0 \
    --dump-weight-pkg "$WEIGHT_PKG" --dump-adaln-pkg "$ADALN_PKG")
# RT_ADALN_DUMP_ONLY exits after the AdaLN precompute/dump, so no denoise step
# is run and no VAE is loaded.
exec env RT_ADALN_DUMP_ONLY=1 RT_PKG_DIGEST="$DIGEST" ./build/rt "${ARGS[@]}"
