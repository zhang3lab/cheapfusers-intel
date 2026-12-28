#!/usr/bin/env bash
# rt/dump_t2va_packages.sh -- regenerate the FL2VA T2VA weight/AdaLN packages (v2).
#
# The active v1 packages are no longer readable.  This rebuilds:
#   out/pkg_t2va_w.cinfba     26.92 GiB weight package
#   out/pkg_t2va_a.cinfba     3-slot (2-step) AdaLN package
#   out/pkg_t2va_a49.cinfba   97-slot (49-step) AdaLN package
# The 49-slot package is built from the new weight package, not by rebuilding
# the reservoir.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
CASE=${CASE:-$ROOT/fixtures/h3/case-T2VA-sglang-5s}
STEPS_DIR=${STEPS_DIR:-$CASE/denoise_steps_37_b50}
MODEL=${MODEL:-/mnt/dache/models/MiniMax-H3/transformer}
MODEL_VARIANT=${MODEL_VARIANT:-fl2va}
CARDS=${CARDS:-4}
WEIGHT_PKG=${WEIGHT_PKG-$ROOT/out/pkg_t2va_w.cinfba}
ADALN_2STEP_PKG=${ADALN_2STEP_PKG-$ROOT/out/pkg_t2va_a.cinfba}
ADALN_49STEP_PKG=${ADALN_49STEP_PKG-$ROOT/out/pkg_t2va_a49.cinfba}
DIGEST=${DIGEST-1}

set +u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u

cd "$HERE"
make -s kernels
make -s -j"$(nproc)" build/rt

COMMON=(--real --cards "$CARDS" \
    --model "$MODEL" --model-variant "$MODEL_VARIANT" \
    --case "$CASE" --steps-dir "$STEPS_DIR" \
    --resident 50 --blocks 50 --step 0)

# weight + 2-step (3-slot) AdaLN, from the checkpoint
env RT_ADALN_DUMP_ONLY=1 RT_PKG_DIGEST="$DIGEST" ./build/rt "${COMMON[@]}" \
    --nsteps 2 \
    --dump-weight-pkg "$WEIGHT_PKG" \
    --dump-adaln-pkg "$ADALN_2STEP_PKG"

# 49-step (97-slot) AdaLN, reusing the new weight package
env RT_ADALN_DUMP_ONLY=1 RT_PKG_DIGEST="$DIGEST" ./build/rt "${COMMON[@]}" \
    --nsteps 49 \
    --weight-pkg "$WEIGHT_PKG" \
    --dump-adaln-pkg "$ADALN_49STEP_PKG"
