#!/usr/bin/env bash
# Run the fixed-tensor video VAE encoder regressions.
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=build/vae_encoder_test
DIR=test/ref/vae_encoder
CARDS=${CARDS:-4}
[ -x "$BIN" ] || { echo "$BIN is not built; run make build/vae_encoder_test" >&2; exit 1; }
[ -f build/kernels/vae_enc_dg2.bin ] || { echo "encoder kernels missing; run make kernels" >&2; exit 1; }

run() {
    local tag=$1 pixels=$2 ref=$3
    echo "=== $tag (P=$CARDS) ==="
    "$BIN" --pixels "$DIR/${pixels}_pixels_norm.npy" \
           --ref "$DIR/${ref}_latent.npy" \
           --ref-moments "$DIR/${ref}_moments.npy" --cards "$CARDS"
}

run keyframe-cpu keyframe keyframe_cpu
run video22 video22 video22
run video90 video90 video90
# CUDA keyframe reference; optional (it is larger than the CPU/CUDA spread).
if [ "${WITH_GPU_KEYFRAME:-0}" = 1 ]; then
    run keyframe-gpu keyframe keyframe_gpu
fi
