#!/usr/bin/env bash
# Run the fixed-tensor audio VAE encoder regressions.
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=build/audio_encoder_test
DIR=test/ref/audio_encoder
[ -x "$BIN" ] || { echo "$BIN is not built; run make build/audio_encoder_test" >&2; exit 1; }
[ -f build/kernels/audio_dg2.bin ] || { echo "audio kernels missing; run make kernels" >&2; exit 1; }

run() {
    local tag=$1 audio=$2 ref=$3
    echo "=== $tag ==="
    "$BIN" --audio "$DIR/${audio}_audio.npy" \
           --ref-mean "$DIR/${ref}_mean.npy" \
           --ref-rows "$DIR/${ref}_rows.npy"
}

run example1-cpu example1 example1_cpu
run example1-cuda example1 example1_gpu
run audio15-cpu audio15 audio15_cpu
run audio15-cuda audio15 audio15_gpu
