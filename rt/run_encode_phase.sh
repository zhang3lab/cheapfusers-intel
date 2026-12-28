#!/usr/bin/env bash
# run_encode_phase.sh -- native Qwen3-VL + video/image/audio VAE encode phase.
#
# Defaults use the fixed P0 test tensors and write out/phase_encode.  Append
# `--real ...` to hand off to the DiT phase in the same executable.
#
# Media-pack (P1, FFmpeg preprocessor outside rt):
#   python3 tools/h3_preprocess.py --request req.json --out media_pack
#   ./run_encode_phase.sh --media-pack media_pack --encode-out out/encode_pack
# The fixed tensor flags below are ignored when --media-pack is present.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
OUT=${OUT:-$ROOT/out/phase_encode}
CARDS=${CARDS:-4}
QWEN_REF=${QWEN_REF:-$ROOT/rt/test/ref/qwen3vl_ref2va}
QWEN_PKG=${QWEN_PKG:-$ROOT/out/qwen3vl_w.cinfba}
TEXT_ENCODER=${TEXT_ENCODER:-/mnt/dache/models/MiniMax-H3/text_encoder}
VAE=${VAE:-/mnt/dache/models/MiniMax-H3/vae}
AUDIO_VAE=${AUDIO_VAE:-/mnt/dache/models/MiniMax-H3/audio_vae}
IMAGE_PIXELS=${IMAGE_PIXELS:-$ROOT/rt/test/ref/vae_encoder/keyframe_pixels_norm.npy}
VIDEO_PIXELS=${VIDEO_PIXELS:-$ROOT/rt/test/ref/vae_encoder/video90_pixels_norm.npy}
AUDIO_WAVE=${AUDIO_WAVE:-$ROOT/rt/test/ref/audio_encoder/example1_audio.npy}

set +u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
cd "$HERE"
make -s kernels
make -s -j"$(nproc)" build/rt
exec ./build/rt --encode-phase --cards "$CARDS" --encode-out "$OUT" \
    --qwen-ref "$QWEN_REF" --qwen-pkg "$QWEN_PKG" --text-encoder "$TEXT_ENCODER" \
    --vae "$VAE" --audio-vae "$AUDIO_VAE" \
    --encode-image-pixels "$IMAGE_PIXELS" --encode-video-pixels "$VIDEO_PIXELS" \
    --encode-audio-wave "$AUDIO_WAVE" "$@"
