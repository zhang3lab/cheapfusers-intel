#!/usr/bin/env bash
# rt/run.sh -- convenience wrapper: build kernels+runtime and run the P=3 design point.
#
#   ./run.sh                    # full 50-layer reservoir, 1 layer, 1 step (design config)
#   ./run.sh quick              # 4-layer reservoir with the design's 26.5% cache hit
#   ./run.sh check              # P=1 vs P=3 bitwise correctness at S=4096
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
set +u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
make -s kernels
if [ ! -f build/den/prod_whole_def.bin ] || [ ! -f build/den64/prod_whole_def.bin ]; then
    make -s attn-bins
fi
make -s -j"$(nproc)" build/rt
PYTHON=${PYTHON:-python3}
MODE=${1:-full}
case "$MODE" in
  overlap)
    ./build/rt --cards 3 --seq 32768 --layers 2 --steps 1 --resident 50 --warmup 1 \
        --overlap-fetch --out /tmp/rt_ovl ;;
  quick)
    ./build/rt --cards 3 --seq 32768 --layers 2 --steps 1 --resident 4 --cache-gib 0.6 \
        --warmup 1 --out /tmp/rt_quick ;;
  check)
    ./build/rt --cards 1 --seq 4096 --layers 1 --steps 1 --resident 1 --warmup 1 --out /tmp/rt_chk_p1
    ./build/rt --cards 3 --seq 4096 --layers 1 --steps 1 --resident 1 --warmup 1 --out /tmp/rt_chk_p3
    "$PYTHON" test/compare.py /tmp/rt_chk_p1/y_p1.bin /tmp/rt_chk_p3/y_p3.bin ;;
  *)
    ./build/rt --cards 3 --seq 32768 --layers 1 --steps 1 --resident 50 --warmup 1 \
        --out /tmp/rt_full ;;
esac
