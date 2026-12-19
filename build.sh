#!/usr/bin/env bash
# Build the release: oneDNN (ZE + gemmstone dev-mode), the nGEN attention
# binaries, the ocloc OpenCL kernels, and the rt executable.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
JOBS=${JOBS:-$(nproc)}
ONEDNN_DIR=${ONEDNN_DIR:-$ROOT/third_party/oneDNN}
ONEDNN_BUILD=${ONEDNN_BUILD:-$ROOT/build/onednn-ze}

if [ ! -f "$ONEDNN_DIR/CMakeLists.txt" ]; then
    echo "$ONEDNN_DIR is missing; initialize third_party or set ONEDNN_DIR" >&2
    exit 1
fi
if [ ! -d third_party/cheapattention-intel/xe_hpg ]; then
    echo "third_party/cheapattention-intel is missing; run: git submodule update --init --recursive" >&2
    exit 1
fi
if [ ! -x third_party/cheapattention-intel/xe_hpg/gen_prod ]; then
    echo "attention generator not built; building third_party/cheapattention-intel" >&2
    (cd third_party/cheapattention-intel && ./build.sh)
fi

# Level Zero / ocloc.  Silence the script if the oneAPI environment is absent;
# a system install with the same tools in PATH also works.
if [ -f /opt/intel/oneapi/setvars.sh ]; then
    set +u
    # shellcheck disable=SC1091
    source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
    set -u
fi

if [ ! -f "$ONEDNN_BUILD/src/libdnnl.so" ]; then
    cmake -S "$ONEDNN_DIR" -B "$ONEDNN_BUILD" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DDNNL_GPU_RUNTIME=ZE -DDNNL_GPU_VENDOR=INTEL \
        -DONEDNN_BUILD_GRAPH=OFF -DONEDNN_DEV_MODE=ON \
        -DDNNL_BUILD_TESTS=OFF -DDNNL_BUILD_EXAMPLES=OFF
    ninja -C "$ONEDNN_BUILD" -j "$JOBS" dnnl
fi

export ONEDNN="$ONEDNN_DIR"
export DNNL_BUILD="$ONEDNN_BUILD"

make -C rt attn-bins
make -C rt -j"$JOBS" kernels
make -C rt -j"$JOBS" build/rt

echo
echo "Build complete:"
echo "  runtime:          $ROOT/rt/build/rt"
echo "  attention bins:   $ROOT/rt/build/den, $ROOT/rt/build/den64"
echo "  OpenCL kernels:   $ROOT/rt/build/kernels"
