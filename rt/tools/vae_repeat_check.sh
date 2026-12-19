#!/bin/sh
# vae_repeat_check.sh -- the M4 reproducibility gate: one binary, two runs, byte-identical.
#
#   rt/tools/vae_repeat_check.sh build/vae_m4_test <vae_dir> <x_out_48.npy> [ncards] [workdir]
#
# Runs the full 192-frame decode twice and `cmp`s pixels_rt.npy + pixels_rt_fp32.npy.
# Exit 0 iff both are identical.  One run is ~40 s wall / 640 MB of output on the
# 3-card box, so the two runs are ~1.5 min; the outputs are deleted unless
# VAE_KEEP=1.  Background: RESEARCH_vae_decode.md §16.10 (2026-12-13).
#
# The test binary loads build/kernels/* relative to the cwd, so the script cd's to
# rt/ (its parent dir) and resolves the arguments to absolute paths first.
set -eu

if [ $# -lt 3 ]; then
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi

bin=$1 vae=$2 npy=$3 ncards=${4:-3} work=${5:-}

here=$(cd "$(dirname "$0")/.." && pwd)   # rt/
bin=$(cd "$(dirname "$bin")" && pwd)/$(basename "$bin")
vae=$(cd "$vae" && pwd)
npy=$(cd "$(dirname "$npy")" && pwd)/$(basename "$npy")
[ -f "$bin" ] || { echo "[repeat] no binary: $bin" >&2; exit 2; }
[ -f "$npy" ] || { echo "[repeat] no latent file: $npy" >&2; exit 2; }
[ -d "$vae" ] || { echo "[repeat] no vae dir: $vae" >&2; exit 2; }
if [ -z "$work" ]; then
    work=$(mktemp -d /tmp/vae_repeat.XXXXXX)
else
    mkdir -p "$work"
    work=$(cd "$work" && pwd)
fi
mkdir -p "$work/a" "$work/b"
cd "$here"

echo "[repeat] binary $bin"
echo "[repeat] $ncards card(s), outputs under $work"
"$bin" "$vae" "$npy" "$work/a" "$ncards"
"$bin" "$vae" "$npy" "$work/b" "$ncards"

ok=1
# audio_rt.npy only exists when VAE_AUDIO_DIR / VAE_AUDIO_LATENTS are set (M4-C)
for f in pixels_rt.npy pixels_rt_fp32.npy audio_rt.npy; do
    [ -f "$work/a/$f" ] || continue
    if cmp -s "$work/a/$f" "$work/b/$f"; then
        printf '[repeat] %-20s IDENTICAL  sha256 %s\n' "$f" "$(sha256sum "$work/a/$f" | cut -d' ' -f1)"
    else
        a_sz=$(wc -c < "$work/a/$f")
        b_sz=$(wc -c < "$work/b/$f")
        if [ "$a_sz" != "$b_sz" ]; then
            printf '[repeat] %-20s DIFFERS    size %s vs %s bytes\n' "$f" "$a_sz" "$b_sz"
        else
            printf '[repeat] %-20s DIFFERS    %s of %s bytes\n' "$f" \
                "$(cmp -l "$work/a/$f" "$work/b/$f" | wc -l)" "$a_sz"
        fi
        ok=0
    fi
done

if [ "$ok" = 1 ]; then
    echo "[repeat] PASS (same binary, two runs, byte-identical)"
else
    echo "[repeat] FAIL (same binary, two runs, output differs -- see RESEARCH §16.10)"
fi

if [ "${VAE_KEEP:-0}" = 1 ]; then
    echo "[repeat] kept $work"
else
    rm -rf "$work"
fi
[ "$ok" = 1 ]
