#!/bin/bash
# test/ck_chain.sh <run-tag> [refdir] [bins] [S] [ck]
# Replays the 4-segment chain stage by stage, dumping state/ml/o after each
# segment.  Run it twice and diff the two directories: any difference is the
# E2 localisation of the checkpoint non-determinism.
set -e
tag=${1:?usage: ck_chain.sh <tag> [refdir] [bins] [S] [ck]}
ref=${2:-/tmp/attn8k}
bins=${3:-/tmp/prod_ablate}
S=${4:-8192}
ck=${5:-uc}
here=$(cd "$(dirname "$0")/.." && pwd)
out=/tmp/ckchain_$tag
rm -rf "$out"; mkdir -p "$out"
for s in 0 1 2 3; do
  if [ "$s" = 0 ]; then si="-"; mi="-"; else si="$out/s$((s-1)).state"; mi="$out/s$((s-1)).ml"; fi
  "$here/build/attn_ck_test" "$ref" "$bins" "$S" "$s" "$ck" "$si" "$mi" "$out/s$s"
done
echo "chain written to $out"
