#!/usr/bin/env python3
"""Compare two `rt --dump-planes` directories head by head, bit for bit.

    python3 rt/test/compare_planes.py <dirP1> <dirP3>

The dump names encode the card (`planes_c{c}_h{h}.bin`), so the per-head files
are matched by head index.  `planes_recv` (Q/K/V after the host-staged
all-to-all, i.e. the actual kernel input) and `o` (after attention) must be
identical, so neither the attention planes nor the O planes depend on P.

`planes` is dumped *before* the all-to-all and holds only the shard this card
produced, so it is reported but not part of the pass/fail.
"""
import sys
from pathlib import Path


def heads(d, tag):
    return sorted(p for p in Path(d).glob(f"{tag}_c*_h*.bin"))


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    bad = 0
    total = 0
    for tag in ("planes", "planes_recv", "o"):
        required = tag != "planes"
        fa = {p.name.rsplit("_h", 1)[-1]: p for p in heads(a, tag)}
        fb = {p.name.rsplit("_h", 1)[-1]: p for p in heads(b, tag)}
        if not fa or set(fa) != set(fb):
            print(f"{tag}: head sets differ ({len(fa)} vs {len(fb)})")
            bad += required
            continue
        nbad = 0
        for h in sorted(fa):
            da, db = fa[h].read_bytes(), fb[h].read_bytes()
            total += 1
            if da != db:
                nbad += 1
                if nbad <= 5:
                    print(f"  {tag} head {h}: DIFFER ({len(da)} vs {len(db)} B)")
        print(f"{tag}: {len(fa)} heads, {nbad} differ"
              + ("" if required else "  (pre-A2A local shard, not checked)"))
        bad += required * nbad
    print(f"== {total} head-planes compared, {bad} differ: "
          f"{'IDENTICAL' if bad == 0 else 'MISMATCH'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
