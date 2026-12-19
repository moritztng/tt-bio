#!/usr/bin/env python3
"""Read rfn-wh-tokmm's `diag336` cell: did `tok_mm_wide` fire in a real design run, and is a repeat
of the same arm at the same seed bit-identical?

    diag_read.py --diag-base base.json --diag-wide wide.json [--cif-a DIR --cif-b DIR]

The census counts come from `TT_BIO_TOKMM_DIAG` (tt_bio/rfd4/trunk.py): keys are `<mt>x<kt>x<nt> <tag>`
where the tag is the config table that served the linear (`exact` = tok_mm_wide's, `table`, `no_spec`)
or the route it took (`min_mm` / `mm2d` / `linear`). stdlib only, so it runs anywhere.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

WIDE_SHAPES = ("44x24x192", "44x24x96")  # fc_xg, qkvg at 336 in 352, b4


def census(path):
    d = json.loads(Path(path).read_text())
    calls = d.pop("trunk_calls", 0)
    return d, calls


def ca_coords(p):
    out = []
    for line in Path(p).read_text().splitlines():
        if line.startswith("ATOM"):
            f = line.split()
            if len(f) > 6 and f[2] == "CA":
                out.append((float(f[-5]), float(f[-4]), float(f[-3])))
    return out


def rmsd(a, b):
    n = min(len(a), len(b))
    if not n:
        return None
    return math.sqrt(sum((a[i][j] - b[i][j]) ** 2 for i in range(n) for j in range(3)) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-base", required=True)
    ap.add_argument("--diag-wide", required=True)
    ap.add_argument("--cif-a")
    ap.add_argument("--cif-b")
    a = ap.parse_args()

    base, base_calls = census(a.diag_base)
    wide, wide_calls = census(a.diag_wide)
    print(f"trunk calls: base {base_calls}, wide {wide_calls}")
    keys = sorted(set(base) | set(wide), key=lambda k: -max(base.get(k, 0), wide.get(k, 0)))
    print(f"{'shape / tag':28s} {'base':>9s} {'wide':>9s}")
    for k in keys:
        print(f"{k:28s} {base.get(k, 0):9d} {wide.get(k, 0):9d}")

    fired = sum(wide.get(f"{s} exact", 0) for s in WIDE_SHAPES)
    seen = sum(v for k, v in wide.items()
               if k.split()[0] in WIDE_SHAPES and k.split()[1] in ("exact", "table", "no_spec"))
    print(f"\ntok_mm_wide served {fired} of the {seen} linears at {' / '.join(WIDE_SHAPES)} in the wide arm")
    if seen == 0:
        print("  -> the design never runs these shapes: the lever is inert and the trunk-call ABBA "
              "measured a configuration the design does not use.")
    elif fired == 0:
        print("  -> the shapes are there but the exact table never served them: a key or route mismatch.")
    else:
        print("  -> the lever fires in the design path: whether its device saving reaches the design's "
              "wall is a question for a paired whole-design ABBA (pair_run.sh), not for this census.")

    if a.cif_a and a.cif_b:
        fa = sorted(Path(a.cif_a).glob("*.cif"))
        print()
        for pa in fa:
            pb = Path(a.cif_b) / pa.name
            if not pb.exists():
                continue
            ca, cb = ca_coords(pa), ca_coords(pb)
            r = rmsd(ca, cb)
            same = pa.read_bytes().split(b"_entry.time")[-1] == pb.read_bytes().split(b"_entry.time")[-1]
            print(f"{pa.name:44s} n_CA={len(ca):4d} CA RMSD={r:7.3f} A  identical_after_header={same}")


if __name__ == "__main__":
    main()
