#!/usr/bin/env python3
"""Does a fold reproduce across fresh processes and cards? Reads this row's bench.jsonl records and
compares, per (arm, complex, seed), the coordinate digest and the md5 of every CIF written.

    repro_check.py out/run1            # all arms, all seeds, grouped by (arm, input, seed)

A (complex, seed) folded on more than one chip must give ONE digest and ONE CIF md5 set. Anything else
is the defect this row grades: output that depends on which card ran it.
"""
from __future__ import annotations
import json, sys
from collections import defaultdict
from pathlib import Path


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "out/run1")
    recs = [json.loads(l) for f in root.rglob("bench.jsonl") for l in f.read_text().splitlines()]
    reps = [r for r in recs if r.get("ev") == "rep"]
    by = defaultdict(list)
    for r in reps:
        by[(r["arm"], r["input"], r["seed"])].append(r)
    multi = {k: v for k, v in by.items() if len({r["chip"] for r in v}) > 1}
    bad = []
    for k, v in sorted(multi.items()):
        digs = {r["digest"] for r in v}
        cifs = {tuple(r.get("cifmd5") or ()) for r in v}
        chips = sorted({r["chip"] for r in v})
        ok = len(digs) == 1 and len(cifs) == 1
        print(f"{'OK  ' if ok else 'DIFF'} {k[0]:7s} {k[1]} seed {k[2]} chips {chips} "
              f"coords {sorted(digs)} cif {sorted(cifs)}")
        if not ok:
            bad.append(k)
    print(f"\n{len(multi)} (arm, complex, seed) folded on more than one chip; {len(bad)} differ.")
    if not multi:
        print("nothing cross-chip to compare yet")
        return 2
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
