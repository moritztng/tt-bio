#!/usr/bin/env python3
"""bxf-of3: read every sampindep lane as a BEST-OF-S grade against the width-1 reference.

`of3_cifcmp.py` compares two single structures; an S=4 leg writes four. The generous score -- the
one that gives the serving lever every benefit -- is the MINIMUM aligned RMSD over the S outputs
against the S=1 fold of the same seed, chip, tree and box. A lever only counts as a fix if that
best-of score comes down; a mean would hide a lever that fixes one draw and breaks three.

Also reports the A/B repeat check: a1 vs a2 and b1 vs b2 must be bit-identical, or the lane's chip
was not quiet and nothing in it is readable (law 1219y).

Usage: sampindep_read.py --tree <tree> --root <artifacts/bxf-of3/sampindep> [--target 9LLG_512]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

KILL_BAR_A = 0.60
SEED_FLOOR_A = 1.84


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--target", default="9LLG_512")
    o = ap.parse_args()

    tree = o.tree.resolve()
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from of3_cifcmp import read_cif_atoms
    from tt_bio.openfold3_fold import kabsch_rmsd

    def cifs(d: Path):
        return sorted(d.rglob("*.cif")) if d.is_dir() else []

    rows = []
    for lane in sorted(p for p in o.root.iterdir() if p.is_dir()):
        log = lane / "lane.log"
        if not log.is_file() or "LANE DONE" not in log.read_text():
            rows.append({"lane": lane.name, "state": "not done"})
            continue
        legs = {g: cifs(lane / g / o.target) for g in ("a1", "b1", "b2", "a2")}
        if not legs["a1"] or not legs["b1"]:
            rows.append({"lane": lane.name, "state": "no cifs for %s" % o.target})
            continue
        ref, _ = read_cif_atoms(legs["a1"][0])
        rec = {"lane": lane.name, "state": "ok", "n_atom": int(ref.shape[0]),
               "n_b1": len(legs["b1"])}
        # repeats must be bit-identical, else the chip was not quiet
        for x, y in (("a1", "a2"), ("b1", "b2")):
            if len(legs[x]) == len(legs[y]) and legs[x]:
                dev = max(float((read_cif_atoms(legs[x][i])[0]
                                 - read_cif_atoms(legs[y][i])[0]).norm(dim=-1).max())
                          for i in range(len(legs[x])))
                rec["repeat_%s_%s_max_dev_A" % (x, y)] = dev
        per = [float(kabsch_rmsd(ref, read_cif_atoms(c)[0])) for c in legs["b1"]]
        rec["per_sample_A"] = [round(v, 4) for v in per]
        rec["best_of_A"] = round(min(per), 4)
        rec["verdict"] = ("PASS" if min(per) <= KILL_BAR_A
                          else "OVER-BAR" if min(per) <= SEED_FLOOR_A else "OVER-SEED-FLOOR")
        rows.append(rec)
    print(json.dumps({"kill_bar_A": KILL_BAR_A, "seed_floor_A": SEED_FLOOR_A,
                      "target": o.target, "lanes": rows}, indent=1))


if __name__ == "__main__":
    main()
