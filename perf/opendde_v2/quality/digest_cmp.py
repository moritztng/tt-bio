#!/usr/bin/env python3
"""Is a tree's OpenDDE v2 output identical to the graded arm's? Compare every CIF (rank 0 and model_1..4) per case+seed.

    digest_cmp.py REF_ARM TEST_ARM [TEST_ARM ...] [--json OUT]

Per file: byte digest and coordinate digest (atom_site x/y/z). A file whose coordinates differ gets its all-atom
Kabsch RMSD to the reference beside the case's seed floor (mean RMSD between the reference arm's own seeds, rank 0).
A sha joins graded_shas only if every compared file is coordinate-identical.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def coords(path):
    lines = Path(path).read_text().splitlines()
    cols, rows, i = [], [], 0
    while i < len(lines):
        if lines[i].startswith("_atom_site."):
            while i < len(lines) and lines[i].startswith("_atom_site."):
                cols.append(lines[i].strip())
                i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "loop_", "_")):
                rows.append(lines[i].split())
                i += 1
            break
        i += 1
    xyz = [cols.index(f"_atom_site.Cartn_{a}") for a in "xyz"]
    return np.array([[float(r[j]) for j in xyz] for r in rows])


def kabsch_rmsd(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    return float(np.sqrt(((a @ r - b) ** 2).sum(1).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("tests", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    ref = Path(a.ref)
    out = {"ref": str(ref), "ref_code_sha": (ref / "code_sha").read_text().strip(), "arms": {}}
    floors = {}
    for t in map(Path, a.tests):
        arm = {"code_sha": (t / "code_sha").read_text().strip(), "files": 0, "identical_bytes": 0,
               "identical_coords": 0, "moved": []}
        for f in sorted(t.glob("opendde_v2_results_*/structures/*.cif")):
            g = ref / f.relative_to(t)
            if not g.exists():
                continue
            arm["files"] += 1
            arm["identical_bytes"] += hashlib.sha256(f.read_bytes()).digest() == hashlib.sha256(g.read_bytes()).digest()
            x, y = coords(f), coords(g)
            if x.shape == y.shape and np.array_equal(x, y):
                arm["identical_coords"] += 1
                continue
            case = f.parent.parent.name[len("opendde_v2_results_"):]
            if case not in floors:
                rank0 = sorted(p for p in g.parent.glob(f"{case}__seed_*.cif") if "_model_" not in p.name)
                pairs = [kabsch_rmsd(coords(p), coords(q)) for p, q in itertools.combinations(rank0, 2)]
                floors[case] = float(np.mean(pairs)) if pairs else None
            arm["moved"].append({"file": f.name, "rmsd_A": kabsch_rmsd(x, y) if x.shape == y.shape else None,
                                 "seed_floor_A": floors[case]})
        arm["identical"] = arm["files"] > 0 and arm["identical_coords"] == arm["files"]
        out["arms"][str(t)] = arm
        print(f"{t.name} ({arm['code_sha'][:9]}): {arm['identical_coords']}/{arm['files']} coord-identical, "
              f"{arm['identical_bytes']} byte-identical, moved {len(arm['moved'])}")
        for m in arm["moved"]:
            print(f"  {m['file']}: {m['rmsd_A']} A vs seed floor {m['seed_floor_A']} A")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
