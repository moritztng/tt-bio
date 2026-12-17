"""Is the test arm's DockQ loss a sample-RANKING reshuffle rather than worse structures?

For every paired fold, fit the test arm's kept pose (rank 0) onto each of the base arm's five poses and report
which base rank it lands closest to.  If the nearest base pose is usually a lower-ranked one, the two arms draw
the same five structures and only disagree about which to keep, so the top-pose metrics move while every
sample-averaged metric stays flat.

    python perf/bzg_kl_t1/rank_shuffle.py <base_run_dir> <test_run_dir>
"""
import json
import sys
from pathlib import Path

import gemmi
import numpy as np


def ca_map(path):
    """{(chain, seqid, icode): CA position} for the first model, polymers only."""
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_ligands_and_waters()
    out = {}
    for ch in st[0]:
        for res in ch:
            at = res.find_atom("CA", "*")
            if at is not None:
                out[(ch.name, res.seqid.num, res.seqid.icode)] = at.pos.tolist()
    return out


def rmsd(a, b):
    """CA RMSD after the best rigid fit of a onto b."""
    ac, bc = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ac).T @ (b - bc))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt((((a - ac) @ R - (b - bc)) ** 2).sum(1).mean()))


def poses(rep):
    d = Path(rep["struct_dir"])
    name = rep["input"]
    files = [d / f"{name}.cif"] + [d / f"{name}_model_{k}.cif" for k in range(1, 5)]
    return [ca_map(f) for f in files if f.is_file()]


def reps(run):
    out = {}
    for f in Path(run).rglob("bench.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("ev") == "rep" and not r.get("err") and r.get("struct_dir"):
                out[(r["input"], r["seed"])] = r
    return out


def main():
    base, test = reps(sys.argv[1]), reps(sys.argv[2])
    keys = sorted(set(base) & set(test))
    hits = [0] * 5
    rows = []
    for k in keys:
        bp, tp = poses(base[k]), poses(test[k])
        if not bp or not tp:
            continue
        t0 = tp[0]
        ds = []
        for p in bp:
            common = sorted(set(p) & set(t0))
            if not common:
                ds.append(float("nan"))
                continue
            ds.append(rmsd(np.array([t0[c] for c in common]), np.array([p[c] for c in common])))
        j = int(np.nanargmin(ds))
        hits[j] += 1
        rows.append((k, j, ds[j], ds[0]))
        print(f"{k[0]} s{k[1]}: nearest base rank {j} at {ds[j]:.3f} A, vs base rank 0 {ds[0]:.3f} A"
              f"  [{' '.join(f'{d:.2f}' for d in ds)}]")
    n = len(rows)
    print(f"\nfolds {n}; test rank-0 nearest to base rank: " +
          ", ".join(f"{i}:{h}" for i, h in enumerate(hits)))
    if n:
        print(f"kept the same pose (nearest is base rank 0): {hits[0]}/{n} = {100 * hits[0] / n:.1f} %")
        print(f"median RMSD to the nearest base pose: {np.median([r[2] for r in rows]):.3f} A; "
              f"to base rank 0: {np.median([r[3] for r in rows]):.3f} A")


if __name__ == "__main__":
    main()
