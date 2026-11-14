"""Structure delta of a fix arm against its base arm, with the seed floor beside it.

    <python with biotite> -I reg_struct.py BASE_DIR FIX_DIR SEED FLOOR_SEED

Top-ranked sample (upstream ranking_score; v1 OpenDDE's structures/<case>__seed_<s>.cif) per seed; heavy-atom RMSD after Kabsch, atoms paired by
(chain, residue, name). delta = base SEED vs fix SEED; floor = SEED vs FLOOR_SEED within base, or within fix when
base has no FLOOR_SEED run. FLOOR_SEED == SEED is an error: the floor would read 0.
"""
import json, sys
from pathlib import Path
import numpy as np
import biotite.structure.io.pdbx as pdbx


def top(d, seed):
    best = None
    for j in Path(d).rglob(f"seed_{seed}/predictions/*_summary_confidence_sample_*.json"):
        sc = json.loads(j.read_text())["ranking_score"]
        if best is None or sc > best[0]:
            best = (sc, j.with_name(j.name.replace("_summary_confidence_", "_")).with_suffix(".cif"))
    if best is None:  # v1 OpenDDE's layout: structures/<case>__seed_<s>.cif is the top-ranked model
        return next(Path(d).rglob(f"structures/*__seed_{seed}.cif"))
    return best[1]


def heavy(p):
    a = pdbx.get_structure(pdbx.CIFFile.read(str(p)), model=1, use_author_fields=False)
    a = a[a.element != "H"]
    return {k: x for k, x in zip(zip(a.chain_id.tolist(), a.res_id.tolist(), a.atom_name.tolist()),
                                 a.coord.astype(np.float64))}


def rmsd(p, q):
    a, b = heavy(p), heavy(q)
    k = sorted(a.keys() & b.keys())
    x = np.array([a[i] for i in k]); y = np.array([b[i] for i in k])
    x -= x.mean(0); y -= y.mean(0)
    u, _, vt = np.linalg.svd(x.T @ y)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    return float(np.sqrt(((x @ r - y) ** 2).sum(1).mean())), len(k)


base, fix, seed, floor = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
assert floor != seed, "FLOOR_SEED must differ from SEED"
b = top(base, seed)
delta, n = rmsd(b, top(fix, seed))
fd = base if any(Path(base).rglob(f"*seed_{floor}*")) else fix
fl, _ = rmsd(top(fd, seed), top(fd, floor))
print(json.dumps({"base": base, "fix": fix, "seed": seed, "atoms": n, "delta_A": round(delta, 3),
                  "seed_floor_A": round(fl, 3), "floor_from": fd, "ratio": round(delta / fl, 3)}))
