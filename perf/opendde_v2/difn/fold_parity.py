"""Structure parity of a fold ABBA written by fold_ab.sh.

usage: fold_parity.py <fab dir>

Pairs the samples of each seed of a1-base with those of a2-on and prints the
Kabsch RMSD in Angstrom over CA atoms and over all atoms.
The seed floor beside it is the CA RMSD between different seeds of the base arm.
Also checks that the repeated arms reproduced (a1 == a4, a2 == a3).
"""
import itertools
import json
import pathlib
import sys

import gemmi
import numpy as np


def load(path):
    model = gemmi.read_structure(str(path))[0]
    xyz, ca = [], []
    for chain in model:
        for res in chain:
            for atom in res:
                xyz.append(atom.pos.tolist())
                ca.append(atom.name == "CA")
    return np.asarray(xyz, np.float64), np.asarray(ca)


def rmsd(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    s[-1] *= np.sign(np.linalg.det(u @ vt))
    return float(np.sqrt(max((a * a).sum() + (b * b).sum() - 2 * s.sum(), 0.0) / len(a)))


def arm(root, name):
    """seed -> list of (xyz, ca mask), one per sample."""
    out = {}
    for f in sorted((root / name).glob("chip*/r*-s*/*.cif")):
        out.setdefault(f.parent.name.split("-s")[1], []).append(load(f))
    return out


def matched(xs, ys, sel):
    """RMSDs under the sample bijection of least total CA RMSD.

    Samples are written in confidence order, so a lever that swaps two near-tied
    ranks would otherwise be scored against the wrong sample.
    """
    ca = np.array([[rmsd(x[m], y[m]) for y, _ in ys] for x, m in xs])
    perm = min(itertools.permutations(range(len(ys))), key=lambda p: ca[range(len(xs)), p].sum())
    return [sel(xs[i], ys[j], ca[i, j]) for i, j in enumerate(perm)]


def stats(v):
    v = np.asarray(v)
    return {"n": len(v), "med": round(float(np.median(v)), 4), "mean": round(float(v.mean()), 4),
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}


root = pathlib.Path(sys.argv[1])
a1, a2, a3, a4 = (arm(root, n) for n in ("a1-base", "a2-on", "a3-on", "a4-base"))
assert a1.keys() == a2.keys() == a3.keys() == a4.keys() and a1, "arms hold different seeds"
same = lambda x, y: all(np.array_equal(p[0], q[0]) for k in x for p, q in zip(x[k], y[k]))
pairs = [r for k in a1 for r in matched(a1[k], a2[k], lambda x, y, c: (c, rmsd(x[0], y[0])))]
floor = [r for s1, s2 in itertools.combinations(sorted(a1), 2)
         for r in matched(a1[s1], a1[s2], lambda x, y, c: c)]
print(json.dumps({"fab": root.name, "ca_rmsd_A": stats([c for c, _ in pairs]),
                  "aa_rmsd_A": stats([a for _, a in pairs]), "seed_floor_ca_A": stats(floor),
                  "base_reproduced": same(a1, a4), "on_reproduced": same(a2, a3)}))
