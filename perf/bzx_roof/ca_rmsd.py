"""CA RMSD after Kabsch between the on and off CIFs of one xmodel_ab lever A/B (per pair, plus on-vs-on spread).

    python perf/bzx_roof/ca_rmsd.py <keep dir> <label>      # reads <label>_warm{i}-{on,off}_*.cif
"""
import glob, json, sys

import gemmi
import numpy as np


def ca(path):
    st = gemmi.read_structure(path)
    return np.array([[a.pos.x, a.pos.y, a.pos.z] for ch in st[0] for r in ch for a in r if a.name == "CA"], dtype=np.float64)


def kabsch(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    r = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    return float(np.sqrt(((a @ r - b) ** 2).sum(1).mean()))


def main(d, label):
    arms = {v: sorted(glob.glob(f"{d}/{label}_warm*-{v}_*.cif")) for v in ("on", "off")}
    on, off = ([ca(p) for p in arms[v]] for v in ("on", "off"))
    pairs = [round(kabsch(a, b), 4) for a, b in zip(on, off)]
    within = [round(kabsch(on[0], a), 4) for a in on[1:]] + [round(kabsch(off[0], b), 4) for b in off[1:]]
    print(json.dumps({"label": label, "n_ca": len(on[0]), "on_vs_off": pairs, "median": float(np.median(pairs)),
                      "within_arm": within}))


if __name__ == "__main__":
    main(*sys.argv[1:3])
