"""Inter-residue bond-length error (O3'-P, C-N) binned by distance from the model centroid, per arm.

quality's bond_radial metric (the brief's bar: within 2x of A100 at 80-120 A) on arbitrary run dirs:
    <python with gemmi> -I bond_radial.py ARM=DIR [ARM=DIR ...]
Each DIR is searched recursively for *_sample_*.cif. A narrow encoding of absolute position gives an error that grows
with radius; arithmetic noise inside the network does not.
"""
import glob, sys
import gemmi
import numpy as np

EDGES = [0, 10, 20, 30, 40, 60, 80, 120]


def pairs(p):
    st = gemmi.read_structure(p); st.setup_entities()
    c = np.array([a.pos.tolist() for ch in st[0] for r in ch for a in r]).mean(0)
    out = []
    for ch in st[0]:
        res = list(ch)
        for r, nxt in zip(res, res[1:]):
            for k, n2, ideal in (("O3'", "P", 1.607), ("C", "N", 1.329)):
                if r.find_atom(k, "*") and nxt.find_atom(n2, "*"):
                    a, b = r[k][0].pos, nxt[n2][0].pos
                    m = np.array([(a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2])
                    out.append((np.linalg.norm(m - c), a.dist(b), ideal))
    return np.array(out)


for spec in sys.argv[1:]:
    arm, d = spec.split("=", 1)
    fs = sorted(glob.glob(f"{d}/**/*_sample_*.cif", recursive=True))
    if not fs:
        print(arm, "no files"); continue
    D = np.concatenate([pairs(f) for f in fs]); err = D[:, 1] - D[:, 2]
    row = []
    for lo, hi in zip(EDGES, EDGES[1:]):
        m = (D[:, 0] >= lo) & (D[:, 0] < hi)
        if m.sum() > 20:
            row.append("%d-%d %.3f n%d" % (lo, hi, np.sqrt((err[m] ** 2).mean()), m.sum()))
    print(arm, len(fs), "files |", " | ".join(row))
