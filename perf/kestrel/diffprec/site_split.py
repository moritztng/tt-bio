"""Split the radial bond error into intra-residue and inter-residue bonds.

A token-level error (the DiT, the token-to-atom broadcast) moves a residue's atoms together, so it shows only in
bonds BETWEEN residues. An atom-level error (the atom transformers, r itself) moves atoms independently and shows in
bonds INSIDE residues as well. Covalent pairs come from the first reference model (heavy atoms under 1.75 A); each
pair type (resname, atom, atom) is scored against its median length over the reference set, so no ideal-geometry
table enters.

    python -I site_split.py REF_DIR TEST_DIR [TEST_DIR ...]   # rms per radius bin, intra | inter, per directory
"""
import glob
import os
import sys

import numpy as np

from quant_model import binned_rms


def atoms(path):
    import gemmi
    st = gemmi.read_structure(path)
    out = {}
    for ch in st[0]:
        for r in ch:
            for a in r:
                if a.element.name != "H":
                    out[(ch.name, r.seqid.num, a.name)] = (r.name, np.array(a.pos.tolist()))
    return out


def pairs(model):
    keys = list(model)
    xyz = np.array([model[k][1] for k in keys])
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    i, j = np.where(np.triu(d < 1.75, 1))
    return [(keys[a], keys[b]) for a, b in zip(i, j)]


def lengths(model, prs):
    a = np.array([model[p][1] for p, _ in prs])
    b = np.array([model[q][1] for _, q in prs])
    xyz = np.array([v[1] for v in model.values()])
    return np.linalg.norm(a - b, axis=1), np.linalg.norm((a + b) / 2 - xyz.mean(0), axis=1)


def main(ref_dir, test_dirs):
    refs = [atoms(p) for p in sorted(glob.glob(os.path.join(ref_dir, "*.cif")))]
    prs = [p for p in pairs(refs[0]) if all(k in m for m in refs for k in p)]
    kind = np.array([p[0][:2] == p[1][:2] for p in prs])          # True = same residue
    typ = [(refs[0][p][0], p[2], q[2]) if p[:2] == q[:2] else ("inter", p[2], q[2]) for p, q in prs]
    ref_len = np.stack([lengths(m, prs)[0] for m in refs])
    med = {}
    for t, col in zip(typ, ref_len.T):
        med.setdefault(t, []).append(col)
    med = {t: np.median(np.concatenate(v)) for t, v in med.items()}
    ideal = np.array([med[t] for t in typ])
    for d in [ref_dir] + test_dirs:
        R, E, K = [], [], []
        for p in sorted(glob.glob(os.path.join(d, "*.cif"))):
            m = atoms(p)
            if not all(k in m for pr in prs for k in pr):
                continue
            ln, rad = lengths(m, prs)
            R.append(rad); E.append(ln - ideal); K.append(kind)
        R, E, K = map(np.concatenate, (R, E, K))
        for name, sel in (("intra", K), ("inter", ~K)):
            rms = binned_rms(R[sel], E[sel])
            print(f"{os.path.basename(d.rstrip('/')):10s} {name}", " | ".join(f"{k} {v:.3f}" for k, v in rms.items()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
