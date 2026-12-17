"""Page-cell structure deviation between two arms of a lever screen.

CA RMSD and all-heavy-atom RMSD after a whole-complex Kabsch fit, plus the CA RMSD of the first half of the
residues fitted on its own (cdk2x2_512 is one chain holding two copies, and the second copy flips basin under small
perturbations, so the first half is the stable read).
Each warm fold of an arm is bit-identical, so the first warm CIF stands for the arm.
Usage: page_rmsd.py SCREEN_DIR PAIR [PAIR ...], where PAIR is `label` (in-process: its -on vs -off CIFs) or
`base:test` (process-level: the first warm CIF of each arm's directory)."""
import sys
from pathlib import Path

import gemmi
import numpy as np


def atoms(cif):
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_ligands_and_waters()
    out = {}
    for ch in st[0]:
        for r in ch.get_polymer():
            for a in r:
                out[(ch.name, r.label_seq, a.name)] = a.pos.tolist()
    return out


def rmsd(P, Q):
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt(((Pc @ R - Qc) ** 2).sum(-1).mean()))


def compare(a, b):
    A, B = atoms(a), atoms(b)
    ks = sorted(set(A) & set(B))
    ca = [k for k in ks if k[2] == "CA"]
    half = max(k[1] for k in ca) // 2
    first = [k for k in ca if k[1] <= half]
    sel = lambda keys: ([A[k] for k in keys], [B[k] for k in keys])  # noqa: E731
    return rmsd(*sel(ca)), rmsd(*sel(ks)), rmsd(*sel(first))


def first_warm(d, suffix=""):
    return sorted(Path(d).glob(f"warm*{suffix}_*.cif"))[0]


root = Path(sys.argv[1])
for pair in sys.argv[2:]:
    if ":" in pair:
        b, t = pair.split(":")
        a, c = first_warm(root / b), first_warm(root / t)
    else:
        a, c = first_warm(root / pair, "-off"), first_warm(root / pair, "-on")
    ca, aa, ch1 = compare(c, a)
    print(f"{pair}: CA {ca:.3f} A, all-atom {aa:.3f} A, first half CA {ch1:.3f} A")
