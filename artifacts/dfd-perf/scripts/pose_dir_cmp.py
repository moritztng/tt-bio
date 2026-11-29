"""Rank-1 and best-match heavy-atom RMSD (no alignment, same atom order) between two pose dirs."""
import sys, json, glob, numpy as np
from rdkit import Chem
def xyz(f):
    m = Chem.MolFromMolFile(f, sanitize=False, removeHs=False)
    h = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1]
    return m.GetConformer().GetPositions()[h]
def poses(d):
    fs = sorted(glob.glob(f"{d}/rank*_confidence*.sdf"), key=lambda f: int(f.split("rank")[-1].split("_")[0]))
    return [xyz(f) for f in fs], [float(f.split("confidence")[-1][:-4]) for f in fs]
rm = lambda a, b: float(np.sqrt(((a - b) ** 2).sum(1).mean()))
a, b, out = sys.argv[1], sys.argv[2], {}
for c in sys.argv[3:]:
    pa, ca = poses(f"{a}/{c}"); pb, cb = poses(f"{b}/{c}")
    M = np.array([[rm(x, y) for y in pb] for x in pa])
    out[c] = dict(n=[len(pa), len(pb)], rank1_rmsd=round(M[0, 0], 3), conf1=[ca[0], cb[0]],
                  nearest_to_each_a=[round(v, 2) for v in M.min(1)], median_nearest=round(float(np.median(M.min(1))), 3),
                  intra_a_median=round(float(np.median([rm(pa[i], pa[j]) for i in range(len(pa)) for j in range(i)])), 2))
print(json.dumps(out, indent=1))
