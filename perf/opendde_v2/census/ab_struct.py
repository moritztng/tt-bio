"""Structure deviation of a lever arm against its base arm, same seed, same chip (wh_pool.sh phase A or L layout).
Per size and seed: the base arm's top-ranked sample vs the lever arm's top-ranked sample, CA RMSD after Kabsch over all
protein CA (atom order is the same input's), plus whether the two arms' coordinates are identical.
  <python with biotite> -I ab_struct.py <ab_dir>/<base_sha> <ab_dir>/<lever_sha> [out.json]"""
import json, sys
from pathlib import Path
import numpy as np
import biotite.structure as struc, biotite.structure.io.pdbx as pdbx


def top(d):
    """{seed: cif} of each seed's top sample by upstream's ranking_score."""
    out = {}
    for j in Path(d).rglob("seed_*/predictions/*_summary_confidence_sample_*.json"):
        seed = int(j.parent.parent.name.split("_")[1])
        score = json.loads(j.read_text())["ranking_score"]
        if seed not in out or score > out[seed][0]:
            out[seed] = (score, j.with_name(j.name.replace("_summary_confidence_", "_")).with_suffix(".cif"))
    return {s: p for s, (_, p) in out.items()}


def ca(p):
    s = pdbx.get_structure(pdbx.CIFFile.read(str(p)), model=1)
    return s[struc.filter_amino_acids(s) & (s.atom_name == "CA")]


res = {}
for a_size in sorted(Path(sys.argv[1]).glob("[AL]-*/")):
    b_size = Path(sys.argv[2]) / a_size.name
    ta, tb = top(a_size), top(b_size)
    for seed in sorted(set(ta) & set(tb)):
        A, B = ca(ta[seed]), ca(tb[seed])
        same = A.coord.shape == B.coord.shape and bool(np.array_equal(A.coord, B.coord))
        r = 0.0 if same else float(struc.rmsd(A, struc.superimpose(A, B)[0]))
        res[f"{a_size.name}/s{seed}"] = {"ca_rmsd_A": round(r, 3), "identical": same, "n_ca": len(A)}
print(json.dumps(res, indent=1))
if len(sys.argv) > 3:
    Path(sys.argv[3]).write_text(json.dumps(res, indent=1))
