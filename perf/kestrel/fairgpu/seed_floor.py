"""Seed floor (PROTOCOL s3): per gated input, the reference arm's top-ranked structure at seed 101 vs seed 102,
same session. Reports CA RMSD (A, Kabsch over all protein CA) and ligand heavy-atom RMSD after that superposition.
  <venv with biotite>/python -I seed_floor.py <ref_dir> <out.json>     ref_dir = results/<label>/kfg/ref"""
import json, sys
from pathlib import Path
import numpy as np
import biotite.structure as struc, biotite.structure.io.pdbx as pdbx

def top(d, seed):
    c = sorted(Path(d).rglob(f"seed_{seed}/**/*.cif"))
    rank0 = [p for p in c if "sample_0" in p.name or "rank_1" in p.name or "rank0" in p.name]
    return (rank0 or c)[0]

def load(p):
    return pdbx.get_structure(pdbx.CIFFile.read(str(p)), model=1)

out = {}
for n, size in (("k256_5sak", 256), ("k512_9fm7", 512), ("k1024_7wux", 1024)):
    a, b = load(top(Path(sys.argv[1]) / n, 101)), load(top(Path(sys.argv[1]) / n, 102))
    ca = lambda s: s[(s.atom_name == "CA") & struc.filter_amino_acids(s)]
    A, B = ca(a), ca(b)
    fit, tr = struc.superimpose(A, B)
    rec = {"input": n, "size": size, "ca_rmsd_a": round(float(struc.rmsd(A, fit)), 3), "n_ca": len(A)}
    la, lb = a[a.hetero & (a.element != "H")], b[b.hetero & (b.element != "H")]
    if len(la) and len(la) == len(lb):
        rec["ligand_rmsd_a"] = round(float(struc.rmsd(la, tr.apply(lb))), 3)
    out[str(size)] = rec
Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out))
