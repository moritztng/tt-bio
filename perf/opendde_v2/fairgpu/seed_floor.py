"""Seed floor (PROTOCOL s3): per gated input, the reference arm's top-ranked structure at seed 101 vs seed 102,
same session (top = highest ranking_score). Reports CA RMSD (A, Kabsch over all protein CA) and the drug ligand's heavy-atom RMSD after that superposition;
identical chains and ligand copies are matched by the permutation that minimises RMSD.
  <venv with biotite>/python -I seed_floor.py <ref_dir> <out.json>     ref_dir = results/<label>/kfg/ref"""
import itertools, json, sys
from pathlib import Path
import numpy as np
import biotite.structure as struc, biotite.structure.io.pdbx as pdbx

def top(d, seed):
    """The seed's top-ranked sample by upstream's own ranking_score (sample index is not a rank)."""
    js = sorted(Path(d).rglob(f"seed_{seed}/**/*_summary_confidence_sample_*.json"))
    best = max(js, key=lambda j: json.loads(j.read_text())["ranking_score"])
    return best.with_name(best.name.replace("_summary_confidence_", "_")).with_suffix(".cif")

def load(p):
    return pdbx.get_structure(pdbx.CIFFile.read(str(p)), model=1)

def chains(s, sel):
    """{chain_id: atoms} for the atoms in sel, chains grouped by identical residue sequence (copies are interchangeable)."""
    groups = {}
    for c in dict.fromkeys(s.chain_id[sel]):
        a = s[sel & (s.chain_id == c)]
        groups.setdefault(tuple(struc.get_residues(a)[1]), []).append(a)
    return groups

def orders(gb):
    """Every assignment of b's interchangeable copies (product over groups; <= 4! for the gated inputs)."""
    keys = list(gb)
    for ps in itertools.product(*(itertools.permutations(gb[k]) for k in keys)):
        yield [x for p in ps for x in p]

def flat(ga):
    return [x for k in ga for x in ga[k]]

def rmsd_fit(A, B):
    return float(struc.rmsd(A, struc.superimpose(A, B)[0]))

def compare(a, b):
    """CA RMSD (Kabsch, copies matched) of structure b onto a, and the drug ligand's heavy-atom RMSD under that fit."""
    pa = (a.atom_name == "CA") & struc.filter_amino_acids(a)
    pb = (b.atom_name == "CA") & struc.filter_amino_acids(b)
    ga, gb = chains(a, pa), chains(b, pb)
    A = struc.concatenate(flat(ga))
    B = min((struc.concatenate(o) for o in orders(gb)), key=lambda B: rmsd_fit(A, B))
    fit, tr = struc.superimpose(A, B)
    rec = {"ca_rmsd_a": round(float(struc.rmsd(A, fit)), 3), "n_ca": len(A)}
    ha, hb = a.hetero & (a.element != "H"), b.hetero & (b.element != "H")
    if ha.any():
        la, lb = chains(a, ha), chains(b, hb)
        def lrmsd(keys):
            LA = struc.concatenate([x for k in keys for x in la[k]])
            return min(float(struc.rmsd(LA, tr.apply(struc.concatenate(o)))) for o in orders({k: lb[k] for k in keys}))
        # the drug: the ligand with the most heavy atoms per copy (ZRY / ATR / 6OI), the one each crop keeps the pocket of;
        # ions and crystallisation additives (MG, P4G) ride along in all_hetero_rmsd_a
        drug = max(la, key=lambda k: len(la[k][0]))
        rec |= {"ligand": str(la[drug][0].res_name[0]), "ligand_rmsd_a": round(lrmsd([drug]), 3),
                "all_hetero_rmsd_a": round(lrmsd(list(la)), 3)}
    return rec

GATED = (("k256_5sak", 256), ("k512_9fm7", 512), ("k1024_7wux", 1024))

if __name__ == "__main__":
    out = {str(size): {"input": n, "size": size, **compare(load(top(Path(sys.argv[1]) / n, 101)),
                                                           load(top(Path(sys.argv[1]) / n, 102)))}
           for n, size in GATED}
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))
