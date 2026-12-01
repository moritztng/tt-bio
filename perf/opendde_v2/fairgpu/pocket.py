"""Residue positions (1-based entity seq index) within 8 A of each ligand, per entity. Run with the pvo venv (biotite)."""
import sys, json, numpy as np
import biotite.structure.io.pdbx as pdbx, biotite.structure as struc
cif, ligs = sys.argv[1], sys.argv[2].split(',')
f = pdbx.CIFFile.read(cif)
a = pdbx.get_structure(f, model=1, use_author_fields=False, extra_fields=["label_entity_id"])
seqid = pdbx.get_structure(f, model=1, use_author_fields=False).res_id
lig = a[np.isin(a.res_name, ligs)]
prot = a[struc.filter_amino_acids(a)]
cell = struc.CellList(prot, 8.0)
out = {}
for i in set(cell.get_atoms(lig.coord, 8.0).ravel().tolist()) - {-1}:
    out.setdefault(str(prot.label_entity_id[i]), set()).add(int(prot.res_id[i]))
blk = f.block
ep = blk["entity_poly"]
seqs = dict(zip(ep["entity_id"].as_array(), [s.replace("\n", "") for s in ep["pdbx_seq_one_letter_code_can"].as_array()]))
print(json.dumps({"pocket": {k: sorted(v) for k, v in out.items()}, "seqs": seqs}))
