"""Per-feature golden input jobs for the upstream OpenDDE v2 reference (row opendde-v2-ref). CONFIDENTIAL.
Usage: python3 mkinputs.py <upstream_tree> <out_dir>. Writes <out_dir>/<feature>.json and flags.json."""
import json, sys
from pathlib import Path

up, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
ex = up / "examples"
NB = "EVKLVESGGGLVQPGGSLRLSCAASGSIFSINTMGWYRQTPGKQRDLVADISSGGSTKYGDSVKGRFTISRDNTKNTVYLQMNSLKPEDTAVYYCYGLSYSNDDYWGQGTQVTVSS"
P62 = "MAEVIRSSAFWRSFPIFEEFDSETLCELSGIASYRKWSAGTVIFQRGDQGDYMIVVVSGRIK"
RNA = json.load(open(ex / "examples_with_rna_msa/example_9gmw_2.json"))[0]["sequences"][0]["rnaSequence"]["sequence"]
T = json.load(open(ex / "examples_with_template/example_9fm7.json"))[0]["sequences"][0]["proteinChain"]
smiles = (ex / "ligands/7wux_smiles.smi").read_text().split()[0]
nbmsa = {"pairedMsaPath": str(ex / "7st3/msa/2/pairing.a3m"), "unpairedMsaPath": str(ex / "7st3/msa/2/non_pairing.a3m")}
prot = lambda s, cid, **kw: {"proteinChain": {"sequence": s, "count": 1, "id": [cid], **kw}}
dna = lambda s, cid, **kw: {"dnaSequence": {"sequence": s, "count": 1, "id": [cid], **kw}}
lig = lambda l, cid: {"ligand": {"ligand": l, "count": 1, "id": [cid]}}
asn = NB.index("NTM") + 1  # 1-based Asn for the N-glycan bond

# feature -> (job sequences, extra job keys, run flags). Flags are upstream CLI options.
OFF = {"use_msa": False}
jobs = {
    "msa":            ([prot(NB, "A", **nbmsa)], {}, {"use_msa": True}),
    "msa_free":       ([prot(NB, "A")], {}, OFF),
    "dna":            ([prot(P62, "A"), dna("CTAGGTAACATT", "B"), dna("AATGTTACCTAG", "C")], {}, OFF),
    "rna":            ([{"rnaSequence": {"sequence": RNA, "count": 1, "id": ["R"]}}], {}, OFF),
    "rna_msa":        ([{"rnaSequence": {"sequence": RNA, "count": 1, "id": ["R"],
                         "unpairedMsaPath": str(ex / "examples_with_rna_msa/9gmw/9gmw_2_all.a3m")}}],
                       {}, {"use_msa": True, "use_rna_msa": True}),
    "ligand_ccd":     ([prot(P62, "A"), lig("CCD_ATP", "L"), lig("CCD_NAG_BMA_BGC", "G")], {}, OFF),
    "ligand_smiles":  ([prot(P62, "A"), lig(smiles, "L")], {}, OFF),
    "ligand_file":    ([prot(P62, "A"), lig("FILE_" + str(ex / "ligands/compounds-3d-R.sdf"), "L")], {}, OFF),
    "ion":            ([prot(P62, "A"), {"ion": {"ion": "MG", "count": 2, "id": ["M", "N"]}},
                        {"ion": {"ion": "ZN", "count": 1, "id": ["Z"]}}], {}, OFF),
    "modified_residue": ([prot(P62, "A", modifications=[{"ptmType": "CCD_MSE", "ptmPosition": 1}]),
                          dna("CTAGGTAACATT", "B", modifications=[{"modificationType": "CCD_6MA", "basePosition": 5}]),
                          {"rnaSequence": {"sequence": "GGACUUCGGUCC", "count": 1, "id": ["R"],
                                           "modifications": [{"modificationType": "CCD_5MC", "basePosition": 11}]}}],
                         {}, OFF),
    "covalent_bond":  ([prot(NB, "A"), lig("CCD_NAG", "G")],
                       {"covalent_bonds": [{"entity1": "1", "copy1": 1, "position1": str(asn), "atom1": "ND2",
                                            "entity2": "2", "copy2": 1, "position2": "1", "atom2": "C1"}]}, OFF),
    "template":       ([prot(T["sequence"], "A", pairedMsaPath=str(ex / "examples_with_template/9fm7/pairing.a3m"),
                             unpairedMsaPath=str(ex / "examples_with_template/9fm7/non_pairing.a3m"),
                             templatesPath=str(ex / "examples_with_template/9fm7/hmmsearch.a3m"))],
                       {}, {"use_msa": True, "use_template": True}),
    "distance_constraint": ([prot(NB, "A"), prot(P62, "B")],
                            {"distance_constraint": {
                                "site": [{"source": [{"entity": 2}], "site": [{"entity": 1, "positions": [31, 32, 33, 102, 103]}], "max_distance": 10.0}],
                                "pair": [{"left": [{"entity": 1, "positions": [104]}], "right": [{"entity": 2, "positions": [26]}],
                                          "min_distance": 0.0, "max_distance": 9.0}]}}, OFF),
    "constraints":    ([prot(NB, "A"), prot(P62, "B")],
                       {"constraint": {"contact": [{"entity1": "1", "copy1": 1, "position1": "104", "atom1": "CA",
                                                    "entity2": "2", "copy2": 1, "position2": "26", "atom2": "CA",
                                                    "min_distance": 3.5, "max_distance": 8.0}]}},
                       {"use_tfg_guidance": True}),
}
flags = {}
for f, (seqs, extra, fl) in jobs.items():
    job = {"name": f"kref_{f}", "sequences": seqs, "modelSeeds": [], **extra}
    (out / f"{f}.json").write_text(json.dumps([job], indent=1))
    flags[f] = fl
(out / "flags.json").write_text(json.dumps(flags, indent=1))
print(len(jobs), "jobs; asn", asn, NB[asn - 1])
