"""Live template search (upstream `mt` step 2) on the same MSAs: upstream's update_template_info vs tt-bio's
protenix_json.search(use_template=True). Run once per side, each side in its own copy of the MSA files:

    python3 features_mt.py upstream SRC_ROOT EXAMPLES OUT --hmmer BIN --seqres FASTA
    python3 features_mt.py tt       WORKTREE EXAMPLES OUT --hmmer BIN --seqres FASTA

EXAMPLES is upstream's examples/examples_with_template. Cases: 9fm7 and MGYP004658859411 under their standard
names, plus 9fm7 renamed to a.a3m/b.a3m (the hmmsearch-<hash>.a3m path). Writes OUT/<case>/<template file> and
OUT/paths.json; compare two OUT dirs with `features_mt.py diff A B [SHIPPED]`.

With --rna DB the same run also does `prep`'s RNA MSA step (nhmmer) for two RNA chains, with DB at all three of
upstream's database slots (nt_rna and RNAcentral are 75 GB + 13 GB; one small DB still runs every merge step).
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

CASES = {"9fm7": ("9fm7", "pairing.a3m", "non_pairing.a3m"),
         "mgyp": ("MGYP004658859411", "pairing.a3m", "non_pairing.a3m"),
         "9fm7_named": ("9fm7", "a.a3m", "b.a3m")}
RNA = {"rna_9gmw": "ACCAGGAUGGCCGAGUGGUUAAGGCGUUGGACUUAAGAUCCAAUGGACAUAUGUCCGCGUGGGUUCGAACCCCACUCCUGGUACCA",
       "rna_main": "GGCGCGUUAACAAAGCGGUUAUGUAGCGGAUUGCAAAUCCGUCUAGUCCGGUUCGACUCCGGAACGCGCCUCCA"}


def stage(examples: Path, out: Path) -> list:
    jobs = []
    for case, (src, paired, unpaired) in CASES.items():
        d = out / case
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(examples / src / "pairing.a3m", d / paired)
        shutil.copy(examples / src / "non_pairing.a3m", d / unpaired)
        seq = open(examples / src / "pairing.a3m").read().split("\n")[1].strip()
        jobs.append({"name": case, "sequences": [{"proteinChain": {
            "sequence": seq, "count": 1, "pairedMsaPath": str(d / paired), "unpairedMsaPath": str(d / unpaired)}}]})
    return jobs


def run(side, root, examples, out, hmmer, seqres, rna=None):
    out.mkdir(parents=True, exist_ok=True)
    jobs = stage(examples, out)
    tools = dict(hmmsearch_binary_path=f"{hmmer}/hmmsearch", hmmbuild_binary_path=f"{hmmer}/hmmbuild",
                 seqres_database_path=str(seqres))
    rna_tools = dict(nhmmer_binary_path=f"{hmmer}/nhmmer", hmmalign_binary_path=f"{hmmer}/hmmalign",
                     ntrna_database_path=str(rna), rfam_database_path=str(rna), rna_central_database_path=str(rna),
                     nhmmer_n_cpu=8) if rna else {}
    if rna:
        jobs += [{"name": n, "sequences": [{"rnaSequence": {"sequence": q, "count": 1}}]} for n, q in RNA.items()]
    sys.path.insert(0, str(root))
    if side == "upstream":
        from runner.template_search import update_template_info
        update_template_info(jobs, **tools)
        if rna:
            from runner.rna_msa_search import update_rna_msa_info
            update_rna_msa_info(jobs, out_dir=str(out), hmmbuild_binary_path=tools["hmmbuild_binary_path"],
                                **rna_tools)
    else:
        from tt_bio.protenix_json import search
        src = out / "jobs.json"
        src.write_text(json.dumps(jobs))
        jobs = json.loads(search(src, out, use_template=True, use_rna_msa=bool(rna), **tools, **rna_tools)
                          .read_text())
    chain = lambda j: j["sequences"][0].get("proteinChain") or j["sequences"][0]["rnaSequence"]
    paths = {j["name"]: Path(chain(j).get("templatesPath") or chain(j)["unpairedMsaPath"]).relative_to(out).as_posix()
             for j in jobs}
    (out / "paths.json").write_text(json.dumps(paths, indent=1))
    print(json.dumps(paths))


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def diff(a: Path, b: Path, shipped: Path = None) -> int:
    pa, pb = (json.loads((d / "paths.json").read_text()) for d in (a, b))
    bad = 0
    for case in [c for c in [*CASES, *RNA] if c in pa]:
        fa, fb = a / pa[case], b / pb[case]
        name_a, name_b = Path(pa[case]).name, Path(pb[case]).name
        same = fa.read_bytes() == fb.read_bytes()
        hits = sum(1 for line in fa.read_text().splitlines() if line.startswith(">"))
        line = f"{case}: {name_a} vs {name_b} {'IDENTICAL' if same else 'DIFFER'} ({hits} hits, sha {digest(fa)})"
        if shipped is not None and case == "9fm7":
            ship = shipped / "9fm7" / "hmmsearch.a3m"
            line += f"; shipped {'IDENTICAL' if ship.read_bytes() == fa.read_bytes() else 'DIFFER'}"
        bad += not same
        print(line)
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1] == "diff":
        sys.exit(diff(*(Path(p) for p in sys.argv[2:])))
    ap = argparse.ArgumentParser()
    ap.add_argument("side", choices=["upstream", "tt"])
    ap.add_argument("root", type=Path)
    ap.add_argument("examples", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--hmmer", required=True)
    ap.add_argument("--seqres", type=Path, required=True)
    ap.add_argument("--rna", type=Path)
    a = ap.parse_args()
    run(a.side, a.root, a.examples, a.out.resolve(), a.hmmer, a.seqres, a.rna)
