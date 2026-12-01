"""Build the three gated OpenDDE v2 timing inputs (256/512/1024 tokens) as pocket-keeping crops of the drop's own
MSA-carrying examples. Deterministic: same drop + same RCSB cif -> same bytes. Usage:
  python3 make_inputs.py <drop_src> <rcsb_dir> <out_dir>
Token target = cropped residues + ligand heavy atoms (CCD); the featuriser's N_token on the box is the record."""
import json, sys, hashlib, os
from pathlib import Path

SRC = RCSB = OUT = EX = None   # set by main() or a caller (perf/opendde_v2/fair/user_inputs.py)

def crop_a3m(text, a, b):
    """Keep match columns [a, b) (0-based) of every row; insertions (lowercase) kept only strictly inside."""
    out = []
    for line in text.splitlines():
        if not line or line.startswith(">"):
            out.append(line); continue
        m, keep = 0, []
        for ch in line:
            if ch.islower():
                if a < m < b: keep.append(ch)
            else:
                if a <= m < b: keep.append(ch)
                m += 1
        out.append("".join(keep))
    return "\n".join(out) + "\n"

def window(pocket, n, w):
    """Start of the length-w window in [0, n) holding the most pocket residues (1-based ids); ties -> centred."""
    best = max(range(n - w + 1), key=lambda s: (sum(s < p - 1 + 1 <= s + w for p in pocket), -abs(s + w / 2 - n / 2)))
    return best, best + w

def pocket(pdb, ent):
    return json.load(open(RCSB / f"{pdb}.pocket.json"))["pocket"].get(ent, [])

def seq_check(pdb, ent, seq):
    ref = json.load(open(RCSB / f"{pdb}.pocket.json"))["seqs"][ent]
    assert ref == seq, f"{pdb} entity {ent}: JSON sequence != RCSB entity_poly"

def msa_dir_crop(src_dir, dst_dir, a, b):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in ("pairing.a3m", "non_pairing.a3m"):
        (dst_dir / f).write_text(crop_a3m((src_dir / f).read_text(), a, b))

def prot(seq, count, msa_dir, a, b):
    return {"proteinChain": {"sequence": seq[a:b], "count": count,
            "msa": {"precomputed_msa_dir": str(msa_dir), "pairing_db": "uniref100"}}}

def lig(ccd, count):
    return {"ligand": {"ligand": f"CCD_{ccd}", "count": count}}

def main():
    global SRC, RCSB, OUT, EX
    SRC, RCSB, OUT = map(Path, sys.argv[1:4]); EX = SRC / "examples"
    jobs, plan = [], {}
    # 256: 5sak, protein 238 + ZRY 18
    d = json.load(open(EX / "example_constraint_msa.json"))[3]; seq = d["sequences"][0]["proteinChain"]["sequence"]
    seq_check("5SAK", "1", seq); a, b = window(pocket("5SAK", "1"), len(seq), 238)
    msa_dir_crop(EX / "5sak/1", OUT / "msa/k256/1", a, b)
    jobs.append({"name": "k256_5sak", "modelSeeds": [101], "sequences": [prot(seq, 1, "msa/k256/1", a, b), lig("ZRY", 1)]}); plan["k256_5sak"] = [(a, b)]
    # 512: 9fm7, 2 x 225 + 2 x ATR 31
    d = json.load(open(EX / "examples_with_template/example_9fm7.json"))[0]; pc = d["sequences"][0]["proteinChain"]; seq = pc["sequence"]
    seq_check("9FM7", "1", seq); a, b = window(pocket("9FM7", "1"), len(seq), 225)
    dd = OUT / "msa/k512/1"; dd.mkdir(parents=True, exist_ok=True)
    (dd / "pairing.a3m").write_text(crop_a3m((EX / "examples_with_template/9fm7/pairing.a3m").read_text(), a, b))
    (dd / "non_pairing.a3m").write_text(crop_a3m((EX / "examples_with_template/9fm7/non_pairing.a3m").read_text(), a, b))
    jobs.append({"name": "k512_9fm7", "modelSeeds": [101], "sequences": [prot(seq, 2, "msa/k512/1", a, b), lig("ATR", 2)]}); plan["k512_9fm7"] = [(a, b)]
    # 1024: 7wux, entity1 2 x 136 + entity2 2 x 352 + P4G 11 + 2 x 6OI 17 + 3 MG
    d = json.load(open(EX / "example.json"))[1]
    s1 = d["sequences"][0]["proteinChain"]["sequence"]; s2 = d["sequences"][1]["proteinChain"]["sequence"]
    seq_check("7WUX", "1", s1); seq_check("7WUX", "2", s2)
    a, b = window(pocket("7WUX", "1"), len(s1), 136)
    msa_dir_crop(EX / "7wux/msa/1", OUT / "msa/k1024/1", a, b); msa_dir_crop(EX / "7wux/msa/2", OUT / "msa/k1024/2", 0, len(s2))
    jobs.append({"name": "k1024_7wux", "modelSeeds": [101], "sequences": [prot(s1, 2, "msa/k1024/1", a, b), prot(s2, 2, "msa/k1024/2", 0, len(s2)),
                 lig("P4G", 1), lig("6OI", 2), lig("MG", 3)]}); plan["k1024_7wux"] = [(a, b), (0, len(s2))]
    # showcase, uncropped, ungated
    d = json.load(open(EX / "example_constraint_msa.json"))[3]
    msa_dir_crop(EX / "5sak/1", OUT / "msa/show/1", 0, len(seq := d["sequences"][0]["proteinChain"]["sequence"]))
    d = json.loads(json.dumps(d)); d["sequences"][0]["proteinChain"]["msa"]["precomputed_msa_dir"] = "msa/show/1"; d["modelSeeds"] = [101]
    d["name"] = "show_5sak"; jobs.append(d); plan["show_5sak"] = [(0, len(seq))]

    for j in jobs:
        (OUT / f"{j['name']}.json").write_text(json.dumps([j], indent=1) + "\n")
    idx = {"built_by": "make_inputs.py", "crops_0based_halfopen": plan, "files": {}}
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name != "INDEX.json":
            idx["files"][str(p.relative_to(OUT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "INDEX.json").write_text(json.dumps(idx, indent=1) + "\n")
    print(json.dumps(plan))


if __name__ == "__main__":
    main()
