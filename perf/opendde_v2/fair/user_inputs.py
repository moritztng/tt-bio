"""Ungated OpenDDE v2 inputs at the sizes users submit (PROTOCOL.md section 10, "Sizes users submit"): the same
pocket-keeping crops of the drop's own MSA-carrying examples as the gated inputs, at other token counts.
Usage: python3 user_inputs.py <drop_src> <rcsb_dir> <out_dir>
192/224/320/384: 5sak protein crop + ZRY (18 heavy atoms), the k256 recipe. 768: the k1024 recipe (7wux) with entity 2
cropped to 224 around its pocket: 2 x 136 + 2 x 224 aa + P4G 11 + 2 x 6OI 17 + 3 MG = 768."""
import hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fairgpu"))
import make_inputs as M  # noqa: E402

FIVE_SAK = {192: 174, 224: 206, 320: 302, 384: 366}   # tokens -> residues (+ 18 ZRY atoms)
SEVEN_WUX = {768: 224}                                # tokens -> entity-2 residues (k1024 has 352)


def main():
    M.SRC, M.RCSB, out = map(Path, sys.argv[1:4]); M.OUT = out; M.EX = M.SRC / "examples"
    jobs, plan = [], {}
    seq = json.load(open(M.EX / "example_constraint_msa.json"))[3]["sequences"][0]["proteinChain"]["sequence"]
    M.seq_check("5SAK", "1", seq)
    for n, w in FIVE_SAK.items():
        a, b = M.window(M.pocket("5SAK", "1"), len(seq), w)
        M.msa_dir_crop(M.EX / "5sak/1", out / f"msa/u{n}/1", a, b)
        jobs.append({"name": f"u{n}_5sak", "modelSeeds": [101], "sequences": [M.prot(seq, 1, f"msa/u{n}/1", a, b), M.lig("ZRY", 1)]})
        plan[f"u{n}_5sak"] = [(a, b)]
    d = json.load(open(M.EX / "example.json"))[1]
    s1 = d["sequences"][0]["proteinChain"]["sequence"]; s2 = d["sequences"][1]["proteinChain"]["sequence"]
    M.seq_check("7WUX", "1", s1); M.seq_check("7WUX", "2", s2)
    a, b = M.window(M.pocket("7WUX", "1"), len(s1), 136)   # entity 1 exactly as k1024
    for n, w in SEVEN_WUX.items():
        c, e = M.window(M.pocket("7WUX", "2"), len(s2), w)
        M.msa_dir_crop(M.EX / "7wux/msa/1", out / f"msa/u{n}/1", a, b)
        M.msa_dir_crop(M.EX / "7wux/msa/2", out / f"msa/u{n}/2", c, e)
        jobs.append({"name": f"u{n}_7wux", "modelSeeds": [101], "sequences": [
            M.prot(s1, 2, f"msa/u{n}/1", a, b), M.prot(s2, 2, f"msa/u{n}/2", c, e),
            M.lig("P4G", 1), M.lig("6OI", 2), M.lig("MG", 3)]})
        plan[f"u{n}_7wux"] = [(a, b), (c, e)]
    for j in jobs:
        (out / f"{j['name']}.json").write_text(json.dumps([j], indent=1) + "\n")
    idx = {"built_by": "user_inputs.py", "crops_0based_halfopen": plan, "files": {
        str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*")) if p.is_file() and p.name != "INDEX.json"}}
    (out / "INDEX.json").write_text(json.dumps(idx, indent=1) + "\n")
    print(json.dumps(plan))


if __name__ == "__main__":
    main()
