"""Tier-A inputs, portable: opendde-v2-ref's feature jobs with every absolute file they name (MSA, template hits, FILE_
ligand) copied beside them under files/ and rewritten to a relative path, plus run_tt.sh's INDEX.json (case -> recipe
flags). The same directory runs on qb2 and on a Galaxy pool box (run_tt.sh uses it as cwd).
    python3 tierA_inputs.py REF_INPUTS OUT
"""
import json
import shutil
import sys
from pathlib import Path

RECIPE = {"use_msa": {False: "use_msa_false"}, "use_template": {True: "use_template_true"},
          "use_rna_msa": {True: "use_rna_msa_true"}, "use_tfg_guidance": {True: "use_tfg_guidance_true"}}


def localize(node, out: Path):
    if isinstance(node, dict):
        return {k: localize(v, out) for k, v in node.items()}
    if isinstance(node, list):
        return [localize(v, out) for v in node]
    if isinstance(node, str):
        pre, path = ("FILE_", node[5:]) if node.startswith("FILE_") else ("", node)
        if path.startswith("/") and Path(path).is_file():
            src = Path(path)
            rel = Path("files") / src.parent.name / src.name
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, out / rel)
            return pre + str(rel)
    return node


def main(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    idx = {"cases": {}, "recipes": {}}
    for f, flags in json.loads((src / "flags.json").read_text()).items():
        job = localize(json.loads((src / f"{f}.json").read_text()), dst)
        (dst / f"{f}.json").write_text(json.dumps(job, indent=1))
        idx["cases"][f] = f"{f}.json"
        flags = {"use_msa": False, **flags}  # opendde-v2-ref's harness default (kref.job_and_flags)
        hits = [RECIPE[k][v] for k, v in flags.items() if v in RECIPE.get(k, {})]
        if hits:
            idx["recipes"][f] = "+".join(hits)
    (dst / "INDEX.json").write_text(json.dumps(idx, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
