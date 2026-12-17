#!/usr/bin/env python3
"""Build a single-sequence shadow of the graded data dir.

The 44-fold grade set folds deep real MSAs, so a lever gated on MSA depth (msa_slice) never runs
in it. This writes <out>/inputs/<name>.yaml with `msa: empty` on every protein chain and symlinks
the rest of the data dir (references, MSA cache, grade cache), so grade.sh can fold the SAME
complexes in single-sequence mode and grade the lever on the path it actually serves.

    emsa_data.py --data <spd-data> --out <dir> [--inputs 9TH6,9W89,...]
"""
import argparse
import os
import pathlib

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=pathlib.Path, required=True)
ap.add_argument("--out", type=pathlib.Path, required=True)
ap.add_argument("--inputs", default="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512")
a = ap.parse_args()

(a.out / "inputs").mkdir(parents=True, exist_ok=True)
for entry in ("ref", "msa", "grade_cache.json", "MANIFEST.tsv"):
    src, dst = a.data / entry, a.out / entry
    if src.exists() and not dst.exists():
        os.symlink(src, dst)

for name in a.inputs.split(","):
    src = a.data / "inputs" / f"{name}.yaml"
    out, block = [], False
    for line in src.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("- protein:"):
            block = True
        elif stripped.startswith("- ") and ":" in stripped:
            block = False
        if block and stripped.startswith("msa:"):
            continue  # replaced below
        out.append(line)
        if block and stripped.startswith("sequence:"):
            out.append(" " * (len(line) - len(line.lstrip())) + "msa: empty")
    (a.out / "inputs" / f"{name}.yaml").write_text("\n".join(out) + "\n")
    print(f"{name}: {sum(1 for l in out if l.strip() == 'msa: empty')} chains single-sequence")
