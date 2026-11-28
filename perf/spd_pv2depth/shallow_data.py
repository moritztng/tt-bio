"""A copy of the spd-data inputs whose alignments are cut to a few rows, so one input folds shallow and deep.

    python perf/spd_pv2depth/shallow_data.py --src ~/spd-data --dst ~/spd/spd-bet-pv2depth/data35 --rows 35 c730 l512

Each paired a3m keeps its first --rows records and each unpaired a3m only its query, read from MANIFEST.tsv.
"""
import argparse, ast, shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--src", type=Path, required=True)
ap.add_argument("--dst", type=Path, required=True)
ap.add_argument("--rows", type=int, default=35)
ap.add_argument("names", nargs="+")
a = ap.parse_args()


def cap(text, n):
    recs = text.split("\n>")
    return "\n>".join(recs[:n]).rstrip("\n") + "\n"


manifest = {l.split("\t")[0]: l for l in (a.src / "MANIFEST.tsv").read_text().splitlines()}
(a.dst / "inputs").mkdir(parents=True, exist_ok=True)
for name in a.names:
    shutil.copy(a.src / "inputs" / f"{name}.yaml", a.dst / "inputs")
    files = ast.literal_eval(manifest[name].split("rows=")[1])
    for rel in files:
        out = a.dst / "msa" / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(cap((a.src / "msa" / rel).read_text(), a.rows if "/" in rel else 1))
        print(name, rel, out.read_text().count(">"))
