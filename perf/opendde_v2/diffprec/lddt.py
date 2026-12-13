"""FoldBench lDDT (stereochecks on) of TT arms, via quality's grader unchanged (perf/mol1_quality/grade.py evaluate).

    ~/mol1-quality/env/fb/bin/python lddt.py CASE[,CASE] NAME=DIR [NAME=DIR ...]

Run from ~/mol1-quality (inputs/ holds truth/). Prints one line per arm, case and seed; the A100 rows for the same
cases come from quality's ~/conf/opendde-v2/quality/work/rows.json.
"""
import json, sys
from pathlib import Path

Q = Path(__file__).resolve().parents[2]  # this tree's perf/: quality's grader is merged, its worktree is gone
sys.path[:0] = [str(Q / "mol1_quality"), str(Q / "mol1_quality/foldbench")]
import grade as fb  # noqa: E402

ids = sys.argv[1].split(",")
spec = json.loads((Path.home() / "conf/opendde-v2/quality/CASES.json").read_text())
cases = [c for c in spec["paired"] if c["id"] in ids]
work = Path.home() / "conf/opendde-v2/diffprec/lddt-work"
for arg in sys.argv[2:]:
    name, d = arg.split("=", 1)
    for r in fb.evaluate(name, Path(d), cases, Path("inputs"), work / name):
        print(json.dumps({k: r.get(k) for k in ("arm", "case", "seed", "lddt", "missing")}))
ref = json.loads((Path.home() / "conf/opendde-v2/quality/work/rows.json").read_text())
for r in ref:
    if r.get("arm") in ("gpu", "tt_bh", "tt_wh") and r.get("case", "").split("|")[0] in ids and "lddt" in r:
        print(json.dumps({k: r.get(k) for k in ("arm", "case", "seed", "lddt")}))
