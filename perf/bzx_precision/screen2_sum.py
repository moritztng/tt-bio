"""Summarise screen2 (one process per arm): per round, the arm's median warm fold minus its base's (F or N), the
AICLK range, and the page-cell deviation from page_rmsd.py. Usage: screen2_sum.py SCREEN2_DIR"""
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
recs = {}
for f in root.glob("*_r[12].json"):
    d = json.load(open(f))
    w = [x for x in d["folds"] if x["tag"].startswith("warm")]
    recs[f.stem] = (st.median(x["fold_s"] for x in w), [x["aiclk"]["median"] for x in w if x.get("aiclk")],
                    min(x["aiclk"]["min"] for x in w if x.get("aiclk")))
arms = sorted({k.rsplit("_r", 1)[0] for k in recs})
for a in arms:
    base = a[0]
    ds, clk = [], []
    for r in (1, 2):
        t, b = recs.get(f"{a}_r{r}"), recs.get(f"{base}_r{r}")
        if t and b:
            ds.append(t[0] - b[0])
        if t:
            clk += t[1]
    m = {r: recs[f"{a}_r{r}"][0] for r in (1, 2) if f"{a}_r{r}" in recs}
    line = f"{a:18s} warm median by round {m} "
    if a != base:
        line += f"delta vs {base} {[round(x, 3) for x in ds]} "
        rm = subprocess.run([sys.executable, str(Path(__file__).parent / "page_rmsd.py"), str(root), f"{base}_r1:{a}_r1"],
                            capture_output=True, text=True).stdout.strip()
        line += f"| {rm.split(': ', 1)[-1]} "
    if clk:
        line += f"| AICLK median {st.median(clk)} min {min(recs[f'{a}_r{r}'][2] for r in m)}"
    print(line)
