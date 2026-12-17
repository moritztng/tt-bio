"""Per-complex, per-seed metric table for one grade set, straight out of grade.py's score cache.

The 11-set grade FAILed on LRMSD alone (mean +2.75 A, CI [+0.39, +5.50]) while the cropped-512 set passed and
every other metric on both sets reached 0. LRMSD is read off the TOP-RANKED sample of 5, so a confidence
re-ranking turns it into a jump metric; this prints the raw per-seed values so the failure can be read as either
a broad shift or a handful of rank flips. Scores come from the cache grade.py already wrote: no re-scoring.

    python3 perf/bzg_kl_joules/lrmsd_look.py GRADE_SET_DIR --base n0 --test gh2 --data SPD_DATA
"""
import argparse, json, statistics
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("set_dir", type=Path)
ap.add_argument("--base", default="n0")
ap.add_argument("--test", default="gh2")
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--metric", default="lrmsd")
a = ap.parse_args()

cache = json.JSONDecoder().raw_decode((a.data / "grade_cache.json").read_text())[0]
folds = {}
for f in a.set_dir.rglob("bench.jsonl"):
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if r.get("ev") != "rep" or r["arm"] not in (a.base, a.test) or r["err"] or not r.get("samples_conf"):
            continue
        sd = Path(r["struct_dir"])
        sd = sd if sd.exists() else f.parent / sd.name
        cifs = [sd / (f"{r['input']}.cif" if k == 0 else f"{r['input']}_model_{k}.cif")
                for k in range(len(r["samples_conf"]))]
        if any(str(c) not in cache for c in cifs):
            print("uncached", r["input"], r["seed"], r["arm"]); continue
        folds[(r["arm"], r["input"], r["seed"])] = dict(
            cifs=cifs, conf=r["samples_conf"],
            top=cache[str(cifs[0])][a.metric],
            all=[cache[str(c)][a.metric] for c in cifs],
            confs=[c["confidence_score"] if "confidence_score" in c else c.get("plddt") for c in r["samples_conf"]])

pdbs = sorted({k[1] for k in folds})
seeds = sorted({k[2] for k in folds})
print(f"metric={a.metric} top-ranked sample, {a.test} - {a.base}\n")
print(f"{'complex':10s} " + " ".join(f"{s:>22d}" for s in seeds) + "   mean d   best-of-5 d")
per_complex, per_complex_best = [], []
for p in pdbs:
    cells, ds, bds = [], [], []
    for s in seeds:
        b, t = folds.get((a.base, p, s)), folds.get((a.test, p, s))
        if not b or not t:
            cells.append(f"{'-':>22s}"); continue
        ds.append(t["top"] - b["top"])
        bds.append(min(t["all"]) - min(b["all"]))
        cells.append(f"{b['top']:8.2f}->{t['top']:7.2f}{t['top'] - b['top']:+7.2f}")
    if ds:
        per_complex.append(statistics.mean(ds)); per_complex_best.append(statistics.mean(bds))
    print(f"{p:10s} " + " ".join(cells) + f" {statistics.mean(ds):+8.2f}  {statistics.mean(bds):+8.2f}")
print(f"\nmean over complexes: top-ranked {statistics.mean(per_complex):+.3f}   "
      f"best-of-5 {statistics.mean(per_complex_best):+.3f}")
print("per-complex top-ranked deltas: " + ", ".join(f"{x:+.2f}" for x in sorted(per_complex)))
