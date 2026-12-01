"""Grade every B200 speed arm against the default arm (PROTOCOL s7), from one timing session's own structures.
  <venv with biotite+scipy>/python -I arm_grade.py <results/<label>/kfg> <out.json> [ref_arm]
Every arm folds the same six seeds per input (one cold, five warm; 101-106 at 256, 107-112 at 512, ...), so:
  floor   = the reference arm's top structure, seeds paired 1st vs 2nd, 3rd vs 4th, 5th vs 6th (same box, same session);
  paired  = each arm's top vs the reference arm's top at the same seed;
  TOST    = per seed, the arm's mean over 5 samples minus the reference arm's, for plddt / ptm / iptm / ranking_score;
            the 90 % t interval of the 6 paired differences must sit inside D-kq-01's margins (the rule TT is graded by).
An arm passes a size when no value is NaN, every TOST interval is inside its margin, and the median paired CA and
drug-ligand RMSD are each within the median seed floor. An arm passes when it passes every size. KS p (PROTOCOL s7 as
frozen) is reported beside it: on 30 tightly clustered samples it resolves shifts far inside the margin (D-kfg-08)."""
import json, math, statistics as st, sys
from pathlib import Path
from scipy.stats import ks_2samp, t as tdist
sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
from seed_floor import compare, load, top

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
REF = sys.argv[3] if len(sys.argv) > 3 else "fp32-tf32-cueq-k1"
INPUTS = {"k256_5sak": 256, "k512_9fm7": 512, "k1024_7wux": 1024, "show_5sak": 437}
METRICS = ("plddt", "ptm", "iptm", "ranking_score")
MARGIN = {"plddt": 0.02, "ptm": 0.02, "iptm": 0.03, "ranking_score": 0.03}  # D-kq-01, pLDDT on the 0-1 scale
arms = sorted(p.name for p in R.iterdir() if p.is_dir() and p.name.endswith("-k1") and not p.name.startswith("gate"))
SEEDS = {n: sorted(int(d.name[5:]) for d in (R / REF / n).glob(f"r*/p0/{n}/seed_*")) for n in INPUTS}

def samples(arm, n, seed="*"):
    return [json.loads(j.read_text()) for j in sorted((R / arm / n).rglob(f"seed_{seed}/**/*_summary_confidence_sample_*.json"))]

def tost(arm, n, m):
    """90 % t interval of the per-seed paired difference in the 5-sample mean (arm minus reference)."""
    k = 0.01 if m == "plddt" else 1
    d = [k * (st.mean(x[m] for x in samples(arm, n, s)) - st.mean(x[m] for x in samples(REF, n, s))) for s in SEEDS[n]]
    h = tdist.ppf(0.95, len(d) - 1) * st.stdev(d) / math.sqrt(len(d))
    lo, hi = st.mean(d) - h, st.mean(d) + h
    return {"lo": round(lo, 4), "hi": round(hi, 4), "margin": MARGIN[m], "pass": bool(-MARGIN[m] < lo and hi < MARGIN[m])}

def med(recs, key):
    v = [r[key] for r in recs if key in r]
    return round(st.median(v), 3) if v else None

out = {"ref_arm": REF, "seeds": SEEDS, "floor": {}, "arms": {}}
tops = {(a, n, s): load(top(R / a / n, s)) for a in arms for n in INPUTS for s in SEEDS[n]}
for n, size in INPUTS.items():
    f = [compare(tops[(REF, n, s)], tops[(REF, n, s + 1)]) for s in SEEDS[n][::2]]
    out["floor"][str(size)] = {"ca_rmsd_a": med(f, "ca_rmsd_a"), "ligand_rmsd_a": med(f, "ligand_rmsd_a"),
                               "ligand": f[0].get("ligand"), "pairs": f}
for a in arms:
    rec, ok_all = {}, True
    for n, size in INPUTS.items():
        p = [compare(tops[(REF, n, s)], tops[(a, n, s)]) for s in SEEDS[n]]
        xs, rs = samples(a, n), samples(REF, n)
        nan = any(not math.isfinite(x[m]) for x in xs for m in METRICS)
        ks = {m: round(float(ks_2samp([x[m] for x in xs], [x[m] for x in rs]).pvalue), 4) for m in METRICS}
        fl = out["floor"][str(size)]
        eq = {m: tost(a, n, m) for m in METRICS}
        cell = {"n_samples": len(xs), "nan": nan, "tost": eq, "ks_p": ks,
                "paired_ca_rmsd_a": med(p, "ca_rmsd_a"), "paired_ligand_rmsd_a": med(p, "ligand_rmsd_a"),
                "paired_max_ca_rmsd_a": max(r["ca_rmsd_a"] for r in p),
                "plddt_median": round(st.median(x["plddt"] for x in xs), 2)}
        cell["pass"] = bool(not nan and len(xs) >= 30 and all(v["pass"] for v in eq.values())
                        and cell["paired_ca_rmsd_a"] <= fl["ca_rmsd_a"]
                        and (fl["ligand_rmsd_a"] is None or cell["paired_ligand_rmsd_a"] <= fl["ligand_rmsd_a"]))
        ok_all &= cell["pass"]
        rec[str(size)] = cell
    out["arms"][a.removesuffix("-k1")] = {"pass": ok_all, "sizes": rec}
OUT.write_text(json.dumps(out, indent=1) + "\n")
for a, v in out["arms"].items():
    print(a, "PASS" if v["pass"] else "FAIL",
          {s: (c["paired_ca_rmsd_a"], c["paired_ligand_rmsd_a"], max(max(-v["lo"], v["hi"]) / v["margin"] for v in c["tost"].values())) for s, c in v["sizes"].items()})
print("floor", {s: (v["ca_rmsd_a"], v["ligand_rmsd_a"]) for s, v in out["floor"].items()})
