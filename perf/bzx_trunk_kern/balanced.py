"""Replay the balanced estimator added to xmodel_ab.py against recorded chain1/chain2 legs."""
import json
import statistics
from pathlib import Path

for run in ("chain1", "chain2"):
    for leg, key in (("t1_b8b", "ab_lever_s"), ("triatt_edge", "ab_attr_s")):
        p = Path("perf/bzx_trunk_kern/out/%s/%s/ab.json" % (run, leg))
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        d = r[key]["delta"]
        q = [round((d[i] + d[i + 1]) / 2, 4) for i in range(1, len(d) - 1, 2)]
        warm = [f["fold_s"] for f in r["folds"] if f["tag"].startswith("warm")]
        toggled, settled = warm[1::2], warm[2::2]
        out = {
            "n_pairs": len(d),
            "median_delta": round(statistics.median(d), 4),
            "quad_delta": q,
            "balanced_delta_s": round(statistics.fmean(q), 4),
            "balanced_se_s": round(statistics.stdev(q) / len(q) ** 0.5, 4),
            "quads_all_same_sign": all(x < 0 for x in q) or all(x > 0 for x in q),
            "post_toggle_cost_s": round(statistics.fmean(toggled) - statistics.fmean(settled), 4),
        }
        print(run, leg, json.dumps(out))
