"""After a kfg session: runs.jsonl + smi.csv -> state/opendde-v2/evidence/gpu-b200.jsonl, and a per-size table.
  python3 summarize_kfg.py <results/<label>/kfg> <evidence.jsonl> <summary.json>
Each warm/cold/failed line gets the clock, util and power of ITS OWN window (t0..t1) from the 1 Hz smi log.
Admission (PROTOCOL s5): util_pct_median >= 90 or the line is flagged host_bound. Best arm per size = highest median
warm predictions/s among arms with >= 5 warm batches, over every K; the batch is that K."""
import json, sys, statistics as st, collections as c
from datetime import datetime, timezone
from pathlib import Path

R, EV, SUM = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
smi = []
for l in (R / "smi.csv").read_text().splitlines():
    p = [x.strip() for x in l.split(",")]
    try:
        t = datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
        smi.append((t, float(p[1].split()[0]), float(p[3].split()[0]), float(p[6].split()[0])))
    except (ValueError, IndexError):
        pass
SIZE = {"k256_5sak": 256, "k512_9fm7": 512, "k1024_7wux": 1024, "show_5sak": 437}
out, rates = [], c.defaultdict(list)
for x in map(json.loads, (R / "runs.jsonl").read_text().splitlines()):
    if "input" in x and "t0" in x:
        w = [s for s in smi if x["t0"] <= s[0] <= x["t1"]]
        busy = [s for s in w if s[3] >= 50]
        x.update(size=SIZE.get(x["input"]), chips=1, padded_tokens=x.get("n_tokens"),
                 sm_mhz_busy_median=st.median(s[1] for s in busy) if busy else None,
                 util_pct_median=st.median(s[3] for s in w) if w else None,
                 power_w_peak=max((s[2] for s in w), default=None), smi_samples=len(w))
        x["host_bound"] = bool(x["util_pct_median"] is not None and x["util_pct_median"] < 90)
        if x["kind"] == "warm":
            rates[(x["size"], x["arm"], x["k"])].append(x["predictions"] / x["wall_s"])
    out.append(x)
EV.parent.mkdir(parents=True, exist_ok=True)
EV.write_text("".join(json.dumps(x) + "\n" for x in out))
cells = {f"{s}|{a}|{k}": {"median_pred_s": st.median(v), "min": min(v), "max": max(v), "n": len(v)}
         for (s, a, k), v in rates.items() if len(v) >= 5}
best = {}
for key, v in cells.items():
    s, a, k = key.split("|")
    if s not in best or v["median_pred_s"] > best[s]["median_pred_s"]:
        best[s] = {"arm": a, "batch": int(k), **v}
failed = sorted({x["arm"] for x in out if x.get("kind") == "failed"} -
                {a for (_, a, _) in rates})
SUM.write_text(json.dumps({"cells": cells, "best_per_size": best, "arms": sorted({a for (_, a, _) in rates}),
                           "arms_failed": failed}, indent=1) + "\n")
print(json.dumps(best, indent=1))
