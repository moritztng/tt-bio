#!/usr/bin/env python3
"""Aggregate of3_freeablate.py JSONs across chips: per chip, then the spread over chips that pass.

A chip passes only if its additivity check held (neither half out-costs all four freed). The
fold share each arm frees is reported as min / median / max over passing chips, never one chip.
    python3 perf/bxf_of3/freeab_read.py ~/bxf/artifacts/freeab1219b
"""
import json, statistics, sys
from pathlib import Path

d = Path(sys.argv[1]).expanduser()
rows = {}
for f in sorted(d.glob("*-c*.json")):
    r = json.loads(f.read_text())
    rows.setdefault(r["mode"], []).append((f.stem, r))
for mode, items in rows.items():
    print(f"\n== {mode}")
    ok = []
    for name, r in items:
        a = r["arms"]
        flag = "ok " if r.get("additivity_ok") else "BAD"
        print(f"  {flag} {name:12s} control {r['control_mean_s']:.3f} drift {r['control_drift_s']:+.3f}"
              f"  all4 {a['all4']['pct_of_fold']:5.1f}%  trimul {a['trimul']['pct_of_fold']:5.1f}%"
              f"  triatt {a['triatt']['pct_of_fold']:5.1f}%")
        if r.get("additivity_ok"):
            ok.append(r)
    if not ok:
        print("  no chip passed; nothing readable")
        continue
    for arm in ("all4", "trimul", "triatt"):
        v = [r["arms"][arm]["pct_of_fold"] for r in ok]
        print(f"  {arm:7s} over {len(ok)} passing chips: min {min(v):.1f}%  median "
              f"{statistics.median(v):.1f}%  max {max(v):.1f}%")
