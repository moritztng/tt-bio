#!/usr/bin/env python3
"""Read of3_sampscale_traced.sh lanes: per chip, warm median of each A (S=1) and B (S=N) leg,
the A/B/B/A ratio B/A, and the marginal fold cost of each extra sample as a fraction of S=1.
Usage: sampscale_read.py <sampscaletr dir>"""
import json, statistics as st, sys
from collections import defaultdict
from pathlib import Path
d = Path(sys.argv[1]); lanes = defaultdict(dict)
for f in sorted(d.glob("*.json")):
    r = json.loads(f.read_text()); w = [x["wall_s"] for x in r.get("folds", [])]
    if len(w) < 4: continue
    mode, s, leg, n, chip = f.stem.split("_")
    clk = sorted({x["aiclk"]["median"] for x in r["folds"]})
    lanes[(mode, s, chip)][leg] = (st.median(w), clk, r["folds"][-1]["loadavg"][0])
rows = []
for (mode, s, chip), legs in sorted(lanes.items()):
    S = int(s[1:]); a = [legs[k][0] for k in ("a1", "a2") if k in legs]; b = [legs[k][0] for k in ("b1", "b2") if k in legs]
    if not a or not b: print(mode, s, chip, "incomplete", sorted(legs)); continue
    A, B = st.mean(a), st.mean(b); marg = (B - A) / (S - 1) / A
    clks = sorted({c for v in legs.values() for c in v[1]})
    rows.append((mode, S, marg))
    print(f"{mode} S={S} c{chip:>3}  A {A:6.3f}s  B {B:6.3f}s  B/A {B/A:5.3f}  per-extra-sample {100*marg:5.1f}% of S=1  "
          f"legs {sorted(legs)} aiclk {clks}")
for mode in ("f", "n"):
    for S in (2, 4):
        m = [x[2] for x in rows if x[0] == mode and x[1] == S]
        if m: print(f"SUMMARY {mode} S={S} n={len(m)} per-extra-sample mean {100*st.mean(m):.1f}% range {100*min(m):.1f}..{100*max(m):.1f}%")
