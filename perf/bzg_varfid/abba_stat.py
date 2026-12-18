#!/usr/bin/env python3
"""Read an ab_b8_fold.py result and report the delta with linear host drift cancelled.

`ab_b8_fold.py` runs legs in ABBA order (a b b a, a b b a, ...) and zips the per-arm wall lists by index,
so its `delta_s_per_fold[i]` pairs an A and a B that are up to three legs apart. Linear drift (the host
filling up, the chip warming) lands in those per-pair numbers with alternating sign, which is exactly the
sawtooth the 6-pair ceiling run shows: it does not bias the mean, but it inflates the spread enough that a
0.04 s/fold lever cannot clear a t-test.

The ABBA quad is the estimator that cancels it: within each block of four legs `a b b a`,
    delta = mean(the two B legs) - mean(the two A legs)
is exact under any linear trend across the quad. With `pairs` ABBA pairs there are `pairs // 2` quads.

A quad is also only worth reading if the host held still across it, so each one carries the load range its
legs saw and `--max-load` marks the clean subset. Both estimates are printed; the clean one is the number
to quote, with the quad count beside it.
"""
from __future__ import annotations

import argparse
import json
import statistics as st


def quads(legs: list[dict]) -> list[dict]:
    out = []
    for i in range(0, len(legs) - 3, 4):
        q = legs[i:i + 4]
        a = [l["s_fold"] for l in q if l["arm"] == "a"]
        b = [l["s_fold"] for l in q if l["arm"] == "b"]
        if len(a) != 2 or len(b) != 2:          # not a balanced quad, cannot cancel drift
            continue
        ja = [l["J_fold"] for l in q if l["arm"] == "a"]
        jb = [l["J_fold"] for l in q if l["arm"] == "b"]
        loads = [x for l in q for x in l["load"]]
        clks = [l["power"]["aiclk_med"] for l in q]
        out.append(dict(i=i // 4, delta=round(st.mean(b) - st.mean(a), 4),
                        delta_J=round(st.mean(jb) - st.mean(ja), 1),
                        load=[round(min(loads), 1), round(max(loads), 1)],
                        aiclk=[min(clks), max(clks)]))
    return out


# two-sided 95 % t, n-1 df, n = 2..10
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def ci(xs: list[float]) -> str:
    n = len(xs)
    m = st.mean(xs)
    if n < 2:
        return f"{m:+.4f} (n=1, no CI)"
    se = st.stdev(xs) / n ** 0.5
    t = T95.get(n - 1, 2.0)
    return (f"{m:+.4f} s/fold, 95% CI [{m - t * se:+.4f}, {m + t * se:+.4f}] "
            f"(n={n}, sd {st.stdev(xs):.4f}, t {m / se if se else float('nan'):+.2f})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("json", nargs="+")
    ap.add_argument("--max-load", type=float, default=12.0, help="a quad is clean if no leg saw more")
    a = ap.parse_args()
    for path in a.json:
        d = json.load(open(path))
        qs = quads(d["legs"])
        clean = [q for q in qs if q["load"][1] <= a.max_load]
        print(f"== {path}  {d['arms']['a'] or 'shipped'}  ->  {d['arms']['b']}  (chip {d['chip']}, "
              f"B={d['B']}, git {d['git']})")
        for q in qs:
            print(f"   quad {q['i']}  {q['delta']:+.4f} s/fold  {q['delta_J']:+6.1f} J/fold  "
                  f"load {q['load'][0]}-{q['load'][1]}  AICLK {q['aiclk'][0]}-{q['aiclk'][1]}"
                  f"{'' if q in clean else '   DIRTY'}")
        print(f"   all quads   {ci([q['delta'] for q in qs])}")
        if not d.get("warm_switch") and len(qs) >= 3:
            # Without --warm-switch, warm ends on arm b so leg 0 (a) clears the program cache and quad 0
            # carries two cold-cache a legs vs one cold + one warm b leg. Quads 1..N are balanced, and
            # repeat legs (same arm as previous) measure warm-cache steady state directly.
            print(f"   bal quads1+ {ci([q['delta'] for q in qs[1:]])}")
            legs = d["legs"]
            rp = [legs[i]["s_fold"] - legs[i + 2]["s_fold"]
                  for i in range(2, len(legs) - 2, 4)
                  if legs[i]["arm"] == "b" and legs[i - 1]["arm"] == "b"
                  and legs[i + 2]["arm"] == "a" and legs[i + 1]["arm"] == "a"]
            if len(rp) >= 2:
                print(f"   warm-repeat {ci(rp)}")
        if clean and len(clean) != len(qs):
            print(f"   clean only  {ci([q['delta'] for q in clean])}")
        print(f"   index-zip   {ci(d['delta_s_per_fold'])}   (what the json's median_delta comes from)")
        clks = [l["power"]["aiclk_med"] for l in d["legs"]]
        print(f"   AICLK during the folds {min(clks)}-{max(clks)} MHz, median {st.median(clks)}; "
              f"digests {'stable' if all(d['deterministic'].values()) else 'UNSTABLE'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
