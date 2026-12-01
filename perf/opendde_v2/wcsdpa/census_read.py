#!/usr/bin/env python3
"""Read census.py output: per stack, how often the one-pass shift proof holds and how far the exponent really goes.

    python3 perf/opendde_v2/wcsdpa/census_read.py census_k256_5sak.json [census_k512_9fm7.json ...]
"""
import json, sys
from collections import defaultdict


def main(paths):
    for p in paths:
        d = json.load(open(p))
        g = defaultdict(list)
        for c in d["calls"]:
            g[(c["name"] or "?").split(".blocks.")[0]].append(c)
        print(f"{p}: {len(d['calls'])} calls, {d['wall_s']} s, done {d['done']}")
        for stack, cs in g.items():
            it, out = sum(c["iters"] for c in cs), sum(c["iters_s_out"] for c in cs)
            print(f"  {stack:42s} {len(cs):5d} calls  shape {cs[-1]['shape']}  s max {max(c['s_max'] for c in cs):5.1f}  "
                  f"iterations failing s < 32: {out}/{it} ({out / max(it, 1):.2%}, worst call "
                  f"{max(c['iters_s_out'] / max(c['iters'], 1) for c in cs):.1%})  rows truly outside "
                  f"{sum(c['rows_over2'] for c in cs)}  d {min(c['d_min'] for c in cs):.1f}..{max(c['d_max'] for c in cs):.1f}  "
                  f"m {min(c['m_min'] for c in cs):.1f}..{max(c['m_max'] for c in cs):.1f}  masked rows "
                  f"{sum(c['rows_masked'] for c in cs)}")


if __name__ == "__main__":
    main(sys.argv[1:])
