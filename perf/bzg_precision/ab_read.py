#!/usr/bin/env python3
"""Read one paired lever A/B (perf/of3_4xpd/xmodel_ab.py --out X.json) the way the BZG charter asks.

Pairs are ON/OFF inside one process, so the host drift they share cancels; the first pair carries the kernel
compile and is dropped. Reports the paired median and mean, a percentile bootstrap interval over the pairs, the
sign test, and the two numbers no BZG timing claim may omit: AICLK during the folds and host loadavg. A leg whose
loadavg left single digits is void, not a result: on .33 a loaded host moves the fold by more than the levers do
(state/bzg/PRECISION.md).

    python perf/bzg_precision/ab_read.py ab_g1a_c22.json [...]
"""
import json
import random
import statistics as st
import sys


def pairs(folds):
    on, off = {}, {}
    for f in folds:
        tag = f["tag"]
        (on if tag.endswith("-on") else off)[tag.rsplit("-", 1)[0]] = f
    keys = sorted(set(on) & set(off), key=lambda k: int("".join(c for c in k if c.isdigit()) or 0))
    return [(on[k], off[k]) for k in keys][1:]  # drop the compile pair


def medians(aiclk):
    """A fold records {median, min, ...} (xmodel_ab) or {board: {median, ...}} (bench.py)."""
    if not aiclk:
        return []
    if "median" in aiclk:
        return [aiclk["median"]]
    return [v["median"] for v in aiclk.values()]


def boot(deltas, n=20000, seed=7):
    rng = random.Random(seed)
    means = sorted(st.mean(rng.choices(deltas, k=len(deltas))) for _ in range(n))
    return means[n // 40], means[n - n // 40 - 1]


def main(paths):
    for p in paths:
        d = json.load(open(p))
        pr = pairs(d["folds"])
        if len(pr) < 4:
            print(f"{p}: {len(pr)} pairs, too few to read")
            continue
        deltas = [a["fold_s"] - b["fold_s"] for a, b in pr]
        lo, hi = boot(deltas)
        clk = [m for a, b in pr for f in (a, b) for m in medians(f.get("aiclk"))]
        load = [float(x) for a, b in pr for f in (a, b) for x in [(f.get("loadavg") or [None])[0]] if x]
        print(f"{p}  {d['label']}  {d['target']}_{d['size']}  lever {d['ab_lever']}")
        print(f"  {len(pr)} pairs: ON median {st.median(a['fold_s'] for a, _ in pr):.3f} s, "
              f"OFF median {st.median(b['fold_s'] for _, b in pr):.3f} s")
        print(f"  paired delta median {st.median(deltas):+.3f} s, mean {st.mean(deltas):+.3f} s, "
              f"CI [{lo:+.3f}, {hi:+.3f}], {sum(x < 0 for x in deltas)}/{len(deltas)} faster")
        if clk:
            print(f"  AICLK per-fold median {min(clk):.0f}-{max(clk):.0f} MHz"
                  + (f", loadavg {min(load):.1f}-{max(load):.1f}" if load else ""))
        if load and max(load) >= 10:
            print("  VOID: loadavg left single digits, this leg is a host artifact, not a measurement")


if __name__ == "__main__":
    main(sys.argv[1:] or sys.exit(__doc__))
