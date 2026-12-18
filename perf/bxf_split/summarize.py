"""Read the bxf-split timed A/B legs (perf/bxf_split/lane.py output) and print the cells.

Usage: python3 perf/bxf_split/summarize.py artifacts/bxf-split/abba3

Warm folds only (the cold call is excluded). Per design: wall, device fold, post-fold lane.
Every cell carries the AICLK range and loadavg range sampled during its folds, and the
digests of A and B are compared fold by fold.
"""
import json
import statistics as st
import sys
from pathlib import Path

PAIRS = [("b4", ["A4a", "A4b"], ["B4a", "B4b"]), ("b1 page", ["A1"], ["B1"]), ("b16 served", ["A16"], ["B16"])]


def warm(out, tags):
    folds = []
    for t in tags:
        p = out / f"{t}.json"
        if p.exists():
            folds += [f for f in json.loads(p.read_text())["folds"] if f["tag"] != "cold"]
    return folds


def cell(folds):
    n = folds[0]["per_call"]
    per = lambda k: st.median(f[k] for f in folds) / n
    clk = [c for f in folds for c in (f["aiclk"]["min"], f["aiclk"]["max"])]
    load = [float(f["loadavg"][0]) for f in folds]
    return {"n": len(folds), "wall": per("wall_s"), "fold": per("fold_s"), "post": per("post_s"),
            "aiclk": (min(clk), st.median(f["aiclk"]["median"] for f in folds), max(clk)),
            "load": (min(load), max(load)), "digests": {tuple(sorted(f["digests"].items())) for f in folds}}


def main(out):
    out = Path(out)
    for name, a_tags, b_tags in PAIRS:
        a, b = warm(out, a_tags), warm(out, b_tags)
        if not a or not b:
            print(f"{name}: missing ({len(a)} A, {len(b)} B warm folds)")
            continue
        A, B = cell(a), cell(b)
        same = A["digests"] == B["digests"] and len(A["digests"]) == 1
        print(f"{name}: per design A wall {A['wall']:.3f} s (fold {A['fold']:.3f}, post {A['post']:.3f}) n={A['n']}"
              f" | B wall {B['wall']:.3f} s (fold {B['fold']:.3f}, post {B['post']:.3f}) n={B['n']}"
              f" | A/B wall {A['wall'] / B['wall']:.4f}, post saved {A['post'] - B['post']:+.3f} s/design"
              f" | AICLK A {A['aiclk'][0]}-{A['aiclk'][2]} med {A['aiclk'][1]:.0f}, B {B['aiclk'][0]}-{B['aiclk'][2]} med {B['aiclk'][1]:.0f}"
              f" | load1 A {A['load'][0]:.1f}-{A['load'][1]:.1f}, B {B['load'][0]:.1f}-{B['load'][1]:.1f}"
              f" | digests {'identical' if same else 'DIFFER'}")


if __name__ == "__main__":
    main(sys.argv[1])
