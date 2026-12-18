#!/usr/bin/env python3
"""Harvest a bxf-ddev2 paired-ABBA round: median timed fold per leg, with clock, load and digest.

Usage: pass2_harvest.py <dir> [<dir> ...]   (each dir holds one leg's bench.jsonl)
Prints one row per leg and, per chip, the pooled base/arm medians and the ratio.
"""
import json, statistics as st, sys, pathlib, collections

def legs(root):
    for d in sorted(pathlib.Path(root).iterdir()):
        f = d / "bench.jsonl"
        if not f.is_file():
            continue
        folds, clk_med, clk_min, digests, load, chip = [], [], [], set(), [], None
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("ev") != "fold" or r.get("fold_s") is None:
                if "fold_s" not in r:
                    continue
            if r.get("kind") != "warm":      # drop the cold rep, keep the warm reps
                continue
            if r.get("fold_s") is None:
                continue
            folds.append(r["fold_s"])
            chip = r.get("chip", chip)
            digests.add(r.get("digest"))
            a = r.get("aiclk") or {}
            for v in a.values():
                clk_med.append(v.get("median")); clk_min.append(v.get("min"))
            la = r.get("loadavg")
            if isinstance(la, (list, tuple)) and la:
                load += [x for x in la if isinstance(x, (int, float))]
            elif isinstance(la, (int, float)):
                load.append(la)
        if folds:
            yield dict(leg=d.name, chip=chip, n=len(folds), med=st.median(folds),
                       clk=(st.median([c for c in clk_med if c]) if any(clk_med) else None),
                       clkmin=(min([c for c in clk_min if c]) if any(clk_min) else None),
                       load=(st.median(load) if load else None),
                       dig=",".join(sorted({d for d in digests if d})[:1]))

def main(roots):
    rows = []
    for root in roots:
        rows += list(legs(root))
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        print(f"{r['leg']:28s} chip={str(r['chip']):>3s} n={r['n']} med={r['med']:8.3f} "
              f"clk={r['clk']}/{r['clkmin']} load={r['load']} dig={r['dig'][:16]}")
        arm = r["leg"].rsplit("_", 1)[-1]          # l3_stack -> stack
        key = r["leg"].split("_")[1]               # chip token c3
        per[key][arm].append(r["med"])
    print()
    for key, arms in sorted(per.items()):
        base = arms.get("base")
        if not base:
            continue
        b = st.median(base)
        out = [f"{key}: base {b:7.3f} (n={len(base)})"]
        for arm, v in sorted(arms.items()):
            if arm == "base":
                continue
            out.append(f"{arm} {st.median(v):7.3f} (n={len(v)}) {b/st.median(v):.4f}x")
        print("  ".join(out))

if __name__ == "__main__":
    main(sys.argv[1:] or ["."])
