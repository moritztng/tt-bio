"""Read the six-target served rate cell: what the program-cache clear costs OpenDDE v2 a real queue.

Arm A clears the ttnn program cache whenever the shape signature changes (shipped). Arm B holds it
(`--hold-program-cache`, measurement only). Cycle 1 of each leg is the first encounter of every
target in that process and carries the trace captures, so the served steady state is cycles 2+.
Legs are grouped by prefix (`w5` = fast, `n5` = normal) so fast and normal are never pooled.

    python3 perf/bxf_ddev2/served6_read.py <served6 dir> [prefix]
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
filt = sys.argv[2] if len(sys.argv) > 2 else None
groups = {}
for f in sorted(root.glob("*/bench.jsonl")):
    leg = f.parent.name
    pfx = leg.split("_", 1)[0]
    if filt and pfx != filt:
        continue
    m = re.search(r"_leg\d+([AB])_", leg)
    arm = "held" if m and m.group(1) == "B" else "clear"
    reps = [json.loads(l) for l in open(f)]
    reps = [r for r in reps if r.get("ev") == "rep"]
    seen, rows = {}, []
    for r in reps:
        n = r["input"]
        seen[n] = seen.get(n, 0) + 1
        rows.append({"cycle": seen[n], "input": n, "fold_s": r["fold_s"], "err": r["err"],
                     "clk": (list(r["aiclk"].values()) or [{}])[0], "digest": r["digest"],
                     "plddt": (r.get("metrics") or {}).get("plddt"),
                     "msa": (r.get("metrics") or {}).get("msa_depth"),
                     "programs": r.get("programs"), "jit": r.get("jit_new"),
                     "refused": r.get("refused"), "finite": r.get("finite")})
    groups.setdefault(pfx, {})[leg] = (arm, rows)

for gi, (pfx, legs) in enumerate(sorted(groups.items())):
    if gi:
        print("\n" + "=" * 78 + "\n")
    print(f"=== mode prefix: {pfx} ===")
    print(f"{'leg':<22} {'arm':<6} {'reps':>4} {'err':>3} {'cyc1 s':>8} {'cyc2+ s':>8} {'clkmed':>7} {'clkmin':>7}")
    agg = {}
    for leg, (arm, rows) in legs.items():
        ok = [r for r in rows if r["fold_s"] and not r["err"]]
        c1 = [r["fold_s"] for r in ok if r["cycle"] == 1]
        c2 = [r["fold_s"] for r in ok if r["cycle"] > 1]
        clk = [r["clk"].get("median") for r in ok if r["clk"].get("median")]
        cmin = [r["clk"].get("min") for r in ok if r["clk"].get("min")]
        print(f"{leg:<22} {arm:<6} {len(rows):>4} {sum(1 for r in rows if r['err']):>3} "
              f"{st.median(c1) if c1 else 0:>8.2f} {st.median(c2) if c2 else 0:>8.2f} "
              f"{st.median(clk) if clk else 0:>7.0f} {min(cmin) if cmin else 0:>7.0f}")
        agg.setdefault(arm, []).extend(c2)

    if {"clear", "held"} <= set(agg) and agg["clear"] and agg["held"]:
        a, b = st.median(agg["clear"]), st.median(agg["held"])
        print(f"\nserved steady state (cycles 2+): clear {a:.2f} s/fold (n={len(agg['clear'])}), "
              f"held {b:.2f} s/fold (n={len(agg['held'])}) -> clear costs {a / b:.4f}x")

    print("\nper target, cycles 2+ (s/fold, and the digest each arm folded):")
    by = {}
    for leg, (arm, rows) in legs.items():
        for r in rows:
            if r["cycle"] > 1 and r["fold_s"] and not r["err"]:
                by.setdefault(r["input"], {}).setdefault(arm, []).append(r)
    print(f"{'target':<12} {'msa':>6} {'clear s':>8} {'held s':>8} {'ratio':>7}  digests clear / held")
    for n, d in sorted(by.items()):
        c = [r["fold_s"] for r in d.get("clear", [])]
        h = [r["fold_s"] for r in d.get("held", [])]
        dc = {r["digest"] for r in d.get("clear", [])}
        dh = {r["digest"] for r in d.get("held", [])}
        msa = next((r["msa"] for r in d.get("clear", []) + d.get("held", []) if r["msa"]), 0)
        ratio = (st.median(c) / st.median(h)) if c and h else 0
        print(f"{n:<12} {msa:>6} {st.median(c) if c else 0:>8.2f} {st.median(h) if h else 0:>8.2f} "
              f"{ratio:>7.4f}  {'/'.join(sorted(dc)) or '-'} / {'/'.join(sorted(dh)) or '-'}")

    bad = [(leg, r) for leg, (_, rows) in legs.items() for r in rows if r["err"] or not r["finite"] or r["refused"]]
    print(f"\nfolds with an error, a non-finite result or a DRAM refusal: {len(bad)}")
    for leg, r in bad[:10]:
        print(f"  {leg} {r['input']} cycle {r['cycle']}: finite={r['finite']} refused={r['refused']} "
              f"err={(r['err'] or '')[-160:]}")
