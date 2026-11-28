#!/usr/bin/env python3
"""Turn zones.jsonl (zones.py) into the split model.py could only calibrate: per size, where an iteration goes, which
part is fixed per iteration and which scales with the q tile rows, and what the exp and the row-sum pack cost a score
tile. Seconds a fold are today's site seconds scaled by cycles saved over cycles an iteration (cores run in parallel,
so an iteration's cycles are the call's).

    python split.py zones.jsonl
"""
import collections, json, sys

TODAY = {1024: 34.8, 512: 4.16, 256: 0.76}   # trunk tri-att SDPA device s a production fold (SITE1024 / TRUNK)
STAGES = ("TA_QWAIT", "TA_KWAIT", "TA_QK", "TA_MAX", "TA_SUBEXP", "TA_VWAIT", "TA_PV", "TA_CORR", "TA_RSUM", "TA_RECIP",
          "TA_NORM")
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
by_s = collections.defaultdict(list)
for r in rows:
    if "zones" not in r or "TA_ITER" not in r["zones"]:
        print(f"{r['arm']}: no zones ({ {k: r[k] for k in ('declined', 'error', 'no_csv') if k in r} })")
        continue
    z, it = r["zones"], r["zones"]["TA_ITER"]
    qc, kc = r["pick"][0], r["pick"][1]
    r["qt"], r["kt"], r["tiles"] = qc // 32, kc // 32, (qc // 32) * (r["S"] // 32)
    # per-iteration cycles of a zone: its median times its instances an iteration (k chunks for the loop stages)
    r["per"] = {s: z[s]["med"] * z[s]["n"] / it["n"] for s in STAGES if s in z}
    r["iter"], r["hand"] = it["med"], it["med"] - sum(r["per"].values())
    by_s[r["S"]].append(r)
    print(f"\n{r['arm']}  pick {r['pick']}  cores {r['cores']}  iterations/core {r['iters_per_core']}  "
          f"AICLK {r.get('aiclk')}  ITER n {it['n']} med {it['med']:.0f} (p10 {it['p10']}, p90 {it['p90']}) cycles, "
          f"{r['tiles']} score tiles, {it['med'] / r['tiles']:.1f} cycles/tile all in")
    print("  " + "  ".join(f"{s[3:]} {c:.0f} ({c / it['med']:.0%})" for s, c in r["per"].items())
          + f"  hand-offs {r['hand']:.0f} ({r['hand'] / it['med']:.0%})")

for S, arms in sorted(by_s.items(), reverse=True):
    plain = sorted((a for a in arms if not a["ablate"]), key=lambda a: a["qt"])
    served = next((a for a in plain if a["pick"][2] != "explicit"), None)
    if served is None:
        continue
    print(f"\n== {S}: served q{served['pick'][0]} k{served['pick'][1]}, {served['iter']:.0f} cycles an iteration, "
          f"{TODAY[S]} s a fold today")
    sec = lambda cyc: TODAY[S] * cyc / served["iter"]   # noqa: E731
    same_k = [a for a in plain if a["kt"] == served["kt"]]
    if len({a["qt"] for a in same_k}) >= 2:
        lo, hi = same_k[0], same_k[-1]
        fixed_total = 0.0
        print(f"  fixed per iteration / slope per q tile row, from q tile rows {lo['qt']} and {hi['qt']}:")
        for s in STAGES + ("hand", "iter"):
            a, b = (lo[s], hi[s]) if s in ("hand", "iter") else (lo["per"].get(s), hi["per"].get(s))
            if a is None or b is None:
                continue
            slope = (b - a) / (hi["qt"] - lo["qt"])
            fixed = a - slope * lo["qt"]
            fixed_total += fixed if s not in ("iter",) else 0.0
            print(f"    {s:10s} fixed {fixed:8.0f}  per row {slope:8.0f}  per score tile {slope / served['kt']:6.1f}"
                  f"   fixed share of served {fixed / served['iter']:.0%} = {sec(fixed):.2f} s")
        it_slope = (hi["iter"] - lo["iter"]) / (hi["qt"] - lo["qt"])
        F = lo["iter"] - it_slope * lo["qt"]
        print(f"  F (iteration intercept) {F:.0f} cycles = {sec(F):.2f} s a fold; c {it_slope / served['kt']:.1f} cycles/tile "
              f"(model.py at 1024: F 14056, c 175.7)")
        print(f"  lever A range: F halved {TODAY[S] - sec(F / 2):.2f} s, F removed {TODAY[S] - sec(F):.2f} s")
    for a in arms:
        if a["ablate"]:
            d = served["iter"] - a["iter"]
            ds = served["per"].get("TA_SUBEXP", 0) - a["per"].get("TA_SUBEXP", 0)
            print(f"  without {'+'.join(a['ablate'])}: iteration -{d:.0f} cycles ({d / served['tiles']:.1f}/tile, "
                  f"{sec(d):.2f} s a fold), SUBEXP zone -{ds:.0f} ({ds / served['tiles']:.1f}/tile)")
    tail = sum(served["per"].get(s, 0) for s in ("TA_RSUM", "TA_RECIP", "TA_NORM"))
    waits = sum(served["per"].get(s, 0) for s in ("TA_QWAIT", "TA_KWAIT", "TA_VWAIT"))
    print(f"  served: waits {waits:.0f} ({sec(waits):.2f} s), tail {tail:.0f} ({sec(tail):.2f} s), "
          f"RSUM alone {served['per'].get('TA_RSUM', 0):.0f} ({sec(served['per'].get('TA_RSUM', 0)):.2f} s), "
          f"hand-offs {served['hand']:.0f} ({sec(served['hand']):.2f} s)")
