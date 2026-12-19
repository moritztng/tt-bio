"""Turn bench_t1.py --prof records into one table: per arm and leg, ms/call, s/design saved against base, and per RISC
the median core's total and its largest stage shares (gather.hpp T1PROF counters, wall-clock cycles).

    python perf/rfd4/wht1/prof_table.py comp.jsonl
"""
import json
import sys

STAGES = ("wait_src", "gath", "gath_bar", "wr_flush", "wr_issue", "wr_bar", "gout_wait", "gout_wr",
          "z_resv", "z_issue", "z_bar", "mask", "fin")

for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("kind") != "t1":
        continue
    leg = "tri_out" if r["stats"] else "tri_in"
    print(f"\n## {leg} b{r['batch']}  AICLK {r.get('aiclk')}  clock_artifact={r.get('clock_artifact')}")
    print(f"{'arm':<12} {'ms/call':>8} {'saved s/d':>9}  risc    cyc(M)  top stages (share of total)")
    for arm, ms in r["ms"].items():
        saved = r["saved_s_per_design"].get(arm)
        prof = r.get("prof", {}).get(arm, {})
        if "error" in prof:
            print(f"{arm:<12} {ms:>8.3f} {saved:>9.3f}  prof error: {prof['error'][:120]}")
            continue
        first = True
        for risc in ("reader", "writer"):
            p = prof.get(risc)
            if not p:
                continue
            top = sorted(((p["share"][k], k) for k in STAGES), reverse=True)[:5]
            tops = "  ".join(f"{k} {v:.2f}" for v, k in top if v >= 0.01)
            head = f"{arm:<12} {ms:>8.3f} {saved:>9.3f}" if first else " " * 31
            print(f"{head}  {risc:<6} {p['median']['total'] / 1e6:>6.2f}  {tops}")
            first = False
        if first:
            print(f"{arm:<12} {ms:>8.3f} {saved:>9.3f}")
