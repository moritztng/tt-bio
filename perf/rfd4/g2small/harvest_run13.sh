#!/usr/bin/env bash
# Pull Run 13 off qb1 when its window ends and summarise it into state. Idempotent: does nothing
# once state/rfn/g2small/out13/SUMMARY.json exists.
set -uo pipefail
S=/home/moritz/.coworker/state/rfn/g2small/out13
WT=/home/moritz/.coworker/wt/rfn-bh-small
R=/home/ttuser/scratch/rfn-bh-small/out13
[ -f "$S/SUMMARY.json" ] && exit 0
timeout 20 ssh -o BatchMode=yes qb1 "tail -2 $R/run13.log 2>/dev/null | grep -qE 'Run 13 ALLDONE|run_booked. exiting rc='" || exit 0
mkdir -p "$S"
timeout 300 rsync -a --exclude 'b[0-9]*/' qb1:"$R/" "$S/" || exit 0
python3 "$WT/perf/rfd4/g2small/harvest_fair.py" "$S" --base 128_b32_base --target-dps 1.14501 \
  --json "$S/SUMMARY.json" > "$S/SUMMARY.txt" 2>&1
# The trunk_trace ABBA (A = keepacc, B = keepacc + trunk_trace) and where the best leg sits.
python3 - "$S/SUMMARY.json" >> "$S/SUMMARY.txt" 2>&1 <<'ZPY'
import json, sys
TARGET = 1.14501
d = json.load(open(sys.argv[1])); a = {x["name"]: x for x in d["arms"]}
A = [a.get(k) for k in ("128_b128_l64_keepacc_a1", "128_b128_l64_keepacc_a2")]
B = [a.get(k) for k in ("128_b128_l64_katrace_b1", "128_b128_l64_katrace_b2")]
if all(A + B):
    ka = sum(x["dps_med"] for x in A) / 2; tr = sum(x["dps_med"] for x in B) / 2
    win = tr / ka - 1
    clk = [(x["name"], x["aiclk_med"], x["aiclk_min"]) for x in A + B]
    v = "KEEP (>= 2.0 %, D-rfn-251)" if win >= 0.02 else "NO (< 2.0 %)"
    print(f"\ntrunk_trace ABBA 128 b128 l64: trace {tr:.5f} vs keepacc {ka:.5f} = {win*100:+.2f} % -> {v}; "
          f"traced arm at {3.00*tr/TARGET:.3f}x, {100*(TARGET/tr-1):+.2f} % from the 3.00x line; aiclk {clk}")
    dg = {x["name"]: x.get("digests") for x in A + B}
    same = len({json.dumps(v2, sort_keys=True) for v2 in dg.values() if v2}) == 1
    print(f"digests across all four legs identical: {same} (trunk_trace changes no arithmetic)")
    d["trace_abba"] = {"keepacc_dps": round(ka, 5), "trace_dps": round(tr, 5),
                       "win_pct": round(win * 100, 3), "verdict": v,
                       "g2_ratio": round(3.00 * tr / TARGET, 3), "digests_identical": same, "aiclk": clk}
else:
    print("\ntrace ABBA: incomplete, legs present:", [k for k in a if "b128_l64" in k])
for nm in ("128_b192_l64_katrace", "128_b192_l64_keepacc"):
    x = a.get(nm)
    if x:
        print(f"{nm}: med {x['dps_med']:.5f} max {x['dps_max']:.5f} = {3.00*x['dps_max']/TARGET:.3f}x best batch "
              f"(AICLK med {x['aiclk_med']} min {x['aiclk_min']})")
best = max((x for x in d["arms"] if x["name"] != "128_b32_base"), key=lambda x: x["dps_max"], default=None)
if best:
    print(f"best single batch: {best['name']} {best['dps_max']:.5f} dps = {3.00*best['dps_max']/TARGET:.3f}x")
    d["best_batch"] = {"name": best["name"], "dps": best["dps_max"],
                       "g2_ratio": round(3.00 * best["dps_max"] / TARGET, 3)}
json.dump(d, open(sys.argv[1], "w"), indent=1)
ZPY
echo "$(date -u +%FT%TZ) harvested Run 13 into $S" >> /home/moritz/.coworker/artifacts/rfn-bh-small/tick.log
