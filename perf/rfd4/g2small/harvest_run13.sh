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
# The b192 l64 ABBA: keepacc (A) over ship (B), plus where the best leg sits against the 3.00x line.
python3 - "$S/SUMMARY.json" >> "$S/SUMMARY.txt" 2>&1 <<'PY'
import json, sys
TARGET = 1.14501
d = json.load(open(sys.argv[1])); a = {x["name"]: x for x in d["arms"]}
A = [a.get(k) for k in ("128_b192_l64_keepacc_a1", "128_b192_l64_keepacc_a2")]
B = [a.get(k) for k in ("128_b192_l64_ship_b1", "128_b192_l64_ship_b2")]
if all(A + B):
    ka = sum(x["dps_med"] for x in A) / 2; sh = sum(x["dps_med"] for x in B) / 2
    win = ka / sh - 1
    clk = [(x["name"], x["aiclk_med"], x["aiclk_min"]) for x in A + B]
    print(f"\nkeepacc ABBA 128 b192 l64: keepacc {ka:.5f} vs ship {sh:.5f} = {win*100:+.2f} %; "
          f"keepacc at {3.00*ka/TARGET:.3f}x, {100*(TARGET/ka-1):+.2f} % from the 3.00x line; aiclk {clk}")
    d["keepacc_abba_b192"] = {"keepacc_dps": round(ka, 5), "ship_dps": round(sh, 5),
                              "win_pct": round(win * 100, 3), "g2_ratio": round(3.00 * ka / TARGET, 3),
                              "aiclk": clk}
else:
    print("\nb192 ABBA: incomplete, legs present:", [k for k in a if "b192" in k])
best = max((x for x in d["arms"] if x["name"] != "128_b32_base"), key=lambda x: x["dps_max"], default=None)
if best:
    print(f"best single batch: {best['name']} {best['dps_max']:.5f} dps = {3.00*best['dps_max']/TARGET:.3f}x "
          f"(AICLK med {best['aiclk_med']} min {best['aiclk_min']})")
    d["best_batch"] = {"name": best["name"], "dps": best["dps_max"],
                       "g2_ratio": round(3.00 * best["dps_max"] / TARGET, 3)}
json.dump(d, open(sys.argv[1], "w"), indent=1)
PY
echo "$(date -u +%FT%TZ) harvested Run 13 into $S" >> /home/moritz/.coworker/artifacts/rfn-bh-small/tick.log
