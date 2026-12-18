"""Summarise a BZG timing chain: read_cells.py <cell dir> [test arm] [base arm] (c<chip>-<arm>/out/<name>.json).

Per leg: block-median s/fold, AICLK median of blocks, clock artifacts, digest sets. Per chip: test minus base for
each ABBA pair (p1, p2 run back to back on the same chip). Pooled: median of the per-chip test and base medians and
of the paired deltas, split by test width. Arm names default to the ship cell's `ship` against `base`; any other
pair of leg-name tokens works, so a later chain can say what its two arms actually are instead of borrowing
`ship` for something that is not the ship stack.
"""
import json
import pathlib
import re
import statistics
import sys

TEST = sys.argv[2] if len(sys.argv) > 2 else "ship"
BASE = sys.argv[3] if len(sys.argv) > 3 else "base"

legs = {}
for f in sorted(pathlib.Path(sys.argv[1]).glob("c*-*/out/*.json")):
    m = re.fullmatch(rf"({re.escape(TEST)}|{re.escape(BASE)})_w(\d+)_c(\d+)_p(\d+)", f.stem)
    if not m:
        continue
    s = json.loads(f.read_text()).get("summary")
    if not s:
        print(f"{f.stem}: no summary (leg failed)")
        continue
    legs[f.stem] = dict(arm=m[1], w=int(m[2]), chip=int(m[3]), p=int(m[4]), spf=s["block_median_s_per_fold"],
                        clk=s["aiclk_median_of_blocks"], art=s["n_clock_artifacts"], n=s["n_blocks"],
                        cv=s["cv_pct"], dig=s["steady_digest_sample"][:1], same=s["all_digests_identical"])

print("leg                    s/fold   AICLK  blocks  CV%   clock-artifacts  digests-stable")
for k, v in sorted(legs.items(), key=lambda kv: (kv[1]["chip"], kv[1]["p"], kv[1]["arm"])):
    print(f"{k:22s} {v['spf']:.4f}  {v['clk']}  {v['n']:6d}  {v['cv']:.2f}  {v['art']:15d}  {v['same']}")

for w in sorted({v["w"] for v in legs.values() if v["arm"] == TEST}):
    ship = [v for v in legs.values() if v["arm"] == TEST and v["w"] == w]
    chips = sorted({v["chip"] for v in ship})
    base = [v for v in legs.values() if v["arm"] == BASE and v["chip"] in chips]
    deltas = []
    for v in ship:
        b = legs.get(f"{BASE}_w{w}_c{v['chip']}_p{v['p']}") or legs.get(f"{BASE}_w8_c{v['chip']}_p{v['p']}")
        if b:
            deltas.append(v["spf"] - b["spf"])
    print(f"\n{TEST} w{w} on chips {chips}: {len(ship)} {TEST} legs, {len(base)} {BASE} legs, {len(deltas)} pairs")
    if ship and base:
        print(f"  {TEST} median {statistics.median(v['spf'] for v in ship):.4f} s/fold "
              f"@ AICLK {statistics.median(v['clk'] for v in ship):.0f} MHz")
        print(f"  {BASE} median {statistics.median(v['spf'] for v in base):.4f} s/fold "
              f"@ AICLK {statistics.median(v['clk'] for v in base):.0f} MHz")
    if deltas:
        print(f"  paired delta median {statistics.median(deltas):+.4f} s/fold "
              f"(range {min(deltas):+.4f} .. {max(deltas):+.4f})")
