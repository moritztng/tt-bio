"""Summarise a bzg-ship-cell timing chain: read_cells.py <cell dir> (holds c<chip>-<arm>/out/<name>.json).

Per leg: block-median s/fold, AICLK median of blocks, clock artifacts, digest sets. Per chip: ship minus base for
each ABBA pair (p1, p2 run back to back on the same chip). Pooled: median of the per-chip ship and base medians and
of the paired deltas, split by ship width.
"""
import json
import pathlib
import re
import statistics
import sys

legs = {}
for f in sorted(pathlib.Path(sys.argv[1]).glob("c*-*/out/*.json")):
    m = re.fullmatch(r"(ship|base)_w(\d+)_c(\d+)_p(\d+)", f.stem)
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

for w in sorted({v["w"] for v in legs.values() if v["arm"] == "ship"}):
    ship = [v for v in legs.values() if v["arm"] == "ship" and v["w"] == w]
    chips = sorted({v["chip"] for v in ship})
    base = [v for v in legs.values() if v["arm"] == "base" and v["chip"] in chips]
    deltas = []
    for v in ship:
        b = legs.get(f"base_w8_c{v['chip']}_p{v['p']}")
        if b:
            deltas.append(v["spf"] - b["spf"])
    print(f"\nship w{w} on chips {chips}: {len(ship)} ship legs, {len(base)} base legs, {len(deltas)} pairs")
    if ship and base:
        print(f"  ship median {statistics.median(v['spf'] for v in ship):.4f} s/fold "
              f"@ AICLK {statistics.median(v['clk'] for v in ship):.0f} MHz")
        print(f"  base median {statistics.median(v['spf'] for v in base):.4f} s/fold "
              f"@ AICLK {statistics.median(v['clk'] for v in base):.0f} MHz")
    if deltas:
        print(f"  paired delta median {statistics.median(deltas):+.4f} s/fold "
              f"(range {min(deltas):+.4f} .. {max(deltas):+.4f})")
