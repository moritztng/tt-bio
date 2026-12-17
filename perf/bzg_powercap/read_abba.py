"""Summarise the 130 W vs 160 W ABBA: read_abba.py <cell dir> <out dir>.

Per leg: block-median s/fold, AICLK median of blocks, digest, and from the 30 s telemetry probe the mean vcore power,
the hottest ASIC and GDDR reading and the clock arbiter that bound most often. Per chip and pair: 160 W minus 130 W.
Pooled: medians of both arms and of the paired deltas, and whether every leg on a chip produced the same digest.
"""
import collections
import json
import pathlib
import re
import statistics
import sys

ARB = {0: "FMAX", 1: "TDP", 2: "FAST_TDC", 3: "TDC", 4: "THERMAL", 5: "BOARD_POWER", 6: "VOLTAGE", 7: "GDDR_THERMAL"}
cell, out = map(pathlib.Path, sys.argv[1:3])
telem = collections.defaultdict(list)
for f in out.glob("telem_c*.tsv"):
    for line in f.read_text().splitlines():
        parts = line.split("\t")
        m = re.search(r"tdp_w (\d+) aiclk (\d+) ceil \S+ max_arb (\d+) asic_c ([\d.-]+) gddr_c ([\d.-]+)", parts[-1])
        if len(parts) == 3 and m:
            telem[parts[1]].append([float(x) for x in m.groups()])

legs = {}
for f in sorted(cell.glob("c*/out/tdp*.json")):
    m = re.fullmatch(r"tdp(\d+)_c(\d+)_p(\d+)", f.stem)
    s = json.loads(f.read_text()).get("summary")
    if not (m and s):
        print(f"{f.stem}: no summary (leg failed)")
        continue
    t = [r for r in telem[f.stem] if r[1] > 1000]  # loaded samples only
    legs[f.stem] = dict(w=int(m[1]), chip=int(m[2]), p=int(m[3]), spf=s["block_median_s_per_fold"],
                        clk=s["aiclk_median_of_blocks"], n=s["n_blocks"], cv=s["cv_pct"],
                        dig=s["steady_digest_sample"][0], same=s["all_digests_identical"],
                        pw=statistics.mean(r[0] for r in t) if t else float("nan"),
                        asic=max((r[3] for r in t), default=float("nan")),
                        gddr=max((r[4] for r in t), default=float("nan")),
                        arb=ARB.get(collections.Counter(int(r[2]) for r in t).most_common(1)[0][0], "?") if t else "-")

print("leg               s/fold  AICLK  blocks  CV%   W(load)  ASICmax  GDDRmax  arbiter  digest      stable")
for k, v in sorted(legs.items(), key=lambda kv: (kv[1]["chip"], kv[1]["p"], kv[1]["w"])):
    print(f"{k:16s} {v['spf']:.4f}  {v['clk']:6}  {v['n']:5d}  {v['cv']:.2f}  {v['pw']:7.1f}  {v['asic']:7.1f}  "
          f"{v['gddr']:7.1f}  {v['arb']:7s}  {str(v['dig'])[:10]:10s}  {v['same']}")

deltas = []
for v in legs.values():
    b = legs.get(f"tdp130_c{v['chip']}_p{v['p']}")
    if v["w"] == 160 and b:
        deltas.append(v["spf"] - b["spf"])
for w in (130, 160):
    a = [v for v in legs.values() if v["w"] == w]
    if a:
        print(f"\n{w} W: {len(a)} legs, median {statistics.median(v['spf'] for v in a):.4f} s/fold "
              f"@ AICLK {statistics.median(v['clk'] for v in a):.0f} MHz")
if deltas:
    print(f"paired delta 160 W - 130 W: median {statistics.median(deltas):+.4f} s/fold over {len(deltas)} pairs "
          f"(range {min(deltas):+.4f} .. {max(deltas):+.4f}, {sum(d < 0 for d in deltas)} negative)")
for c in sorted({v["chip"] for v in legs.values()}):
    digs = {v["w"]: set() for v in legs.values()}
    for v in legs.values():
        if v["chip"] == c:
            digs[v["w"]].add(str(v["dig"]))
    print(f"chip {c} digests 130 W {sorted(digs.get(130, []))} 160 W {sorted(digs.get(160, []))} "
          f"match={digs.get(130) == digs.get(160) and len(digs.get(130, ())) == 1}")
