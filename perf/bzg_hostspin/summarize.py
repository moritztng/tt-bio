#!/usr/bin/env python3
"""Per-arm table of attrib.py JSONs: median s/fold, AICLK, CPU per fold (process, main, completion thread, host
thread), spinwait counters, and the set of CIF digest sets.   python summarize.py out/a.json [out/b.json ...]"""
import json
import statistics as S
import sys
from collections import defaultdict

for path in sys.argv[1:]:
    r = json.load(open(path))
    w = 8
    by = defaultdict(list)
    for b in r["blocks"]:
        by[b["arm"]].append(b)
    print(f"== {path} chip {r['chip']} git {r['git'][:10]} spinwait {r.get('spinwait')}")
    print(f"{'arm':22} {'n':>2} {'s/fold med':>10} {'min-max':>13} {'aiclk':>5} {'proc':>5} {'main':>5} {'native':>6} "
          f"{'host':>5} {'waits':>5} {'slept':>5}")
    for arm, bs in by.items():
        sp = [b["s_per_fold"] for b in bs]
        t = lambda k: S.median(b["threads_per_fold"].get(k, 0) for b in bs)
        sw = [b.get("spinwait_per_fold") or {} for b in bs]
        print(f"{arm:22} {len(bs):2} {S.median(sp):10.4f} {min(sp):6.3f}-{max(sp):6.3f} "
              f"{S.median(b['aiclk'] or 0 for b in bs):5.0f} {S.median(b['proc_cpu_s'] for b in bs) / w:5.2f} "
              f"{S.median(b['main_cpu_s'] for b in bs) / w:5.2f} {t('native:python'):6.2f} {t('bzg-host'):5.2f} "
              f"{S.median(s.get('waits', 0) for s in sw):5.0f} {S.median(s.get('slept_s', 0) for s in sw):5.2f}")
    legs = defaultdict(dict)
    for g in r.get("legs", []):
        legs[g["round"]][g["arm"]] = g["block_mean"]
    arms = list(by)
    if len(arms) > 1:
        base = arms[0]
        for arm in arms[1:]:
            d = [legs[k][arm] - legs[k][base] for k in legs if arm in legs[k] and base in legs[k]]
            print(f"  {arm} - {base}: per-round block-mean deltas {[round(x, 4) for x in d]}")
    dig = {tuple(b["digests"]) for b in r["blocks"] + r.get("warm", []) if b.get("digests")}
    print(f"  CIF digest sets: {len(dig)} {[d[0] for d in dig]}")
