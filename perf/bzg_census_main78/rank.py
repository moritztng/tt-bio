#!/usr/bin/env python3
"""Rank opburn.py census JSONs by BURNED device ms/fold (and separately by throttle tax).

usage: rank.py out/a.json [out/b.json ...]   (sites matched by op key across chips)
"""
import json, sys

runs = [json.load(open(p)) for p in sys.argv[1:]]
keys = {}
for r in runs:
    for c in r.get("burn", []):
        if "ms_per_fold_burn" in c:
            keys.setdefault(c["op"], []).append(c)
rows = []
for k, cs in keys.items():
    med = lambda f: sorted(c[f] for c in cs)[len(cs) // 2]
    rows.append(dict(op=k, n=cs[0]["n_per_fold"], ms_call=med("ms_per_call"), ms_call_sync=cs[0]["ms_per_call_synced"],
                     burn=med("ms_per_fold_burn"), sync=med("ms_per_fold_synced"), W=med("W_mean"),
                     clk="/".join(str(c["aiclk_med"]) for c in cs), tax=med("throttle_ms_per_fold_burn"), mJ=med("mJ_per_call")))
for title, f in (("burned ms/fold", "burn"), ("throttle tax ms/fold (burn x (1 - AICLK/1350))", "tax")):
    print(f"\n### by {title}\n| # | site | n/fold | burn ms/call | synced ms/call | burn ms/fold | synced ms/fold | W | AICLK | mJ/call | tax ms/fold |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    for i, r in enumerate(sorted(rows, key=lambda r: -r[f]), 1):
        print(f"| {i} | `{r['op']}` | {r['n']:g} | {r['ms_call']:.4f} | {r['ms_call_sync']:.4f} | {r['burn']:.1f} | {r['sync']:.1f} | "
              f"{r['W']:.0f} | {r['clk']} | {r['mJ']:.1f} | {r['tax']:.1f} |")
for r in runs:
    print(f"\nchip {r.get('chip')}: fold arm {json.dumps(r.get('fold', {}).get('s_per_fold', r.get('fold', {}).get('summary', '?')))[:200]}, missed {r.get('burn_missed')}")
