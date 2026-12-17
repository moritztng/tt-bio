#!/usr/bin/env python3
"""Print a diff_census json with a burn arm: plain s/fold, ops by region, top sites joined with their burn."""
import json
import sys

d = json.load(open(sys.argv[1]))
n = int(sys.argv[2]) if len(sys.argv) > 2 else 24
p, o = d.get("plain", {}), d.get("ops", {})
print("git", d.get("git"), "cold", d.get("cold_s"), "warm", d.get("warm_s"))
print("PLAIN s/fold", p.get("s_per_fold"), p.get("clock_line"))
print("OPS synced ms/step", o.get("synced_ms_per_step"), "floor", o.get("op_floor_ms"), o.get("clock_line"))
for k, v in (o.get("by_region_ms_per_step") or {}).items():
    print("  %-22s %7.3f ms/step" % (k, v))
burn = {b.get("key"): b for b in d.get("burn", [])}
print("%8s %6s %8s %8s %6s %6s %7s %7s  %s" % ("ms/step", "n", "ms/call", "burn_ms", "W", "AICLK", "mJ", "thr_ms", "region|site|op"))
for r in (o.get("rows") or [])[:n]:
    k = f"{r['region']}|{r['site']}|{r['op']}"
    b = burn.get(k, {})
    print("%8.3f %6.1f %8.4f %8s %6s %6s %7s %7s  %s" % (
        r["ms_per_step"], r["calls_per_step"], r["ms_per_call"], b.get("ms_per_call", "-"), b.get("W_mean", "-"),
        b.get("aiclk_med", "-"), b.get("mJ_per_call", "-"), b.get("throttle_ms_per_step", "-"), k[:110]))
print("burn_missed", d.get("burn_missed"), "burn_fold_error", d.get("burn_fold_error"))
