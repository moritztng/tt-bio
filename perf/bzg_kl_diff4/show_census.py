#!/usr/bin/env python3
"""Print a B=8 diffusion census json as region + per-op tables (gap to roof, device ms/step)."""
import json
import sys

d = json.load(open(sys.argv[1]))
o = d["ops_B8"]
t = d["traced_B8"]
print("git", d["git"], "cold", d["cold_s"], "warm", d["warm_s"])
print("TRACED", {k: t[k] for k in ("s_per_fold", "diff_s_per_fold", "step_ms_median", "host_between_steps_s", "loadavg")})
print(t["clock_line"])
print("OPS", {k: o[k] for k in ("op_floor_ms", "total_calls_per_step", "synced_ms_per_step",
                                "device_ms_per_step", "roof_ms_per_step", "gap_ms_per_step", "loadavg")})
print(o["clock_line"])
for k, v in o["by_region"].items():
    print(" ", k, v)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
for title, key in (("TOP BY DEVICE", "top_by_device"), ("TOP BY GAP", "top_by_gap")):
    print("===", title, "===")
    for r in o[key][:n]:
        print("%7.3f roof=%6.3f n=%5.1f %-6s %-15s %-22s %s" % (
            r["device_ms_per_step"], r["roof_ms_per_step"], r["calls_per_step"],
            r["limiter"], r["region"], r["op"], r["site"][:95]))
