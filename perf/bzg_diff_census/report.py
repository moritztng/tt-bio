#!/usr/bin/env python3
"""Summarise a diff_census.py JSON: per-step split, call counts B=8 vs B=1, top kernels against their roofs.

    python3 perf/bzg_diff_census/report.py out/dc_c0.json [--top 10] [--dram-gbs 430] [--tflops 99]
"""
import argparse, json, collections

ap = argparse.ArgumentParser()
ap.add_argument("json")
ap.add_argument("--top", type=int, default=10)
ap.add_argument("--dram-gbs", type=float, default=430.0)
ap.add_argument("--tflops", type=float, default=99.0, help="HiFi4 bf16 roof at ~1340 MHz; HiFi2 ~171")
a = ap.parse_args()
d = json.load(open(a.json))
B = d["B"]
print(f"git {d['git']}  chip {d['visible']}  B={B}  warm {d.get('warm_s')} s/batch")
if "plain" in d:
    p = d["plain"]; print(f"plain {p['s_per_fold']} s/fold  {p['clock_line']}  load {p['loadavg']}")
for k, s in d.get("steps", {}).items():
    print(f"steps {k}: sample {s['sample_s']} s, {s['n_steps']} steps, median {s['step_ms_median']} ms "
          f"(min {s['step_ms_min']}), host between steps {s['host_between_steps_s']} s, {s['clock_line']}")
for k, c in d.get("count", {}).items():
    print(f"count {k}: {c['calls_in_step']} calls/step  {c['by_region']}")
if "count" in d:
    sh = d["count"].get(f"B{B}", {}).get("shapes", {})
    print("matmul/linear/sdpa shapes at the serving width (first call per site):")
    for k, v in list(sh.items())[:40]:
        print(f"  {k}: {v}")
o = d.get("ops")
if o:
    ns = len(o["steps"])
    print(f"ops: synced {o['synced_ms_per_step']} ms/step (floor {o['op_floor_ms']} ms/call), "
          f"{o['clock_line']}  load {o['loadavg']}")
    print("by region ms/step:", o["by_region_ms_per_step"])
    rows = o["rows"]
    calls = sum(r["calls_per_step"] for r in rows)
    print(f"calls/step timed: {calls:.0f}; floor x calls = {calls * o['op_floor_ms']:.1f} ms/step")
    byop = collections.Counter()
    for r in rows:
        byop[r["op"]] += r["ms_per_step"]
    print("by op ms/step:", {k: round(v, 2) for k, v in byop.most_common(12)})
    print(f"\ntop {a.top} sites (ms/step synced, device ~= synced - floor):")
    for r in rows[:a.top]:
        dev_ms = max(r["ms_per_call"] - o["op_floor_ms"], 1e-6)
        bfl = r["bytes"] / (a.dram_gbs * 1e9) * 1e3
        ffl = r["flops"] / (a.tflops * 1e12) * 1e3
        print(f"  {r['ms_per_step']:7.3f} ms/step  {r['calls_per_step']:5.1f} calls  {r['ms_per_call']:.3f} ms/call  "
              f"{r['region']:16s} {r['site']} {r['op']}  bytes {r['bytes']/1e6:.1f} MB (floor {bfl:.3f} ms, "
              f"{bfl/dev_ms:.0%})  flops {r['flops']/1e9:.2f} G (floor {ffl:.3f} ms, {ffl/dev_ms:.0%})  ins {r['ins']}")
