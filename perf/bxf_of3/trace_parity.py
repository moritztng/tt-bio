#!/usr/bin/env python3
"""Pair each trunk-trace arm with its baseline: digest must match, then report CPU and wall deltas."""
import json, pathlib, sys

d = pathlib.Path(sys.argv[1])
r = {p.stem: json.loads(p.read_text()) for p in d.glob("*.json")}
ok = True
for b, t in (("base_normal", "n_trunk_trace"), ("base_fast", "f_trunk_trace")):
    if b not in r or t not in r:
        print("MISSING", b, t); ok = False; continue
    B, T = r[b], r[t]
    same = bool(B["cif_sha"]) and B["cif_sha"] == T["cif_sha"]
    print(f"{t}: sha {T['cif_sha']} vs {B['cif_sha']} same={same} "
          f"main_cpu {B['main_cpu_median_s']}->{T['main_cpu_median_s']} "
          f"wall {B['wall_median_s']}->{T['wall_median_s']} "
          f"clk {B['aiclk_median']}/{T['aiclk_median']} plddt {B['plddt']}/{T['plddt']}")
    ok = ok and same
sys.exit(0 if ok else 1)
