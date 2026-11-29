"""Per-site table of one RFD4 design from a call_prof profile, with each site's floor and what binds it.

    python3 -I site_fold.py <prof dir> <BH|WH> <ceiling.py> <out.json> [<split.json from wh_fold / bh_fold>]

The profile is one network call (three trunk passes); a thinking_medium design is 60 of them, 180 passes.
Seconds are device kernel time (instrument on, so their sum is not a wall), launches are device ops.
The floor of a site is `ceiling.floor` at batch 1 on the roof main ships (HiFi2; bfp8 z on Wormhole):
max(maths at the matmul roof, bytes at the DRAM roof). With the instrument-off split of the same size
the card's idle time inside the trunk call is its synced wall minus the kernel seconds.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

CALLS = 60
FID = {"BH": "HiFi2", "WH": "bfp8z-HiFi2"}
SITE = {"tri_mult_out": "tri_mult_out", "tri_mult_in": "tri_mult_in", "pair_relu": "pair_relu",
        "outer_residual": "outer_residual", "pair_bias": "pair_bias", "recycle": "recycle",
        "pair_write": "pair_block_other", "pair_transition": "pair_block_other", "pair_factors": "pair_block_other",
        "attention": "token_track", "token_transition": "token_track", "adaln": "token_track",
        "ada_scale": "token_track", "residual": "token_track", "cast": "token_track", "masked_copy": "token_track",
        "pass_glue": "token_track",
        "pair_build": "pair_init+heads", "trunk_entry": "pair_init+heads", "collect": "pair_init+heads"}


def main():
    prof, arch, ceiling_py, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
    spec = importlib.util.spec_from_file_location("ceiling", ceiling_py)
    ceiling = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ceiling)
    run, table = json.load(open(prof / "run.json")), json.load(open(prof / "table.json"))
    n = run["n"]
    fl = ceiling.floor(n, 1, arch, FID[arch])
    sites, fams = {}, {}
    for p in table["passes"]:
        for f, c in p["families"].items():
            a = fams.setdefault(f, {"s": 0.0, "launches": 0})
            a["s"] += c["ms"] * CALLS / 1e3
            a["launches"] += c["ops"] * CALLS
    for f, c in fams.items():
        s = sites.setdefault(SITE.get(f, f), {"s": 0.0, "launches": 0, "families": {}})
        s["s"] += c["s"]
        s["launches"] += c["launches"]
        s["families"][f] = {"s": round(c["s"], 3), "launches": c["launches"]}
    gaps = {}
    g = (prof / "gaps.txt").read_text() if (prof / "gaps.txt").exists() else ""
    for f, ms in re.findall(r"gap before (\S+)\s+([\d.]+) ms", g):
        k = SITE.get(f, f)
        gaps[k] = gaps.get(k, 0.0) + float(ms) * CALLS / 1e3
    busy = sum(s["s"] for s in sites.values())
    for k, s in sites.items():
        f = fl["sites"].get(k)
        s.update(s=round(s["s"], 3), share=round(s["s"] / busy, 4), us_per_launch=round(s["s"] / s["launches"] * 1e6, 1),
                 gap_s_profiled=round(gaps.get(k, 0.0), 3))
        if f:
            s.update(tflop=round(f["tflop"], 2), gb=round(f["gb"], 1), math_s=round(f["math_s"], 3),
                     dram_s=round(f["dram_s"], 3), floor_s=round(f["floor_s"], 3), binds=f["binds"],
                     realised=round(f["floor_s"] / s["s"], 3), over_floor_s=round(s["s"] - f["floor_s"], 3))
    pb = fl["sites"]["pair_block"]
    pair_s = sum(sites[k]["s"] for k in (*ceiling.PAIR_SITES, "pair_block_other") if k in sites)
    doc = {"arch": arch, "n": n, "batch": 1, "recipe": "thinking_medium", "calls": CALLS, "trunk_passes": 3 * CALLS,
           "passes_profiled": sum(1 for p in table["passes"] if "pass_glue" in p["families"] or p["ops"] > 100),
           "aiclk": run["aiclk"], "load1": run.get("load"), "card": run.get("card"), "roof": FID[arch],
           "kernel_s": round(busy, 3), "launches": sum(s["launches"] for s in sites.values()),
           "floor_s": round(fl["floor_s"], 3), "realised": round(fl["floor_s"] / busy, 3), "ab_in_l1": fl["ab_in_l1"],
           "pair_block": {"s": round(pair_s, 3), "floor_s": round(pb["floor_s"], 3), "binds": pb["binds"],
                          "realised": round(pb["floor_s"] / pair_s, 3)},
           "launch_floor_s": round(fl["launch_s"], 3),
           "sites": dict(sorted(sites.items(), key=lambda kv: -kv[1]["s"]))}
    m = re.search(r"span ([\d.]+) ms, fw busy ([\d.]+) ms, gaps ([\d.]+) ms", g)
    if m:
        doc["profiled_call_ms"] = {"span": float(m[1]), "fw_busy": float(m[2]), "gaps": float(m[3]),
                                   "note": "instrument on: the gaps carry the profiler's host cost"}
    if len(sys.argv) > 5:
        b1 = json.load(open(sys.argv[5])).get("b1")
        if b1:
            idle = b1["device_s"] - busy
            doc["design_b1_instrument_off"] = {
                "wall_s": b1["wall_s"], "trunk_call_s": b1["device_s"], "kernel_s": round(busy, 3),
                "card_idle_in_call_s": round(idle, 3), "host_outside_call_s": round(b1["wall_s"] - b1["device_s"], 3),
                "kernel_share": round(busy / b1["wall_s"], 4), "idle_share": round(idle / b1["wall_s"], 4),
                "host_share": round(1 - b1["device_s"] / b1["wall_s"], 4), "aiclk_mhz": b1.get("aiclk_mhz")}
    Path(out).write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{arch} {n}: kernel {busy:.2f} s a design, {doc['launches']} launches, floor {fl['floor_s']:.2f} ({doc['realised']})")
    for k, s in doc["sites"].items():
        print(f"  {k:18s} {s['s']:7.3f} s {s['launches']:6d} launches {s['us_per_launch']:8.1f} us  "
              + (f"floor {s['floor_s']:6.3f} ({s['binds']}) realised {s['realised']}" if "floor_s" in s else ""))


if __name__ == "__main__":
    main()
