#!/usr/bin/env python3
"""Fold the rfn-wh-census3 cells into one burned-seconds table per shape: every stage of a served RFD4 design on a
Wormhole chip against its own floor in `ceiling.py::wh_floor`, ranked by seconds above floor.

    python3 -I wh3_fold.py <census3 dir> <ceiling dir> [--json out.json]

Inputs per shape (written by wh3_cells.sh, pulled by the row's tick.d job):
  c?hi<n>b<B>/hi/idle.jsonl   host_idle.py rows: design_s (the whole engine.design), write_s, featurize_s, the gap
                              stamps (card idle between trunk calls, split by owner), AICLK median inside the design
  c?oc<n>b<B>/opcensus.json   one depth-3 trunk call, every ttnn call timed between syncs, plus the untimed call
Seconds a design: a network call is 60 a design (180 passes / depth 3), divided by the batch. The per-op sync charges
each op its dispatch, so site times are scaled by untimed / timed before they are compared with a floor; both are kept.
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

CALLS = 60          # network calls a design, thinking_medium (180 trunk passes at depth 3 on average)
SITE_OF_STEM = {    # generic_op caller file stem -> wh_floor site
    "trimul_fused": "t1", "bmm_res": "contraction", "permute_back_pk": "move", "reblock_permute": "move",
    "trimul_tail": "tail", "pair_trans_fused": "transition", "pair_opm_fused": "outer_residual", "outer_residual": "outer_residual",
    "pair_recycle": "recycle",
}
SHAPES = {"336b4": (352, 336, 4), "128b8": (128, 128, 8)}


def site_of(op):
    if op.startswith("generic_op:"):
        for part in op.split(":", 1)[1].split("<"):
            stem = part.split("@")[-1]
            if stem in SITE_OF_STEM:
                return SITE_OF_STEM[stem]
        return "token track and other kernels"
    return "token track and other kernels"


def fold(d, ceil, key):
    n, real, b = SHAPES[key]
    hi = next(iter(sorted(d.glob(f"c*hi{real}b{b}/hi/idle.jsonl"))), None)
    oc = next(iter(sorted(d.glob(f"c*oc{real}b{b}/opcensus.json"))), None)
    if not hi or not oc:
        return {"shape": key, "missing": [str(p) for p, f in ((hi, "hi"), (oc, "oc")) if not p] or ["hi", "oc"]}
    sys.path.insert(0, str(ceil))
    import ceiling as C  # noqa: E402
    fl = C.wh_floor(b, n=n)
    rows = [json.loads(l) for l in hi.read_text().splitlines() if l.strip()]
    warm = [r for r in rows if r["kind"] == "warm"]
    o = json.loads(oc.read_text())
    scale = o["call_ms_untimed"] / o["timed_total_ms"]
    per = lambda ms: ms * CALLS / b / 1e3
    sites = {}
    for op, r in o["ops"].items():
        s = sites.setdefault(site_of(op), {"ms_call_synced": 0.0, "n": 0, "ops": []})
        s["ms_call_synced"] += r["ms"]; s["n"] += r["n"]; s["ops"].append(op)
    design = st.median(r["design_s"] for r in warm) / b
    write = st.median(r["write_s"] for r in warm) / b
    feat = st.median(r["featurize_s"] for r in rows) / b
    trunk_dev = per(o["call_ms_untimed"])
    gaps = {k: round(st.median(r.get(k, 0.0) for r in warm) / b, 3) for k in sorted(warm[0]) if k.endswith("_s")
            and k not in ("design_s", "write_s", "featurize_s")}
    table = []
    for name, s in sites.items():
        meas = per(s["ms_call_synced"] * scale)
        if name == "recycle":
            f = fl["rest"]["recycle"]; bound = "DRAM bytes"
        elif name in fl["sites"]:
            f = fl["sites"][name]["s_design"]; bound = fl["sites"][name]["binds"]
            bound = "matmul + elementwise (math)" if bound == "math" else "DRAM + gather (dataflow)"
        else:
            f = fl["rest"]["token_track"] + fl["rest"]["pair_bias"] + (0 if "recycle" in sites else fl["rest"]["recycle"]); bound = "launch skeleton + small ops"
        table.append({"stage": name, "measured_s": round(meas, 3), "synced_s": round(per(s["ms_call_synced"]), 3),
                      "floor_s": round(f, 3), "gap_s": round(meas - f, 3), "bound": bound, "launches_a_call": s["n"]})
    outside = design - trunk_dev
    rest_floor = fl["rest"]["pair_build"] + fl["rest"]["pair_init+heads, decoder"]
    table.append({"stage": "outside the trunk call (pair build, heads, sampler, decode, card idle)", "measured_s": round(outside, 3),
                  "floor_s": round(rest_floor + fl["host_s_measured"], 3), "gap_s": round(outside - rest_floor - fl["host_s_measured"], 3),
                  "bound": "host + idle", "detail": gaps})
    table.append({"stage": "featurize + CIF write (billed, outside engine.design)", "measured_s": round(feat + write, 3),
                  "floor_s": C.WH_BILL_FIXED, "gap_s": round(feat + write - C.WH_BILL_FIXED, 3), "bound": "host"})
    table.sort(key=lambda r: -r["gap_s"])
    clk = [r["aiclk_mhz"] for r in warm]
    return {"shape": key, "n": n, "real": real, "batch": b, "tree": o.get("levers"), "warm_rows": len(warm),
            "design_s": round(design, 3), "billed_s": round(design + feat + write, 3), "trunk_device_s": round(trunk_dev, 3),
            "sync_overshoot": round(1 / scale, 3), "floor_billed_s": round(fl["billed_s"], 3),
            "gap_billed_s": round(design + feat + write - fl["billed_s"], 3), "aiclk_mhz": clk,
            "load1": [r["load1"] for r in warm], "card": warm[0]["card"], "digests": [r["digest"] for r in warm], "table": table}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("census3", type=Path)
    ap.add_argument("ceiling", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    out = {k: fold(a.census3, a.ceiling, k) for k in SHAPES}
    for k, f in out.items():
        print(f"== {k}: design {f.get('design_s')} s, billed {f.get('billed_s')} s, floor {f.get('floor_billed_s')}, "
              f"gap {f.get('gap_billed_s')}, AICLK {f.get('aiclk_mhz')}, overshoot {f.get('sync_overshoot')}")
        for r in f.get("table", []):
            print(f"  {r['gap_s']:7.3f}  {r['measured_s']:7.3f}  {r['floor_s']:7.3f}  {r['bound']:30s} {r['stage']}")
        if "missing" in f:
            print("  missing", f["missing"])
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
