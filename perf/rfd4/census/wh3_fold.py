#!/usr/bin/env python3
"""Fold the rfn-wh-census3 cells into one burned-seconds table per shape: every stage of a served RFD4 design on a
Wormhole chip against its own floor in `ceiling.py::wh_floor`, ranked by seconds above floor.

    python3 -I wh3_fold.py <census3 dir> <ceiling dir> [--json out.json]

Inputs per shape (written by wh3_cells.sh, pulled by the row's tick.d job):
  c?hi<n>b<B>/hi/idle.jsonl   host_idle.py rows: design_s (the whole engine.design), write_s, featurize_s, the gap
                              stamps (card idle between trunk calls, split by owner), AICLK median inside the design
  c?oc<n>b<B>/opcensus.json   one depth-3 trunk call, every ttnn call timed between syncs, plus the untimed call
Seconds a design: a network call is 60 a design (180 passes / depth 3), divided by the batch. Per-op sync adds a
constant per-call overhead (~54 us/call at both shapes) concentrated on the ~3,500 small token/alloc calls rather than
the 210 big pair kernels; we solve for that uniform per-call cost capped at op duration so pair kernels are not
artificially deflated below their physics floor, and keep synced and proportionally scaled values alongside.
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

CALLS = 60          # network calls a design, thinking_medium (180 trunk passes at depth 3 on average)
SITE_OF_FN = {      # generic_op fn@file -> wh_floor site (checked before stem)
    "_t1_launches@trimul_tail": "t1",
    "fused_in_ln@trimul_tail": "t1",
    "fused_tail_ln@trimul_tail": "tail",
}
SITE_OF_STEM = {    # generic_op caller file stem -> wh_floor site
    "trimul_fused": "t1", "bmm_res": "contraction", "permute_back_pk": "move", "reblock_permute": "move",
    "trimul_tail": "tail", "pair_trans_fused": "transition", "pair_swiglu_ws": "transition",
    "pair_opm_fused": "outer_residual", "outer_residual": "outer_residual",
    "pair_recycle": "recycle", "trunk_bias_fused": "pair_bias", "dit_pair_bias": "pair_bias",
}
SHAPES = {"336b4": (352, 336, 4), "128b8": (128, 128, 8)}


def site_of(op):
    if op.startswith("generic_op:"):
        parts = op.split(":", 1)[1].split("<")
        for part in parts:
            if part in SITE_OF_FN:
                return SITE_OF_FN[part]
        for part in parts:
            stem = part.split("@")[-1]
            if stem in SITE_OF_STEM:
                return SITE_OF_STEM[stem]
        return "token_track"
    return "token_track"


def solve_sync_overhead_ms(ops, overshoot_ms):
    """Uniform per-call sync overhead c (ms) capped at each op's duration so sum(min(ms, n*c)) == overshoot_ms."""
    if overshoot_ms <= 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if sum(min(r["ms"], r["n"] * mid) for r in ops.values()) < overshoot_ms:
            lo = mid
        else:
            hi = mid
    return lo


def fold(d, ceil, key):
    n, real, b = SHAPES[key]
    hi = next(iter(sorted(d.glob(f"c*hi{real}b{b}/hi/idle.jsonl"))), None)
    oc = next(iter(sorted(d.glob(f"c*oc{real}b{b}/opcensus.json"))), None)
    if not hi or not oc:
        return {"shape": key, "missing": [str(p) for p, f in ((hi, "hi"), (oc, "oc")) if not p] or ["hi", "oc"]}
    sys.path.insert(0, str(ceil))
    import ceiling as C  # noqa: E402
    fl = C.wh_floor(b, n=n, structure="today")
    fl_fused = C.wh_floor(b, n=n, structure="fused")
    rows = [json.loads(l) for l in hi.read_text().splitlines() if l.strip()]
    warm = [r for r in rows if r["kind"] == "warm"]
    o = json.loads(oc.read_text())
    scale = o["call_ms_untimed"] / o["timed_total_ms"]
    overshoot_ms = o["timed_total_ms"] - o["call_ms_untimed"]
    c_ms = solve_sync_overhead_ms(o["ops"], overshoot_ms)
    per = lambda ms: ms * CALLS / b / 1e3
    sites = {}
    for op, r in o["ops"].items():
        s = sites.setdefault(site_of(op), {"ms_call_synced": 0.0, "ms_call_sub": 0.0, "n": 0, "ops": []})
        s["ms_call_synced"] += r["ms"]
        s["ms_call_sub"] += max(0.0, r["ms"] - r["n"] * c_ms)
        s["n"] += r["n"]
        s["ops"].append(op)
    design = st.median(r["design_s"] for r in warm) / b
    write = st.median(r["write_s"] for r in warm) / b
    feat = st.median(r["featurize_s"] for r in rows) / b
    trunk_dev = per(o["call_ms_untimed"])
    gaps = {k: round(st.median(r.get(k, 0.0) for r in warm) / b, 3) for k in sorted(warm[0]) if k.endswith("_s")
            and k not in ("design_s", "write_s", "featurize_s")}
    table = []
    for name, s in sites.items():
        meas = per(s["ms_call_sub"])
        prop = per(s["ms_call_synced"] * scale)
        if name == "recycle":
            f = fl["rest"]["recycle"]
            f_act = fl_fused["rest"]["recycle"]
            f_fus = fl_fused["rest"]["recycle"]
            bound = "DRAM bytes"
        elif name == "pair_bias":
            f = fl["rest"]["pair_bias"]
            f_act = f
            f_fus = fl_fused["rest"]["pair_bias"]
            bound = "DRAM + matmul"
        elif name in fl["sites"]:
            f = fl["sites"][name]["s_design"]
            f_act = fl_fused["sites"]["contraction"]["s_design"] if name == "contraction" else f
            f_fus = fl_fused["sites"][name]["s_design"] if name in fl_fused["sites"] else 0.0
            bound = fl["sites"][name]["binds"]
            bound = "matmul + elementwise (math)" if bound == "math" else "DRAM + gather (dataflow)"
        else:
            f = fl["rest"]["token_track"]
            f_act = f
            f_fus = fl_fused["rest"]["token_track"]
            bound = "launch skeleton + small ops"
        table.append({
            "stage": name, "measured_s": round(meas, 3), "prop_s": round(prop, 3),
            "synced_s": round(per(s["ms_call_synced"]), 3),
            "floor_s": round(f, 3), "gap_s": round(meas - f, 3),
            "actual_floor_s": round(f_act, 3), "actual_gap_s": round(meas - f_act, 3),
            "fused_floor_s": round(f_fus, 3), "bound": bound, "launches_a_call": s["n"],
        })
    outside = design - trunk_dev
    rest_floor = fl["rest"]["pair_build"] + fl["rest"]["pair_init+heads, decoder"]
    table.append({
        "stage": "outside_trunk", "measured_s": round(outside, 3),
        "floor_s": round(rest_floor + fl["host_s_measured"], 3),
        "gap_s": round(outside - rest_floor - fl["host_s_measured"], 3),
        "actual_floor_s": round(rest_floor, 3), "actual_gap_s": round(outside - rest_floor, 3),
        "fused_floor_s": round(rest_floor, 3), "bound": "host + idle", "detail": gaps,
    })
    table.append({
        "stage": "featurize_write", "measured_s": round(feat + write, 3),
        "floor_s": C.WH_BILL_FIXED, "gap_s": round(feat + write - C.WH_BILL_FIXED, 3),
        "actual_floor_s": 0.0, "actual_gap_s": round(feat + write, 3),
        "fused_floor_s": 0.0, "bound": "host",
    })
    table.sort(key=lambda r: -r["actual_gap_s"])
    clk = [r["aiclk_mhz"] for r in warm]
    act_floor_tot = round(sum(r["actual_floor_s"] for r in table), 3)
    return {
        "shape": key, "n": n, "real": real, "batch": b, "tree": o.get("levers"), "warm_rows": len(warm),
        "design_s": round(design, 3), "billed_s": round(design + feat + write, 3), "trunk_device_s": round(trunk_dev, 3),
        "sync_overshoot": round(1 / scale, 3), "sync_per_call_us": round(c_ms * 1e3, 1),
        "floor_billed_s": round(fl["billed_s"], 3), "gap_billed_s": round(design + feat + write - fl["billed_s"], 3),
        "actual_device_floor_s": act_floor_tot, "actual_gap_billed_s": round(design + feat + write - act_floor_tot, 3),
        "fused_device_floor_s": round(fl_fused["device_s"], 3), "fused_billed_floor_s": round(fl_fused["billed_s"], 3),
        "aiclk_mhz": clk, "load1": [r["load1"] for r in warm], "card": warm[0]["card"],
        "digests": [r["digest"] for r in warm], "table": table,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("census3", type=Path)
    ap.add_argument("ceiling", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    out = {k: fold(a.census3, a.ceiling, k) for k in SHAPES}
    for k, f in out.items():
        print(f"== {k}: design {f.get('design_s')} s, billed {f.get('billed_s')} s, wh_floor {f.get('floor_billed_s')} "
              f"(gap {f.get('gap_billed_s'):+.3f}), actual_dev_floor {f.get('actual_device_floor_s')} "
              f"(gap {f.get('actual_gap_billed_s'):+.3f}), AICLK {f.get('aiclk_mhz')}, "
              f"overshoot {f.get('sync_overshoot')}x ({f.get('sync_per_call_us')} us/call)")
        for r in f.get("table", []):
            print(f"  {r['actual_gap_s']:+7.3f}  {r['measured_s']:7.3f}  {r['actual_floor_s']:7.3f}  "
                  f"(wh_fl {r['floor_s']:6.3f}, gap {r['gap_s']:+6.3f})  {r['bound']:28s} {r['stage']}")
        if "missing" in f:
            print("  missing", f["missing"])
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
