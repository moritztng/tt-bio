#!/usr/bin/env python3
"""Split a tracy ops report from `step_census.py --mode profile` into per-region, per-program device time.

Markers: runs of consecutive one-core Unary programs. 3 = fence, 4+2r = region r starts, 5+2r = ends
(r indexes step_census.REGIONS). Device time per op is `DEVICE KERNEL DURATION [ns]`.

Writes <out>.json: per-region totals per rep, a per-program aggregate (op + cores + shape key,
count/total us/mean us, descending), and the full op sequence of rep 1.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
from pathlib import Path

REGIONS = ("dit_enc", "dit_token", "dit_dec", "cond", "s_to_a")
FENCE = 3
DRAM_GBPS = 430.0   # Blackhole mixed read+write DRAM rate, ROOF.md (roof-triangle-arith-efficiency)
BPE = {"BFLOAT16": 2.0, "FLOAT32": 4.0, "UINT32": 4.0, "INT32": 4.0, "UINT16": 2.0,
       "BFLOAT8_B": 1088 / 1024, "BFLOAT4_B": 576 / 1024}


def num(r, k):
    try:
        return float(r.get(k) or 0)
    except (TypeError, ValueError):
        return 0.0


def dim(r, k):
    """Padded extent of a tracy shape cell, which reads `padded[logical]` (`129[129]`)."""
    v = (r.get(k) or "").split("[")[0]
    try:
        return float(v)
    except ValueError:
        return 0.0


def is_mark(r):
    return (r.get("OP CODE", "") or "").startswith("Unary") and int(num(r, "CORE COUNT")) == 1


def shape_key(r):
    if r.get("INPUT_0_X_PAD[LOGICAL]"):
        return "x".join(str(int(dim(r, f"INPUT_0_{c}_PAD[LOGICAL]"))) for c in "WZYX")
    return (r.get("ATTRIBUTES") or "")[:48]


def io_bytes(r):
    """(DRAM bytes, L1 bytes) of a program's listed input and output tensors."""
    dram = l1 = 0.0
    for io, n in (("INPUT", 8), ("OUTPUT", 4)):
        for i in range(n):
            p = f"{io}_{i}_"
            if not r.get(p + "X_PAD[LOGICAL]"):
                continue
            el = 1.0
            for c in "WZYX":
                el *= dim(r, f"{p}{c}_PAD[LOGICAL]") or 1.0
            b = el * BPE.get((r.get(p + "DATATYPE") or "").upper(), 2.0)
            if "L1" in (r.get(p + "MEMORY") or "").upper():
                l1 += b
            else:
                dram += b
    return dram, l1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prof_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    csvs = sorted(glob.glob(str(a.prof_dir / "reports" / "*" / "ops_perf_results_*.csv")))
    if not csvs:
        raise SystemExit(f"no ops_perf_results csv under {a.prof_dir}")
    rows = [r for r in csv.DictReader(open(csvs[-1]))
            if r.get("OP TYPE", "tt_dnn_device") != "signpost" and num(r, "DEVICE KERNEL DURATION [ns]") > 0]
    toks, i = [], 0
    while i < len(rows):
        if is_mark(rows[i]):
            j = i
            while j < len(rows) and is_mark(rows[j]):
                j += 1
            toks.append(("mark", j - i, rows[i]))
            i = j
        else:
            toks.append(("op", 0, rows[i]))
            i += 1
    fences = [n for n, t in enumerate(toks) if t[0] == "mark" and t[1] == FENCE]
    if len(fences) < 2:
        raise SystemExit(f"expected >=2 fences, found {len(fences)}: runs {[t[1] for t in toks if t[0]=='mark'][:40]}")
    region_toks = toks[fences[-2] + 1:fences[-1]]
    per_reg = {m: 0.0 for m in (*REGIONS, "other")}
    nprog = {m: 0 for m in per_reg}
    agg: dict = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])  # key -> [n, us, DRAM B, L1 B]
    seq: dict = {m: [] for m in per_reg}
    cur, rep = "other", 0
    marks = []
    for kind, k, r in region_toks:
        if kind == "mark":
            marks.append(k)
            if cur != "other":
                m = REGIONS.index(cur)
                if cur == REGIONS[-1]:
                    pass
                k -= 5 + 2 * m
                cur = "other"
            if k >= 4:
                idx = (k - 4) // 2
                if 0 <= idx < len(REGIONS):
                    cur = REGIONS[idx]
            continue
        d = num(r, "DEVICE KERNEL DURATION [ns]") / 1e3
        per_reg[cur] += d
        nprog[cur] += 1
        key = (cur, r.get("OP CODE"), int(num(r, "CORE COUNT")), shape_key(r), r.get("MATH FIDELITY", ""))
        e = agg[key]
        e[0] += 1
        e[1] += d
        db, lb = io_bytes(r)
        e[2] += db
        e[3] += lb
        if rep == 0 and len(seq[cur]) < 4000:
            seq[cur].append({"op": r.get("OP CODE"), "us": round(d, 2),
                             "cores": int(num(r, "CORE COUNT")),
                             "fid": r.get("MATH FIDELITY", ""), "shape": shape_key(r),
                             "cbwait_us": round(num(r, "DEVICE COMPUTE CB WAIT FRONT [ns]") / 1e3, 1),
                             "attr": (r.get("ATTRIBUTES") or "")[:120]})
    table = sorted(({"region": k[0], "op": k[1], "cores": k[2], "shape": k[3], "fid": k[4],
                     "calls_per_rep": round(v[0] / a.reps, 2),
                     "us_per_rep": round(v[1] / a.reps, 2),
                     "us_per_call": round(v[1] / max(v[0], 1), 2),
                     "dram_kb_per_call": round(v[2] / max(v[0], 1) / 1024, 1),
                     "l1_kb_per_call": round(v[3] / max(v[0], 1) / 1024, 1),
                     "floor_us_per_call": round(v[2] / max(v[0], 1) / (DRAM_GBPS * 1e3), 2)}
                    for k, v in agg.items()), key=lambda d: -d["us_per_rep"])
    for t in table:
        t["x_floor"] = round(t["us_per_call"] / max(t["floor_us_per_call"], 0.01), 1)
    out = {"csv": csvs[-1], "reps": a.reps, "mark_runs": marks[:60],
           "region_device_ms_per_rep": {m: round(v / a.reps / 1e3, 4) for m, v in per_reg.items()},
           "programs_per_rep": {m: round(v / a.reps, 1) for m, v in nprog.items()},
           "step_device_ms_per_rep": round(sum(per_reg.values()) / a.reps / 1e3, 4),
           "step_programs_per_rep": round(sum(nprog.values()) / a.reps, 1),
           "by_program": table,
           "seq_rep1": seq}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("region_device_ms_per_rep", "programs_per_rep",
                                          "step_device_ms_per_rep", "step_programs_per_rep")}, indent=1))
    for t in table[:a.top]:
        print(f"  {t['us_per_rep']:8.2f} us  x{t['calls_per_rep']:6.1f}  {t['us_per_call']:7.2f}/call  "
              f"{t['dram_kb_per_call']:9.1f}KB floor {t['floor_us_per_call']:6.2f} x{t['x_floor']:6.1f}  "
              f"{t['region']:10s} {t['op']:34s} c={t['cores']:3d} {t['fid']:8s} {t['shape']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
