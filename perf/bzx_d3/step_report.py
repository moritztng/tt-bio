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


def num(r, k):
    try:
        return float(r.get(k) or 0)
    except (TypeError, ValueError):
        return 0.0


def is_mark(r):
    return (r.get("OP CODE", "") or "").startswith("Unary") and int(num(r, "CORE COUNT")) == 1


def shape_key(r):
    for k in ("INPUT_0_W", "INPUT_0_Y", "INPUT_0_Z", "INPUT_0_X"):
        if r.get(k):
            return "x".join(str(r.get(c) or "") for c in ("INPUT_0_W", "INPUT_0_Z", "INPUT_0_Y", "INPUT_0_X"))
    return (r.get("ATTRIBUTES") or "")[:48]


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
    agg: dict = collections.defaultdict(lambda: [0, 0.0])     # (region, op, cores, shape) -> [n, us]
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
        if rep == 0 and len(seq[cur]) < 4000:
            seq[cur].append({"op": r.get("OP CODE"), "us": round(d, 2),
                             "cores": int(num(r, "CORE COUNT")),
                             "fid": r.get("MATH FIDELITY", ""), "shape": shape_key(r),
                             "cbwait_us": round(num(r, "DEVICE COMPUTE CB WAIT FRONT [ns]") / 1e3, 1),
                             "attr": (r.get("ATTRIBUTES") or "")[:120]})
    table = sorted(({"region": k[0], "op": k[1], "cores": k[2], "shape": k[3], "fid": k[4],
                     "calls_per_rep": round(v[0] / a.reps, 2),
                     "us_per_rep": round(v[1] / a.reps, 2),
                     "us_per_call": round(v[1] / max(v[0], 1), 2)}
                    for k, v in agg.items()), key=lambda d: -d["us_per_rep"])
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
              f"{t['region']:10s} {t['op']:34s} c={t['cores']:3d} {t['fid']:8s} {t['shape']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
