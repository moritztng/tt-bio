#!/usr/bin/env python3
"""Split a tracy ops report from `roof_census.py --mode profile` into per-module device time.

Markers: runs of consecutive one-core Unary programs. 3 = fence, 4+2m = module m starts,
5+2m = module m ends (m indexes roof_census.MODULES). Device time per op is
`DEVICE KERNEL DURATION [ns]`; the gap column is the time between one op's end and the next's
start. Writes <out>.json with per-module totals per rep and the per-op sequence of rep 1.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import statistics as st
from pathlib import Path

MODULES = ("trimul_out", "trimul_in", "triatt_start", "triatt_end", "transition_z", "apb",
           "transition_s")


def num(r, k):
    try:
        return float(r.get(k) or 0)
    except ValueError:
        return 0.0


def is_mark(r):
    return r.get("OP CODE", "").startswith("Unary") and int(num(r, "CORE COUNT")) == 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prof_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    csvs = sorted(glob.glob(str(a.prof_dir / "reports" / "*" / "ops_perf_results_*.csv")))
    if not csvs:
        raise SystemExit(f"no ops_perf_results csv under {a.prof_dir}")
    rows = [r for r in csv.DictReader(open(csvs[-1]))
            if r.get("OP TYPE", "tt_dnn_device") != "signpost" and num(r, "DEVICE KERNEL DURATION [ns]") > 0]
    # collapse into tokens: ("mark", k) or ("op", row)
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
        raise SystemExit(f"expected >=2 fences, found {len(fences)}")
    region = toks[fences[-2] + 1:fences[-1]]
    per_mod: dict = {m: 0.0 for m in (*MODULES, "other")}
    seq: dict = {m: [] for m in (*MODULES, "other")}
    cur, rep, nprog = "other", 0, {m: 0 for m in per_mod}
    span0 = span1 = None
    marks = []
    for kind, k, r in region:
        if kind == "mark":
            marks.append(k)
            if cur != "other":                       # inside module m: the run opens with its end
                m = MODULES.index(cur)
                if MODULES[m] == "transition_s":
                    rep += 1
                k -= 5 + 2 * m
                cur = "other"
            if k >= 4:                               # what is left (or the whole run) starts one
                cur = MODULES[(k - 4) // 2]
            continue
        d = num(r, "DEVICE KERNEL DURATION [ns]") / 1e3
        per_mod[cur] += d
        nprog[cur] += 1
        if rep == 0:
            seq[cur].append({"op": r.get("OP CODE"), "us": round(d, 2),
                             "cores": int(num(r, "CORE COUNT")),
                             "fid": r.get("MATH FIDELITY", ""),
                             "cbwait_us": round(num(r, "DEVICE COMPUTE CB WAIT FRONT [ns]") / 1e3, 1),
                             "attr": (r.get("ATTRIBUTES") or "")[:160]})
    out = {"csv": csvs[-1], "reps_seen": rep, "mark_runs": marks[:40],
           "module_device_ms_per_rep": {m: round(v / a.reps / 1e3, 4) for m, v in per_mod.items()},
           "programs_per_rep": {m: v / a.reps for m, v in nprog.items()},
           "total_device_ms_per_rep": round(sum(per_mod.values()) / a.reps / 1e3, 4),
           "seq_rep1": seq}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("reps_seen", "module_device_ms_per_rep", "programs_per_rep",
                                          "total_device_ms_per_rep")}, indent=1))
    return 0


FENCE = 3

if __name__ == "__main__":
    raise SystemExit(main())
