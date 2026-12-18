#!/usr/bin/env python3
"""bxf-of3: report which (arm, input) reps of the accuracy grade are missing.

A bench.py arm that dies mid-run (the 07:12Z SIGBUS on qb2 card 2 killed s11-fbase after 26 of 44
reps) is not retried by the driver, and a half arm reads exactly like a finished one in the dir
listing. This prints the gap per arm so the filler re-runs only what is missing.
Usage: grade_gaps.py <grade_dir> --inputs A,B,C [--seeds 4]
"""
import json, sys, pathlib, collections

d = pathlib.Path(sys.argv[1])
seeds = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 4
want = sys.argv[sys.argv.index("--inputs") + 1].split(",") if "--inputs" in sys.argv else None
for arm_dir in sorted(p for p in d.iterdir() if p.is_dir() and (p / "c2" / "bench.jsonl").exists()):
    per = collections.Counter()
    for line in (arm_dir / "c2" / "bench.jsonl").open():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("ev") == "rep" and r.get("err") is None:
            per[r["input"]] += 1
    names = want if want else sorted(per)
    if want and any(k.endswith("_512") for k in per):
        names = [k + "_512" for k in want] if not want[0].endswith("_512") else want
    short = [k for k in names if per[k] < seeds]
    print(f"{arm_dir.name}\tinputs={len(per)}\treps={sum(per.values())}\tshort={','.join(short) or '-'}")
