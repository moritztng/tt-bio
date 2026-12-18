#!/usr/bin/env python3
"""bxf-of3: report which (arm, input, seed) reps of the accuracy grade are missing.

A bench.py arm that dies mid-run (the 07:12Z SIGBUS on qb2 card 2 killed s11-fbase after 26 of 44
reps, the 08:10Z card-3 wedge killed s512-ntest after 19 of 44) is not retried by the driver, and a
half arm reads exactly like a finished one in the dir listing. This prints the gap per arm so the
filler re-runs only what is missing.

Reads EVERY bench.jsonl under each arm dir (c1/c2/c3 all count: an arm may be refilled on another
card) and counts DISTINCT SEEDS, not reps: a refill appends a second copy of a rep its crashed
attempt already wrote, so counting reps lets a duplicate mask a genuinely missing seed.

Usage: grade_gaps.py <grade_dir> --inputs A,B,C [--seeds 4]
"""
import json, sys, pathlib, collections

d = pathlib.Path(sys.argv[1])
seeds = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 4
want = sys.argv[sys.argv.index("--inputs") + 1].split(",") if "--inputs" in sys.argv else None
for arm_dir in sorted(p for p in d.iterdir() if p.is_dir() and any(p.rglob("bench.jsonl"))):
    per = collections.defaultdict(set)
    for jl in sorted(arm_dir.rglob("bench.jsonl")):
        for line in jl.open(errors="ignore"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("ev") == "rep" and r.get("err") is None:
                per[r["input"]].add(r.get("seed"))
    names = want if want else sorted(per)
    if want and any(k.endswith("_512") for k in per):
        names = [k + "_512" for k in want] if not want[0].endswith("_512") else want
    short = [k for k in names if len(per[k]) < seeds]
    reps = sum(len(v) for v in per.values())
    print(f"{arm_dir.name}\tinputs={len(per)}\treps={reps}\tshort={','.join(short) or '-'}")
