"""Reduce the FOLDPROBE lines of a probed harness log (sitecustomize.py beside this file) to one JSON line a fold.

    python3 read.py LOG [LOG ...]

A fold ends at its `OpenDDE.fold` line; the first fold of a process is the cold one. Per fold: its ms, and per site
the call count, summed ms and `at`, the seconds from the fold's start to the site's first start and last end.
A pair-stack site is keyed with its token count (`pairformer@1952`), and `big` sums what the fold's trimul calls
added to TRIMUL_T1_BIG_STATS [served, tails T2 declined, refusals]. Lane jobs also carry the summed ms they waited
behind earlier jobs.
"""
import json
import re
import sys

LINE = re.compile(r"FOLDPROBE (.+?) ms ([\d.]+) start ([\d.]+) end ([\d.]+)(.*)")


def folds(path):
    cur = {"sites": {}, "big": [0, 0, 0]}
    for line in open(path, errors="replace"):
        m = LINE.search(line)
        if not m:
            continue
        site, ms, rest = m[1], float(m[2]), m[5]
        if site == "OpenDDE.fold":
            t0 = float(m[3])
            for s in cur["sites"].values():
                s["at"] = [round(t - t0, 2) for t in s["at"]]
            yield {"fold_ms": ms, "start": t0, "end": float(m[4]), **cur}
            cur = {"sites": {}, "big": [0, 0, 0]}
            continue
        shape = re.search(r"shape \(([\d, ]+)\)", rest)
        if shape:
            site += "@" + shape[1].split(",")[-2].strip()
        s = cur["sites"].setdefault(site, {"n": 0, "ms": 0.0, "at": [float(m[3]), float(m[4])]})
        s["n"], s["ms"] = s["n"] + 1, round(s["ms"] + ms, 1)
        s["at"] = [min(s["at"][0], float(m[3])), max(s["at"][1], float(m[4]))]
        big = re.search(r"big \[([\d, ]+)\]", rest)
        if big and site.startswith("trimul"):
            cur["big"] = [a + int(b) for a, b in zip(cur["big"], big[1].split(","))]
        queued = re.search(r"queued_ms ([\d.]+)", rest)
        if queued:
            s["queued_ms"] = round(s.get("queued_ms", 0.0) + float(queued[1]), 1)


for path in sys.argv[1:]:
    for i, fold in enumerate(folds(path)):
        print(json.dumps({"log": path, "fold": i, **fold}))
