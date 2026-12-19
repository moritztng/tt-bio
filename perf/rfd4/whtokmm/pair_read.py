#!/usr/bin/env python3
"""Read a `pair_run.sh` cell: paired whole-design ABBA of `tok_mm_wide` at 336 b4.

    pair_read.py --dir OUT/c7pair [--aiclk CELL/aiclk.tsv]

Each run contributes the warm `measure` batch's `design_s` (4 designs a batch). Runs alternate
base/wide, so run 2i-1 and run 2i are a pair measured minutes apart on one chip under the same load;
the reported delta is the mean of those paired differences, which cancels the between-cell drift that
made the first attempt unreadable. `s/design = delta_batch_s / 4`. Each run dir carries `chip` ("<chip> <node>"); a
pair whose halves ran on different chips (a recall between them) is reported and left out of the mean. The busy
AICLK of each run's own node over its own window (start from pair.log, end from the summary) is printed when the
cell's aiclk.tsv is given: a number without a clock is not a measurement.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def runs(d: Path):
    out = []
    for p in sorted(d.glob("r*-*"), key=lambda q: int(q.name.split("-")[0][1:])):
        f = p / "runs.jsonl"
        if not f.exists():
            continue
        warm, summ = [], None
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("kind") == "summary":
                summ = r
            elif r.get("kind") == "warm" and r.get("phase") == "measure":
                warm.append(r)
        if warm and summ:
            chip, node = ((p / "chip").read_text().split() + ["?", "?"])[:2] if (p / "chip").exists() else ("?", "?")
            out.append({"name": p.name, "arm": p.name.split("-")[1], "t_end": summ.get("t"), "chip": chip, "node": node,
                        "design_s": [w["design_s"] for w in warm],
                        "foreign": [w.get("quiet_wait_last", {}).get("foreign_cores_median") for w in warm]})
    return out


def clock(tsv: Path, node: str, t0: float, t1: float):
    busy = []
    for line in tsv.read_text().splitlines():
        f = line.split("\t")
        if len(f) < 3 or f[1] != node or not f[2].strip():
            continue
        t, mhz = float(f[0]), int(f[2])
        if t0 <= t <= t1 and mhz > 500:
            busy.append(mhz)
    return (len(busy), min(busy), statistics.median(busy), max(busy)) if busy else None


def starts(d: Path):
    """Last start time per run name from pair.log ("<iso> run r3-base chip 30 levers=...")."""
    import datetime as dt
    t = {}
    log = d / "pair.log"
    for line in (log.read_text().splitlines() if log.exists() else []):
        f = line.split()
        if len(f) > 2 and f[1] == "run" and f[2].startswith("r"):
            t[f[2]] = dt.datetime.strptime(f[0], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--aiclk")
    a = ap.parse_args()

    rs = runs(Path(a.dir))
    t0s = starts(Path(a.dir))
    tsv = Path(a.aiclk) if a.aiclk else None
    print(f"{'run':10s} {'arm':5s} {'chip/node':>9s} {'batch s':>9s} {'foreign cores':>14s}  clock")
    for r in rs:
        c = ""
        if tsv and r["t_end"] and r["name"] in t0s:
            import datetime as dt
            t1 = dt.datetime.strptime(r["t_end"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
            st = clock(tsv, r["node"], t0s[r["name"]], t1)
            c = f"AICLK busy n={st[0]} min {st[1]} med {st[2]} max {st[3]}" if st else "no busy sample"
        f = [x for x in r["foreign"] if x is not None]
        print(f"{r['name']:10s} {r['arm']:5s} {r['chip'] + '/' + r['node']:>9s} {statistics.mean(r['design_s']):9.3f} "
              f"{(statistics.mean(f) if f else float('nan')):14.1f}  {c}")

    pairs = []
    by = {int(r["name"].split("-")[0][1:]): r for r in rs}
    for n in sorted(k for k in by if k % 2 == 1 and k + 1 in by):  # run 2i-1 pairs with run 2i, never across
        x, y = by[n], by[n + 1]
        if {x["arm"], y["arm"]} != {"base", "wide"}:
            continue
        if x["chip"] != y["chip"] or x["chip"] == "?":
            print(f"pair {n // 2 + 1}: halves on chips {x['chip']} and {y['chip']}, left out (not a same-chip pair)")
            continue
        b = statistics.mean((x if x["arm"] == "base" else y)["design_s"])
        w = statistics.mean((x if x["arm"] == "wide" else y)["design_s"])
        pairs.append(w - b)
        print(f"pair {n // 2 + 1} (chip {x['chip']}): wide - base = {w - b:+.3f} s a batch of 4 ({(w - b) / 4:+.4f} s/design)")
    if pairs:
        m = statistics.mean(pairs)
        sd = statistics.stdev(pairs) if len(pairs) > 1 else float("nan")
        print(f"\nmean of {len(pairs)} pairs: {m:+.3f} s a batch of 4 = {m / 4:+.4f} s/design"
              f"  (pair sd {sd:.3f}, sem {sd / len(pairs) ** 0.5:.3f})" if len(pairs) > 1 else
              f"\n1 pair: {m:+.3f} s a batch = {m / 4:+.4f} s/design")


if __name__ == "__main__":
    main()
