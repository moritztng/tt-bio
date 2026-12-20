#!/usr/bin/env python3
"""Read an `or_pair_run.sh` cell: paired whole-design ABBA at 336 b4 with AICLK sampled during each run."""
from __future__ import annotations

import argparse
import datetime as dt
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
            out.append({
                "name": p.name,
                "arm": p.name.split("-", 1)[1],
                "t_end": summ.get("t"),
                "chip": chip,
                "node": node,
                "design_s": [w["design_s"] for w in warm],
                "foreign": [w.get("quiet_wait_last", {}).get("foreign_cores_median") for w in warm],
                "digests": [w.get("cif_sha16") or w.get("digest") for w in warm],
            })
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
    ap.add_argument("--base", default="base")
    ap.add_argument("--cand", required=True)
    a = ap.parse_args()

    rs = runs(Path(a.dir))
    t0s = starts(Path(a.dir))
    tsv = Path(a.aiclk) if a.aiclk else None
    print(f"{'run':12s} {'arm':7s} {'chip/node':>9s} {'batch s':>9s} {'s/design':>9s} {'foreign':>8s}  clock")
    for r in rs:
        c = ""
        if tsv and r["t_end"] and r["name"] in t0s:
            t1 = dt.datetime.strptime(r["t_end"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
            st = clock(tsv, r["node"], t0s[r["name"]], t1)
            c = f"AICLK busy n={st[0]} min {st[1]} med {st[2]} max {st[3]}" if st else "no busy sample"
        f = [x for x in r["foreign"] if x is not None]
        bs = statistics.mean(r["design_s"])
        print(f"{r['name']:12s} {r['arm']:7s} {r['chip'] + '/' + r['node']:>9s} {bs:9.3f} {bs / 4:9.3f} "
              f"{(statistics.mean(f) if f else float('nan')):8.1f}  {c}")

    pairs = []
    by = {int(r["name"].split("-")[0][1:]): r for r in rs}
    for n in sorted(k for k in by if k % 2 == 1 and k + 1 in by):
        x, y = by[n], by[n + 1]
        if {x["arm"], y["arm"]} != {a.base, a.cand}:
            continue
        if x["chip"] != y["chip"] or x["chip"] == "?":
            print(f"pair {n // 2 + 1}: halves on chips {x['chip']} and {y['chip']}, skipped")
            continue
        b = statistics.mean((x if x["arm"] == a.base else y)["design_s"])
        w = statistics.mean((x if x["arm"] == a.cand else y)["design_s"])
        pairs.append(w - b)
        print(f"pair {n // 2 + 1} (chip {x['chip']}): {a.cand} - {a.base} = {w - b:+.3f} s/batch ({(w - b) / 4:+.4f} s/design)")
    if pairs:
        m = statistics.mean(pairs)
        sd = statistics.stdev(pairs) if len(pairs) > 1 else float("nan")
        print(f"\nmean of {len(pairs)} pairs: {m:+.3f} s/batch = {m / 4:+.4f} s/design"
              + (f"  (pair sd {sd:.3f}, sem {sd / len(pairs) ** 0.5:.3f})" if len(pairs) > 1 else ""))


if __name__ == "__main__":
    main()
