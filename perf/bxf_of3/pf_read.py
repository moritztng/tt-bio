#!/usr/bin/env python3
"""Read a rate.py --abba prefetch cell PER JOB: launch cost vs consume saving, not a mean rate.

A mean rate hides the mechanism. In this cell every job but the last LAUNCHES a prefetch while it
folds, and every job but the first CONSUMES one, so the two effects land on different jobs and a
mean of them can read flat while both are large. Pairs the serial and prefetch passes job by job.
    python3 perf/bxf_of3/pf_read.py c0-fast.json [c19-normal.json ...]
"""
import json, statistics, sys


def main():
    for path in sys.argv[1:]:
        r = json.loads(open(path).read())
        by = {}
        for ps in r["passes"]:
            if ps["mode"] in ("serial", "prefetch"):
                for f in ps["folds"]:
                    by.setdefault(ps["mode"], {}).setdefault(f["job"].split("-", 1)[1], []).append(f["wall_s"])
        s, p = by.get("serial", {}), by.get("prefetch", {})
        names = [n for n in s if n in p]
        print(f"\n== {path}  {'fast' if r['fast'] else 'normal'}  prefetch_tree={r['prefetch']}")
        if not names:
            print("  no paired serial/prefetch passes yet")
            continue
        aiclk = [ps["aiclk"].get("median") for ps in r["passes"] if ps["mode"] in ("serial", "prefetch")]
        print(f"  aiclk medians {aiclk}")
        deltas = []
        for k, n in enumerate(names):
            ms, mp = statistics.median(s[n]), statistics.median(p[n])
            role = ("launch+consume" if 0 < k < len(names) - 1 else
                    "launch only" if k == 0 else "consume only")
            deltas.append((role, mp - ms))
            print(f"  {n:10s} {role:14s} serial {ms:7.3f}  prefetch {mp:7.3f}  delta {mp - ms:+.3f}")
        for role in ("launch only", "launch+consume", "consume only"):
            v = [d for rr, d in deltas if rr == role]
            if v:
                print(f"  {role:14s}: n={len(v)} median {statistics.median(v):+.3f} s/job")
        rate = {m: [ps["rate_s"] for ps in r["passes"] if ps["mode"] == m] for m in ("serial", "prefetch")}
        print(f"  rate serial {rate['serial']} prefetch {rate['prefetch']}")
        if "identical" in r:
            print(f"  atoms identical across every pass: {r['identical']}/{len(by.get('serial', {}))} targets")


if __name__ == "__main__":
    main()
