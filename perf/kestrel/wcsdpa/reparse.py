#!/usr/bin/env python3
"""Re-read a zones.py run whose device log came out as ONE profile_log_device.csv (this profiler build writes the
log at device close, so zones.py found no CSV per arm and logged `no_csv`).

Every SDPA call is its own `run host ID`; an arm that ran made 2 warm-up calls and `--reps` read ones, in zones.jsonl
order. Each TRISC (unpack, math, pack) records the zones on its own clock: the math thread only enqueues, so a stage
is as long as its slowest thread says, and TA_ITER start to start on any thread is the iteration period.

    python reparse.py zones.jsonl profile_log_device.csv > zones.parsed.jsonl
    python reparse.py --show zones.parsed.jsonl      # the math thread's table, ablation arms against their plain arm
"""
import collections, csv, json, statistics, sys

TODAY = {1024: 34.8, 512: 4.16, 256: 0.76}   # trunk tri-att SDPA device s a production fold (SITE1024 / TRUNK)
if sys.argv[1] == "--show":
    rows = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]
    math = lambda r, z: r["zones"]["TRISC_1"].get(z, {}).get("med", 0)   # noqa: E731
    plain = {r["S"]: r for r in rows if not r["ablate"] and r["pick"][2] != "explicit"}
    for r in rows:
        per = r["period"]["TRISC_1"]["med"]
        print(f"{r['arm']:18s} pick {r['pick']} AICLK {r['aiclk']} period {per:.0f}  " + "  ".join(
            f"{z[3:]} {math(r, z):.0f}" for z in ("TA_QK", "TA_MAX", "TA_SUBEXP", "TA_PV", "TA_RSUM", "TA_RECIP", "TA_NORM"))
            + f"  q wait {r['zones']['TRISC_0'].get('TA_QWAIT', {}).get('med', 0):.0f}")
        b = plain.get(r["S"])
        if r["ablate"] and b:
            bp = b["period"]["TRISC_1"]["med"]
            sec = lambda cyc: TODAY[r["S"]] * cyc / bp   # noqa: E731
            print(f"    vs plain: period {per - bp:+.0f} cycles ({sec(per - bp):+.2f} s a fold)")
            if any(a.startswith("QKEXP") for a in r["ablate"]):
                # one-pass ceiling: MAX and SUBEXP go, QK takes the exp (math thread, or pack thread for QKEXPPT) and
                # the row-sum pack. The arm still runs MAX and SUBEXP, so its period growth is what QK took on.
                gone = math(b, "TA_MAX") + math(b, "TA_SUBEXP")
                add = math(r, "TA_QK") - math(b, "TA_QK")
                print(f"    one-pass: -(MAX + SUBEXP) {gone:.0f} + QK growth {add:.0f} (period growth {per - bp:.0f}) = "
                      f"{add - gone:+.0f} cycles an iteration, {TODAY[r['S']]} -> {TODAY[r['S']] + sec(add - gone):.2f} s "
                      f"a fold ({sec(add - gone):+.2f}) before the guard")
    sys.exit(0)

arms = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
ran = [a for a in arms if "pick" in a]
ev = collections.defaultdict(list)                 # (run, x, y, risc) -> [(t, zone, start?)] in log order
with open(sys.argv[2]) as f:
    f.readline()
    rows = csv.reader(f)
    next(rows)
    for r in rows:
        if len(r) > 11 and r[10].startswith("TA_"):
            ev[(int(r[7]), r[1], r[2], r[3])].append((int(r[5]), r[10], r[11] == "ZONE_START"))
runs = sorted({k[0] for k in ev})
per_arm = len(runs) // len(ran)
assert per_arm * len(ran) == len(runs), (len(runs), len(ran))
med = lambda v: statistics.median(v) if v else None   # noqa: E731
for i, a in enumerate(ran):
    read = set(runs[i * per_arm + 2:(i + 1) * per_arm])       # the calls after the two warm-ups
    dur, period, first, iters = collections.defaultdict(list), collections.defaultdict(list), \
        collections.defaultdict(list), collections.Counter()
    for (run, x, y, risc), es in ev.items():
        if run not in read:
            continue
        open_, starts, n_it = {}, [], 0
        for t, z, s in es:
            if s:
                open_[z] = t
                if z == "TA_ITER":
                    starts.append(t)
            elif z in open_:
                # iteration 0 of a core waits on the K/V chain and the first q block: kept apart
                (first if n_it == 0 else dur)[(risc, z)].append(t - open_.pop(z))
                n_it += z == "TA_ITER"
        period[risc] += [b - c for c, b in zip(starts[1:], starts[2:])]
        iters[len(starts)] += 1
    out = dict(a, iters_per_core_thread=dict(iters), runs=sorted(read),
               period={r: dict(n=len(v), med=med(v), p10=sorted(v)[len(v) // 10], p90=sorted(v)[9 * len(v) // 10])
                       for r, v in period.items()},
               zones={r: {z: dict(n=len(v), med=med(v)) for (rr, z), v in sorted(dur.items()) if rr == r}
                      for r in sorted({k[0] for k in dur})},
               first={r: {z: med(v) for (rr, z), v in sorted(first.items()) if rr == r}
                      for r in sorted({k[0] for k in first})})
    out.pop("no_csv", None)
    print(json.dumps(out), flush=True)
