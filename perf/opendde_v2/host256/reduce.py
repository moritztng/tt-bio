"""Reduce run.sh's output: warm walls per arm, and where the main thread's time goes in each profiled fold.

py-spy raw lines are `frame;frame;...;leaf count` (with --threads the first frame names the thread). The main thread is
the one whose stacks reach `predict_one`. Its samples split into WAIT (a native frame that blocks on the device or a
lock: finish, wait, read-back, futex) and HOST (everything else, i.e. the Python and C++ work of issuing ops). Each
tt_bio function gets its inclusive seconds (samples / rate). The OpenDDE v2-minus-v1 table is the excess by function.

usage: python reduce.py OUT [--rate 200]   writes OUT/summary.json and prints the tables
"""
import collections
import json
import re
import statistics
import sys
from pathlib import Path

WAIT = re.compile(r"(?i)finish|wait_for|futex|pthread_cond|sem_wait|nanosleep|read_from|enqueue_read|"
                  r"to_torch|from_device|synchronize|poll|epoll|select\b|__lll_lock")
FN = re.compile(r"^(\S+) \((?:.*/)?(tt_bio/[^:)]+)(?::\d+)?\)$")


def stacks(path):
    for line in Path(path).read_text().splitlines():
        head, _, n = line.rpartition(" ")
        if head and n.isdigit():
            yield head.split(";"), int(n)


def profile(path, rate):
    by_thread = collections.defaultdict(list)
    for frames, n in stacks(path):
        by_thread[frames[0]].append((frames[1:], n))
    main = max(by_thread, key=lambda t: sum(n for f, n in by_thread[t] if any("predict_one" in x for x in f)))
    tot = wait = 0
    incl = collections.Counter()
    leaf_wait = collections.Counter()
    for frames, n in by_thread[main]:
        if not any("predict_one" in x for x in frames):
            continue   # before and after the fold: py-spy attaches early and stops late
        tot += n
        blocked = next((f for f in reversed(frames[-4:]) if WAIT.search(f)), None)
        if blocked:
            wait += n
            leaf_wait[blocked[:80]] += n
        seen = set()
        for f in frames:
            m = FN.match(f.strip())
            if m:
                key = f"{m.group(2)}:{m.group(1)}"
                if key not in seen:
                    seen.add(key)
                    incl[key] += n
    s = 1.0 / rate
    return {"thread": main, "total_s": round(tot * s, 2), "wait_s": round(wait * s, 2), "host_s": round((tot - wait) * s, 2),
            "incl_s": {k: round(v * s, 3) for k, v in incl.most_common(80)},
            "wait_leaves": {k: round(v * s, 2) for k, v in leaf_wait.most_common(8)}}


def main():
    out = Path(sys.argv[1])
    rate = int(sys.argv[sys.argv.index("--rate") + 1]) if "--rate" in sys.argv else 100
    arms = {}
    for d in sorted(p for p in out.iterdir() if p.is_dir() and (p / "folds.jsonl").exists()):
        rows = [json.loads(x) for x in (d / "folds.jsonl").read_text().splitlines()]
        folds = [r for r in rows if r.get("ev") == "fold"]
        warm = [r for r in folds if r["kind"] == "warm" and not r["profiled"]]
        prof = [r for r in folds if r["profiled"]]
        a = {"model": folds[0]["model"] if folds else None, "warm_walls": [r["wall_s"] for r in warm],
             "aiclk": [(r["aiclk_mhz"], r["aiclk_min"]) for r in warm], "load": [r["load"] for r in warm],
             "profiled_wall": [r["wall_s"] for r in prof], "digests": sorted({r["coords_sha256"][:12] for r in folds if r["coords_sha256"]})}
        spy = sorted(d.glob("pyspy-f*.txt"))
        if spy:
            a["pyspy"] = profile(spy[0], rate)
        arms[d.name] = a
    print(f"{'arm':28} {'warm walls s':22} {'aiclk med/min':22} {'prof wall':10} {'main':6} {'wait':6} {'host':6}")
    for k, a in arms.items():
        p = a.get("pyspy", {})
        print(f"{k:28} {str(a['warm_walls']):22} {str(a['aiclk']):22} {str(a['profiled_wall']):10} "
              f"{p.get('total_s', '-'):6} {p.get('wait_s', '-'):6} {p.get('host_s', '-'):6}")
    ks = [k for k, a in arms.items() if a["model"] == "opendde-v2" and "pyspy" in a]
    vs = [k for k, a in arms.items() if a["model"] == "opendde" and "pyspy" in a]
    diff = {}
    if ks and vs:
        K, V = arms[ks[0]]["pyspy"]["incl_s"], arms[vs[0]]["pyspy"]["incl_s"]
        diff = {f: round(K.get(f, 0) - V.get(f, 0), 3) for f in set(K) | set(V)}
        print("\nOpenDDE v2 - v1, inclusive main-thread seconds by tt_bio function (top 30 by |diff|)")
        for f, dv in sorted(diff.items(), key=lambda x: -abs(x[1]))[:30]:
            print(f"{dv:+8.2f}  K {K.get(f, 0):7.2f}  v1 {V.get(f, 0):7.2f}  {f}")
    walls = {m: [w for a in arms.values() if a["model"] == m for w in a["warm_walls"]] for m in ("opendde-v2", "opendde")}
    summ = {"arms": arms, "excess_by_function": diff,
            "warm_wall_median": {m: statistics.median(w) for m, w in walls.items() if w}}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
