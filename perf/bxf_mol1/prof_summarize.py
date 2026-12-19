"""Slice a py-spy speedscope profile to the STEADY folds and attribute host time.

py-spy samples from process start, so the cold fold (kernel compile) is in every raw
profile and swamps it. hostprof.py writes absolute timestamps for the steady window;
this slices the sample stream to that window and reports self/cumulative time.

  python perf/bxf_mol1/prof_summarize.py prof.speedscope.json meta.json --out prof.summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prof", type=Path)
    ap.add_argument("meta", type=Path)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    prof = json.loads(a.prof.read_text())
    meta = json.loads(a.meta.read_text())
    t0 = meta["steady_t0"] - meta["t_proc0"]
    t1 = meta["steady_t1"] - meta["t_proc0"]
    frames = prof["shared"]["frames"]

    def fname(i: int) -> str:
        f = frames[i]
        fl = (f.get("file") or "?").split("/")[-1]
        return f"{f.get('name')} ({fl}:{f.get('line')})"

    def mod(i: int) -> str:
        f = frames[i] or {}
        p = f.get("file") or "?"
        if "/tt_bio/" in p:
            return "tt_bio/" + p.split("/tt_bio/")[-1]
        for k in ("/ttnn/", "/torch/", "/numpy/"):
            if k in p:
                return k.strip("/")
        if "<frozen" in p or "/lib/python" in p:
            return "stdlib"
        return p.split("/")[-1]

    out = {"prof": str(a.prof), "meta": str(a.meta),
           "window_s": round(t1 - t0, 3), "profiles": []}
    for p in prof["profiles"]:
        samples, weights = p["samples"], p["weights"]
        self_t: dict[str, float] = {}
        cum_t: dict[str, float] = {}
        mod_t: dict[str, float] = {}
        tot = covered = 0.0
        n_in = 0
        cur = 0.0
        for st, w in zip(samples, weights):
            lo, hi = cur, cur + w
            cur = hi
            tot += w
            if hi <= t0 or lo >= t1:
                continue
            n_in += 1
            covered += w
            if st:
                leaf = st[-1]
                self_t[fname(leaf)] = self_t.get(fname(leaf), 0.0) + w
                mod_t[mod(leaf)] = mod_t.get(mod(leaf), 0.0) + w
            for i in set(st):
                cum_t[fname(i)] = cum_t.get(fname(i), 0.0) + w
        if covered <= 0:
            continue
        out["profiles"].append({
            "name": p.get("name"),
            "samples_in_window": n_in,
            "profile_total_s": round(tot, 2),
            "window_covered_s": round(covered, 2),
            "self_top": [[k, round(v, 2), round(100 * v / covered, 1)]
                         for k, v in sorted(self_t.items(), key=lambda kv: -kv[1])[:a.top]],
            "cum_top": [[k, round(v, 2), round(100 * v / covered, 1)]
                        for k, v in sorted(cum_t.items(), key=lambda kv: -kv[1])[:a.top]],
            "by_module_self": [[k, round(v, 2), round(100 * v / covered, 1)]
                               for k, v in sorted(mod_t.items(), key=lambda kv: -kv[1])[:20]],
        })

    out["profiles"].sort(key=lambda d: -d["window_covered_s"])
    txt = json.dumps(out, indent=1)
    if a.out:
        a.out.write_text(txt + "\n")
    for p in out["profiles"][:3]:
        print(f"== {p['name']}  covered={p['window_covered_s']}s of window {out['window_s']}s "
              f"(profile total {p['profile_total_s']}s)")
        print("  -- self by module:")
        for k, v, pct in p["by_module_self"][:12]:
            print(f"     {pct:5.1f}%  {v:8.2f}s  {k}")
        print("  -- self by frame:")
        for k, v, pct in p["self_top"][:15]:
            print(f"     {pct:5.1f}%  {v:8.2f}s  {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
