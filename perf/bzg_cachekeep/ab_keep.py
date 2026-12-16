#!/usr/bin/env python3
"""Price the kept Boltz-2 program cache on the serving path: interleaved clear/keep folds in one process.

`clear` empties the program cache right before the fold, which is what main's `program_cache_for(None)` at the
top of `Boltz2.forward` did; `keep` runs the fold as this branch serves it (cleared only on a signature change).
Arms alternate ABBA over --pairs pairs after a discarded cold fold, on the FAIR cell (cfcb_512, shipped levers,
default recycles/steps, 1 sample, CIF written: `predict_one` via tt_baseline.build_fold). AICLK is sampled during
every fold. The timing lock is taken after the cold fold and held to the end.

  TT_VISIBLE_DEVICES=k taskset -c k,k+32 env OMP_NUM_THREADS=2 python perf/bzg_cachekeep/ab_keep.py --tree . \\
      --pairs 4 --timing-lock /tmp/bzg-timing.lock --out out/ab_ck.json
"""
from __future__ import annotations

import argparse, fcntl, hashlib, json, os, statistics, sys, time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--target", default="cfcb")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--timing-lock", default=None)
    ap.add_argument("--max-wait-s", type=float, default=4 * 3600)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    tree = a.tree.resolve()
    for p in (tree, tree / "scripts" / "gpu_vs_tt", tree / "perf"):
        sys.path.insert(0, str(p))
    import tt_bio.tenstorrent as T
    import tt_baseline as B
    import clocksample
    from tt_bio.main import _resolve_sampling_steps, _resolve_recycling_steps
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    snap = list(sys.path)
    sys.path.insert(0, str(tree / "perf" / "other512"))
    from fold_ab_multi import patch_boltz2_cfg
    sys.path[:] = snap
    patch_boltz2_cfg(diffusion_trace=None)
    fix = tree / "perf" / "size512" / "fixtures"
    one_fold, meta = B.build_fold("boltz2", tree / f".msa_cachekeep_{a.size}", fix / f"{a.target}_{a.size}.yaml",
                                  fix / f"{a.target}_{a.size}.a3m", recycling_steps=None)[:2]
    struct_dir = Path(meta["struct_dir"])
    import importlib.metadata as im
    res = {"tree": str(tree), "target": a.target, "size": a.size, "ttnn": im.version("ttnn"),
           "card": os.environ.get("TT_VISIBLE_DEVICES"), "omp": os.environ.get("OMP_NUM_THREADS"),
           "affinity": sorted(os.sched_getaffinity(0)), "recycling_steps": meta["recycling_steps"],
           "sampling_steps": B.SAMPLING_STEPS, "folds": []}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    flush = lambda: a.out.write_text(json.dumps(res, indent=1))

    def one(tag, clear):
        if clear:
            T.program_cache_for(None)
        with clocksample.during(period=1.0) as clk:
            fold_s, m = one_fold()
        cs = clk.summary().get(0) or {}
        f = {"tag": tag, "clear": clear, "fold_s": round(fold_s, 3),
             "programs": int(T.get_device().num_program_cache_entries()),
             "cif_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
                            for p in sorted(struct_dir.glob("*.cif"))},
             "aiclk": {k: cs.get(k) for k in ("median", "min", "max", "n")},
             "loadavg": open("/proc/loadavg").read().split()[:3]}
        print(json.dumps(f), flush=True)
        return f

    res["cold"] = one("cold", False); flush()
    if a.timing_lock:                          # a timing leg needs the lock AND a single-digit loadavg
        lk = open(a.timing_lock, "a"); t0 = time.time()
        load1 = lambda: float(open("/proc/loadavg").read().split()[0])
        while True:
            fcntl.flock(lk, fcntl.LOCK_EX)
            if load1() < 10:
                break
            fcntl.flock(lk, fcntl.LOCK_UN)     # never hold the lock while the host is loud
            if time.time() - t0 > a.max_wait_s:
                res["void"] = f"loadavg {load1()} still >= 10 after {a.max_wait_s} s"; flush()
                print(res["void"], flush=True); return 5
            time.sleep(60)
        res["timing_lock_wait_s"] = round(time.time() - t0, 1)
        res["loadavg_at_lock"] = open("/proc/loadavg").read().split()[:3]
    one("settle", False)                       # first warm fold after the lock, not graded
    for i in range(a.pairs):
        for clear in ((True, False) if i % 2 == 0 else (False, True)):
            res["folds"].append(one(("clear" if clear else "keep") + str(i), clear)); flush()
    arm = lambda c: [f["fold_s"] for f in res["folds"] if f["clear"] == c]
    d = [k - c for c, k in zip(arm(True), arm(False))]
    res["summary"] = {"clear_median": statistics.median(arm(True)), "keep_median": statistics.median(arm(False)),
                      "paired_delta": d, "paired_delta_median": statistics.median(d),
                      "keep_wins": sum(x < 0 for x in d),
                      "cif_identical": len({json.dumps(f["cif_sha256"]) for f in res["folds"]}) == 1}
    flush(); print(json.dumps(res["summary"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
