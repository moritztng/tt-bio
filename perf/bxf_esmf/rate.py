#!/usr/bin/env python3
"""ESMFold2 `rate` cell: steady-state s/fold on one chip, with host/device CPU attribution.

The board's ESMFold2 numbers are all `page` cells (one warm fold, median of 4). A page cell
cannot see any win that comes from keeping work in flight across folds, which is the class of
win that took Boltz-2 from 13.5 to 3.5 s/fold (state/bxf/HOSTBOUND.md). This file measures the
other cell: fold the same 512 aa page fixture back to back in one process, weights resident,
for a fixed window, and report s/fold in steady state.

Width is 1 today and that is a finding, not an omission: `predict_many` exists only on Boltz-2
(tt_bio/boltz2.py:7163) and `_WorkerState.fold_one`'s off-thread `finish` covers OpenDDE and
Protenix only, so ESMFold2 has no device batch axis and no prep/write overlap to switch on.
What this harness adds beside the wall is the number that prices building one: per fold main
thread CPU and whole process CPU. If process CPU ~ wall, the chip is waiting on the host and
width will pay; if it is well under, the device is the wall and precision levers are the road.

    TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
      python3 perf/bxf_esmf/rate.py --model esmfold2-fast --duration-s 240 \
        --label base-normal --out artifacts/bxf-esmf/rate/base-normal.json

AICLK is sampled DURING every fold; a fold without its clock is not a measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="esmfold2-fast", help="esmfold2 | esmfold2-fast")
    ap.add_argument("--fast", action="store_true", help="fold in --fast mode (LEVERS_FAST)")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--duration-s", type=float, default=240.0)
    ap.add_argument("--max-folds", type=int, default=200)
    ap.add_argument("--threads", type=int, default=0, help="torch.set_num_threads; 0 leaves it alone")
    ap.add_argument("--levers", default=None, help="comma list added to the model's lever set")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="module knob set before the build, same syntax as probe_arm1.py "
                         "(e.g. T2_ROT_CM=True, bmm_res.DRAM_TAIL_SPLIT=4); repeatable")
    ap.add_argument("--label", default="rate")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(REPO / "perf"))

    git_sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True).stdout.strip()

    rec: dict = {
        "label": a.label, "model": a.model, "fast": a.fast, "cell": "rate", "width": 1,
        "host": socket.gethostname(), "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "pid": os.getpid(), "git": git_sha, "tree": str(REPO),
        "duration_target_s": a.duration_s, "warmup_target": a.warmup,
        "levers_added": a.levers, "omp": os.environ.get("OMP_NUM_THREADS"),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "warmup": [], "folds": [],
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def dump() -> None:
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1) + "\n")
        os.replace(tmp, a.out)

    dump()

    import torch
    torch.set_grad_enabled(False)
    if a.threads:
        torch.set_num_threads(a.threads)
    rec["torch_threads"] = torch.get_num_threads()

    import clocksample
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    from tt_bio.main import (_detect_p300_devices, _find_ttnn_mesh_graph_descriptor,
                             _resolve_sampling_steps)

    assert Path(T.__file__).resolve().is_relative_to(REPO), f"tt_bio from {T.__file__}"
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, a.model)

    # Module knobs must be set BEFORE build_fold: the build reads them when it plans the kernels.
    if a.set:
        import ast as _ast
        from tt_bio import (bmm_res as _bmm_res, esmfold2 as _esmfold2,
                            esmfold2_runtime as _er, pair_inject as _pair_inject,
                            pair_swiglu_ws as _pair_ws, trimul_tail as _trimul_tail)
        _mods = {"trimul_tail": _trimul_tail, "pair_swiglu_ws": _pair_ws, "bmm_res": _bmm_res,
                 "esmfold2": _esmfold2, "tenstorrent": T, "esmfold2_runtime": _er,
                 "pair_inject": _pair_inject}
        for kv in a.set:
            k, v = kv.split("=", 1)
            mn, at = k.split(".", 1) if "." in k else ("trimul_tail", k)
            mod = _mods[mn]
            assert hasattr(mod, at), f"{mn} has no knob {at}"
            setattr(mod, at, _ast.literal_eval(v))
    rec["set"] = a.set

    fixdir = REPO / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    msa_dir = REPO / f".msa_rate_{a.model}_{a.size}"

    t_load = time.perf_counter()
    one_fold, meta, state = B.build_fold(a.model, msa_dir, tgt, a3m, fast=a.fast)[:3]
    rec["load_s"] = round(time.perf_counter() - t_load, 2)
    arch = meta["hardware"]
    rec.update(arch=arch, recycling_steps=meta["recycling_steps"],
               sampling_steps=B.SAMPLING_STEPS, samples=meta["diffusion_samples"],
               struct_dir=meta["struct_dir"])

    # ESMFold2 enters its lever set per fold (esmfold2_runtime.fold_scope), from TT_BIO_LEVERS when
    # set, else the mode's set on this arch. So an added lever goes in the env string, not on a
    # `_levers` attribute (xmodel_ab.py:249 found the same).
    from tt_bio import esmfold2_runtime as ER
    base_set = T.parse_levers(ER.fold_levers(a.fast))
    if a.levers:
        base_set = base_set | T.parse_levers(a.levers)
        os.environ["TT_BIO_LEVERS"] = ",".join(sorted(base_set))
    rec["levers_live"] = sorted(base_set)
    rec["tt_bio_levers_env"] = os.environ.get("TT_BIO_LEVERS")
    dump()

    struct_dir = Path(meta["struct_dir"])

    def fold_once(tag: str) -> dict:
        ru0 = resource.getrusage(resource.RUSAGE_SELF)
        tc0 = time.thread_time()
        with clocksample.during(period=1.0) as clk:
            t0 = time.time()
            fold_s, m = one_fold()
            t1 = time.time()
        tc1 = time.thread_time()
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        s = clk.summary()
        med = min((v["median"] for v in s.values()), default=None)
        wall = t1 - t0
        proc_cpu = (ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)
        dg = sorted(hashlib.sha256(f.read_bytes()).hexdigest()[:16]
                    for f in sorted(struct_dir.rglob("*.cif")))
        return {
            "tag": tag, "t0": t0, "t1": t1,
            "wall_s": round(wall, 4), "fold_s": round(fold_s, 4),
            "main_cpu_s": round(tc1 - tc0, 3), "proc_cpu_s": round(proc_cpu, 3),
            "host_frac_main": round((tc1 - tc0) / wall, 3),
            "proc_cpu_per_wall": round(proc_cpu / wall, 3),
            "aiclk": s, "aiclk_median": med,
            "clock_artifact": med is None or clocksample.is_clock_artifact(med, arch),
            "plddt": None if m is None else m.get("plddt"),
            "digests": dg,
            "loadavg": [round(x, 2) for x in os.getloadavg()],
        }

    for w in range(a.warmup + 1):          # fold 0 is the cold fold (kernel compile)
        tag = "cold" if w == 0 else f"warm{w - 1}"
        r = fold_once(tag)
        rec["warmup"].append(r)
        print(f"[{tag}] {r['wall_s']:.4f} s  aiclk={r['aiclk_median']}  "
              f"cpu/wall={r['proc_cpu_per_wall']}  load={r['loadavg'][0]}  "
              f"dg={r['digests'][:1]}", flush=True)
        dump()

    t_steady = time.monotonic()
    i = 0
    while True:
        r = fold_once(f"s{i}")
        rec["folds"].append(r)
        elapsed = time.monotonic() - t_steady
        print(f"[steady {i}] {r['wall_s']:.4f} s/fold  aiclk={r['aiclk_median']}  "
              f"main_cpu={r['main_cpu_s']}  proc_cpu={r['proc_cpu_s']}  "
              f"load={r['loadavg'][0]}  elapsed={elapsed:.1f}s", flush=True)
        dump()
        i += 1
        if elapsed >= a.duration_s or i >= a.max_folds:
            break

    f = rec["folds"]
    walls = [x["wall_s"] for x in f]
    clks = [x["aiclk_median"] for x in f if x["aiclk_median"] is not None]
    steady_wall = f[-1]["t1"] - f[0]["t0"]
    mean = statistics.mean(walls)
    from tt_bio import keep_mul as _km
    rec["keep_mul_stats"] = list(_km.STATS)
    from tt_bio import esmfold2_runtime as _er
    rec["conf_rm_stats"] = list(_er.CONF_RM_STATS)  # narrow reads through the device untilize  # [served, declined]: a bit-identical lever proves it fired here
    rec["summary"] = {
        "folds": len(f),
        "steady_wall_s": round(steady_wall, 2),
        "s_per_fold_median": round(statistics.median(walls), 4),
        "s_per_fold_mean": round(mean, 4),
        "s_per_fold_throughput": round(steady_wall / (len(f) - 1), 4) if len(f) > 1 else None,
        "s_per_fold_min": round(min(walls), 4),
        "s_per_fold_max": round(max(walls), 4),
        "cv_pct": round(100.0 * statistics.stdev(walls) / mean, 2) if len(walls) > 1 else 0.0,
        "aiclk_median": round(statistics.median(clks), 1) if clks else None,
        "aiclk_min": min(clks) if clks else None,
        "clock_artifact_folds": sum(1 for x in f if x["clock_artifact"]),
        "main_cpu_s_median": round(statistics.median([x["main_cpu_s"] for x in f]), 3),
        "proc_cpu_s_median": round(statistics.median([x["proc_cpu_s"] for x in f]), 3),
        "proc_cpu_per_wall_median": round(statistics.median([x["proc_cpu_per_wall"] for x in f]), 3),
        "digests": sorted({d for x in f for d in x["digests"]}),
        "loadavg_max": max(x["loadavg"][0] for x in f),
    }
    rec["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    dump()
    s = rec["summary"]
    print(f"[rate] {a.label} {s['s_per_fold_median']:.4f} s/fold @ AICLK {s['aiclk_median']} MHz "
          f"({s['folds']} folds, CV {s['cv_pct']}%, cpu/wall {s['proc_cpu_per_wall_median']}, "
          f"digests {s['digests']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
