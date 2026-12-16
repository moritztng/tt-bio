#!/usr/bin/env python3
"""N-chip Boltz-2 server on one Galaxy host: one resident process per chip, one shared work queue.

    server.py --chips 0,1,2,3 --mode capped --folds-per-chip 12 --block 4 --out run.json

The parent stages `folds-per-chip x N` copies of the fixture into a shared queue directory and
starts one worker per chip (TT_VISIBLE_DEVICES=<chip>). Each worker opens its chip, loads the model
once, runs --warmup private folds, then waits at a barrier so every chip enters the steady window
together. After the barrier each worker claims up to --block targets at a time (atomic rename out of
the queue) and folds them through `_WorkerState.predict_many`, which for Boltz-2 streams the host
stages (featurise + embed fold i+1, write fold i-1) beside the chip's fold i.

Modes (host CPU recipe):
    default  torch/OMP threads left at their defaults, no affinity (what every row did before 12:25Z)
    capped   OMP/MKL/torch threads = --threads, each worker pinned with taskset to one physical
             core and its SMT sibling (core c and c+--smt-offset), cores handed out CCD-first so
             the first 8 chips each own an L3 (cores 0,4,8,...; then 1,5,9,...)

Per block the worker records wall, main-thread CPU (time.thread_time on the fold thread), process
CPU, AICLK sampled during the block (perf/clocksample.py) and loadavg. Every CIF digest is recorded;
one run's digests must all be equal (same fixture, same seed), across chips too.
Protocol: the ColabFold-CUDA cell (state/bzg/FAIR.md): cfcb_512 single sequence, 3 recycles,
200 steps, 1 sample, shipped Blackhole defaults (diffusion trace on).
"""
import argparse
import hashlib
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def ccd_core(i, ccds=8, per_ccd=4):
    """i-th worker's physical core: one per CCD first, then the next core in each CCD."""
    return (i % ccds) * per_ccd + i // ccds


# ---------------------------------------------------------------------------------------- worker
def worker(a) -> int:
    chip = os.environ["TT_VISIBLE_DEVICES"]
    run = Path(a.run_dir)
    log = run / f"w{chip}.json"
    rec = {"chip": chip, "pid": os.getpid(), "omp": os.environ.get("OMP_NUM_THREADS"),
           "affinity": sorted(os.sched_getaffinity(0)), "blocks": [], "warmup": []}

    def dump():
        log.write_text(json.dumps(rec, indent=1))

    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(REPO / "perf"))
    import torch
    torch.set_grad_enabled(False)
    if a.threads:
        torch.set_num_threads(a.threads)
    rec["torch_threads"] = torch.get_num_threads()
    import tt_baseline as B
    import clocksample
    import tt_bio.tenstorrent as T
    from tt_bio.main import (_resolve_sampling_steps, _resolve_recycling_steps,
                             _detect_p300_devices, _find_ttnn_mesh_graph_descriptor)
    assert Path(T.__file__).resolve().is_relative_to(REPO), f"tt_bio from {T.__file__}"
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    sys.path.insert(0, str(REPO / "perf" / "other512"))
    from fold_ab_multi import patch_boltz2_cfg
    patch_boltz2_cfg(diffusion_trace=None)          # shipped default

    fixdir = REPO / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_512.yaml", fixdir / f"{a.target}_512.a3m"
    t = time.perf_counter()
    _one, meta, state = B.build_fold("boltz2", run / f"msa_c{chip}", tgt, a3m)[:3]
    cfg = meta["job_cfg"]
    arch = meta["hardware"]
    rec.update(load_s=round(time.perf_counter() - t, 2), recycling_steps=meta["recycling_steps"],
               sampling_steps=B.SAMPLING_STEPS, samples=meta["diffusion_samples"], arch=arch)
    dump()

    def fold_block(paths, sdir):
        sdir.mkdir(parents=True, exist_ok=True)
        c = dict(cfg, struct_dir=str(sdir))
        ru0, tc0 = resource.getrusage(resource.RUSAGE_SELF), time.thread_time()
        with clocksample.during(period=1.0) as clk:
            t0 = time.time()
            res = state.predict_many(paths, c) if len(paths) > 1 else [state.predict_one(paths[0], c)]
            t1 = time.time()
        tc1, ru1 = time.thread_time(), resource.getrusage(resource.RUSAGE_SELF)
        s = clk.summary()
        med = min((v["median"] for v in s.values()), default=None)
        dg = sorted(hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sdir.rglob("*.cif"))
        assert len(dg) == len(paths), f"{len(dg)} CIFs for {len(paths)} targets"
        return {"folds": len(paths), "t0": t0, "t1": t1, "wall_s": round(t1 - t0, 3),
                "s_per_fold": round((t1 - t0) / len(paths), 4),
                "main_cpu_s": round(tc1 - tc0, 3),
                "proc_cpu_s": round((ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime), 3),
                "aiclk": s, "aiclk_median": med,
                "clock_artifact": med is None or clocksample.is_clock_artifact(med, arch),
                "loadavg": os.getloadavg(), "digests": dg,
                "plddt": [round(float(r[0]["plddt"]), 6) for r in res]}

    priv = run / f"priv_c{chip}"
    priv.mkdir(exist_ok=True)
    for w in range(a.warmup):
        p = priv / f"warm{w}.yaml"
        shutil.copy(tgt, p)
        r = fold_block([p], run / f"out_c{chip}" / f"warm{w}")
        rec["warmup"].append(r)
        dump()
    (run / f"ready_{chip}").touch()
    while not (run / "go").exists():
        time.sleep(0.1)

    q, mine = run / "queue", run / f"claimed_c{chip}"
    mine.mkdir(exist_ok=True)
    b = 0
    while True:
        got = []
        for f in sorted(q.glob("*.yaml")):
            try:
                os.rename(f, mine / f.name)
            except FileNotFoundError:
                continue
            got.append(mine / f.name)
            if len(got) == a.block:
                break
        if not got:
            break
        r = fold_block(got, run / f"out_c{chip}" / f"b{b}")
        r["targets"] = [g.name for g in got]
        rec["blocks"].append(r)
        dump()
        b += 1
    rec["done"] = time.time()
    dump()
    return 0


# ---------------------------------------------------------------------------------------- parent
def parent(a) -> int:
    chips = [c.strip() for c in a.chips.split(",") if c.strip()]
    run = Path(a.run_dir or f"/tmp/bzg-scale32-{int(time.time())}")
    if run.exists():
        shutil.rmtree(run)
    (run / "queue").mkdir(parents=True)
    fix = REPO / "perf" / "size512" / "fixtures" / f"{a.target}_512.yaml"
    for k in range(a.folds_per_chip * len(chips)):
        shutil.copy(fix, run / "queue" / f"fold_{k:04d}.yaml")

    procs = []
    for i, chip in enumerate(chips):
        env = dict(os.environ, TT_VISIBLE_DEVICES=chip)
        cmd = [sys.executable, __file__, "--worker", "--run-dir", str(run), "--target", a.target,
               "--block", str(a.block), "--warmup", str(a.warmup)]
        if a.mode == "capped":
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env[k] = str(a.threads)
            core = ccd_core(i)
            cmd = ["taskset", "-c", f"{core},{core + a.smt_offset}"] + cmd + ["--threads", str(a.threads)]
        else:
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env.pop(k, None)
        lf = open(run / f"w{chip}.log", "w")
        procs.append((chip, subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                             cwd=str(REPO))))
    out = {"doc": __doc__.split("\n")[0], "chips": chips, "mode": a.mode, "threads": a.threads,
           "target": a.target, "folds_per_chip": a.folds_per_chip, "block": a.block,
           "commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                                    text=True).stdout.strip(),
           "host": os.uname().nodename, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "run_dir": str(run)}

    def alive():
        return [c for c, p in procs if p.poll() is None]

    while not all((run / f"ready_{c}").exists() for c in chips):
        dead = [c for c, p in procs if p.poll() is not None and not (run / f"ready_{c}").exists()]
        if dead:
            out["error"] = f"workers died before the barrier: chips {dead}"
            for _c, p in procs:
                p.kill()
            Path(a.out).write_text(json.dumps(out, indent=1))
            return 2
        time.sleep(0.5)
    out["t_go"] = time.time()
    out["loadavg_go"] = os.getloadavg()
    (run / "go").touch()
    rcs = {c: p.wait() for c, p in procs}
    out["t_end"] = time.time()
    out["rcs"] = rcs

    workers = {c: json.loads((run / f"w{c}.json").read_text()) for c in chips}
    out["workers"] = workers
    blocks = [b for w in workers.values() for b in w["blocks"]]
    t_steady_end = min(max((b["t1"] for b in w["blocks"]), default=out["t_go"]) for w in workers.values())
    digests = {d for b in blocks for d in b["digests"]}
    per_chip = {}
    for c, w in workers.items():
        bs = w["blocks"]
        f = sum(b["folds"] for b in bs)
        if not f:
            continue
        per_chip[c] = {"folds": f, "s_per_fold": round(sum(b["wall_s"] for b in bs) / f, 3),
                       "main_cpu_per_fold": round(sum(b["main_cpu_s"] for b in bs) / f, 3),
                       "proc_cpu_per_fold": round(sum(b["proc_cpu_s"] for b in bs) / f, 3),
                       "aiclk_median_min": min((b["aiclk_median"] for b in bs if b["aiclk_median"]),
                                               default=None),
                       "warm1_s": w["warmup"][-1]["wall_s"] if w["warmup"] else None}
    # folds inside [t_go, t_steady_end], a block still running at the end counted pro rata
    in_window = sum(b["folds"] * max(0.0, min(b["t1"], t_steady_end) - max(b["t0"], out["t_go"]))
                    / (b["t1"] - b["t0"]) for b in blocks)
    tot = sum(b["folds"] for b in blocks)
    vals = [v["s_per_fold"] for v in per_chip.values()]
    out["summary"] = {
        "n_chips": len(chips), "mode": a.mode, "folds": tot,
        "per_chip": per_chip,
        "s_per_fold_chip_mean": round(statistics.mean(vals), 3) if vals else None,
        "s_per_fold_chip_max": max(vals) if vals else None,
        "folds_per_hour_all_chips_steady": round(3600 * in_window / (t_steady_end - out["t_go"]), 1)
        if t_steady_end > out["t_go"] else None,
        "folds_per_hour_incl_tail": round(3600 * tot / (out["t_end"] - out["t_go"]), 1),
        "main_cpu_per_fold": round(sum(b["main_cpu_s"] for b in blocks) / tot, 3) if tot else None,
        "proc_cpu_per_fold": round(sum(b["proc_cpu_s"] for b in blocks) / tot, 3) if tot else None,
        "loadavg_max": max((b["loadavg"][0] for b in blocks), default=None),
        "clock_artifact_blocks": sum(b["clock_artifact"] for b in blocks),
        "digests": sorted(digests), "digest_unique": len(digests) == 1,
        "rcs_ok": all(v == 0 for v in rcs.values()),
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))
    return 0 if out["summary"]["rcs_ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--chips", default="")
    ap.add_argument("--mode", choices=("default", "capped"), default="capped")
    ap.add_argument("--threads", type=int, default=0, help="capped: OMP/torch threads per worker (2)")
    ap.add_argument("--smt-offset", type=int, default=32)
    ap.add_argument("--target", default="cfcb")
    ap.add_argument("--folds-per-chip", type=int, default=12)
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    if a.mode == "capped" and not a.threads:
        a.threads = 2
    return parent(a)


if __name__ == "__main__":
    sys.exit(main())
