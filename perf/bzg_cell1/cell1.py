#!/usr/bin/env python3
"""Single-chip Boltz-2 B=8 headline cell (BZG): 2 warm blocks then >= 300 s steady.

Matches perf/bzg_scale32/server.py --width 8 on the FAIR ColabFold-CUDA protocol
(cfcb_512 single sequence, 3 recycles, 200 steps, 1 sample, shipped BH defaults,
diffusion trace on, overlapped host featurisation and CIF write in a process-isolated
worker by default or on one thread with --host-mode thread).

    TT_VISIBLE_DEVICES=30 python perf/bzg_cell1/cell1.py \
        --width 8 --warmup 2 --duration-s 300 --threads 2 \
        --timing-lock /tmp/bzg-timing.lock --work-dir /tmp/cell1_c30 --out out/c30.json
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import resource
import shutil
import socket
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def a2t_sparse_state() -> dict:
    """Lever flag plus every live diffusion runtime cache's a2t_sparse entry (None when the lever is off)."""
    import gc

    from tt_bio.tenstorrent import TorchWrapper, lever

    caches = [o._runtime_cache for o in gc.get_objects()
              if isinstance(o, TorchWrapper) and "a2t_sparse" in getattr(o, "_runtime_cache", {})]
    vals = [c["a2t_sparse"] is not None for c in caches]
    return {"lever": lever("dit_sparse_a2t"), "caches": len(caches), "set": any(vals) or lever("dit_sparse_a2t")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--duration-s", type=float, default=300.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--target", default="cfcb")
    ap.add_argument("--timing-lock", default="")
    ap.add_argument("--timing-lock-mode", choices=("ex", "sh"), default="ex")
    ap.add_argument("--host-mode", choices=("thread", "process"), default="process")
    ap.add_argument("--host-nice", type=int, default=10)
    ap.add_argument("--host-threads", type=int, default=1)
    ap.add_argument("--host-sched", choices=("other", "idle"), default="other")
    ap.add_argument("--cpu-affinity", choices=("auto", "ccd", "corepair", "none"), default="auto")
    ap.add_argument("--barrier-dir", default="")
    ap.add_argument("--barrier-n", type=int, default=0)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    chip = os.environ["TT_VISIBLE_DEVICES"]
    sys.path.insert(0, str(REPO))
    from tt_bio.runtime import apply_device_cpu_affinity

    try:
        chip_idx = int(chip.split(",")[0].strip())
    except ValueError:
        chip_idx = None
    if chip_idx is not None:
        apply_device_cpu_affinity(chip_idx, mode=a.cpu_affinity)

    work = Path(a.work_dir)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    git_sha = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True,
    ).stdout.strip()
    if not git_sha and (REPO / ".commit").exists():
        git_sha = (REPO / ".commit").read_text().strip()[:10]

    rec: dict = {
        "host": socket.gethostname(),
        "chip": chip,
        "pid": os.getpid(),
        "git": git_sha,
        "width": a.width,
        "host_mode": a.host_mode,
        "host_nice": a.host_nice if a.host_mode == "process" else None,
        "host_threads": a.host_threads if a.host_mode == "process" else None,
        "host_sched": a.host_sched if a.host_mode == "process" else None,
        "cpu_affinity_mode": a.cpu_affinity,
        "warmup_target": a.warmup,
        "duration_target_s": a.duration_s,
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "affinity": sorted(os.sched_getaffinity(0)),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "warmup": [],
        "blocks": [],
    }

    def dump() -> None:
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1) + "\n")
        os.replace(tmp, out_path)

    dump()

    sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(REPO / "perf"))
    sys.path.insert(0, str(REPO / "perf" / "other512"))

    import torch
    torch.set_grad_enabled(False)
    if a.threads:
        torch.set_num_threads(a.threads)
    rec["torch_threads"] = torch.get_num_threads()

    import clocksample
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    from fold_ab_multi import patch_boltz2_cfg
    from tt_bio import hostlane
    from tt_bio.main import (
        _detect_p300_devices,
        _find_ttnn_mesh_graph_descriptor,
        _resolve_recycling_steps,
        _resolve_sampling_steps,
        to_batch,
        write_result,
    )
    from tt_bio.runtime import seed_everything

    assert Path(T.__file__).resolve().is_relative_to(REPO), f"tt_bio from {T.__file__}"
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    patch_boltz2_cfg(diffusion_trace=None)  # shipped Blackhole default

    fixdir = REPO / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_512.yaml", fixdir / f"{a.target}_512.a3m"
    t_load = time.perf_counter()
    _one, meta, state = B.build_fold("boltz2", work / f"msa_c{chip}", tgt, a3m)[:3]
    cfg = meta["job_cfg"]
    arch = meta["hardware"]
    rec.update(
        load_s=round(time.perf_counter() - t_load, 2),
        recycling_steps=meta["recycling_steps"],
        sampling_steps=B.SAMPLING_STEPS,
        samples=meta["diffusion_samples"],
        seed=cfg.get("seed"),
        arch=arch,
    )
    dump()

    if a.host_mode == "process":
        from tt_bio.hostproc import Boltz2HostProcess

        host_proc = Boltz2HostProcess(
            cfg,
            nice=a.host_nice,
            torch_threads=a.host_threads,
            sched_idle=(a.host_sched == "idle"),
        )
        rec["host_worker_pid"] = host_proc.worker_pid
        host = None
    else:
        host_proc = None
        host = ThreadPoolExecutor(1, thread_name_prefix="bzg-host")

    def _prep_one(p: Path):
        feats, st = state.prepare(p, method=cfg.get("method"), progress=state.pfn)
        return feats, st, to_batch(feats, state.torch_device), None

    prep = hostlane.beside(lambda paths: [_prep_one(p) for p in paths])

    def write(prepared, preds, sdir: Path):
        sdir.mkdir(parents=True, exist_ok=True)
        pl = []
        for (_f, st, batch, _s), pred in zip(prepared, preds):
            m, _best = write_result(
                pred, batch, st, sdir, cfg["output_format"],
                cfg["write_pae"], cfg["write_pde"], cfg["write_embeddings"],
                cfg.get("contact_cutoff", 8.0),
            )
            pl.append(round(float(m["plddt"]), 6))
        dg = sorted(hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sdir.rglob("*.cif"))
        assert len(dg) == len(prepared), f"{len(dg)} CIFs for {len(prepared)} targets"
        return dg, pl

    write = hostlane.beside(write)

    def submit_prep(paths: list[Path]):
        if host_proc is not None:
            return host_proc.submit_prep(paths)
        return host.submit(prep, paths)

    def finish_write(wf):
        if host_proc is not None:
            dg, pl, _m, _w_wall, w_cpu = wf.result()
            return dg, pl, w_cpu
        dg, pl = wf.result()
        return dg, pl, 0.0

    def stage_paths(tag: str) -> list[Path]:
        d = work / "inputs" / tag
        d.mkdir(parents=True, exist_ok=True)
        ps = []
        for i in range(a.width):
            p = d / f"{tag}_{i}.yaml"
            shutil.copy(tgt, p)
            ps.append(p)
        return ps

    def fold_wide(prep_fut, sdir: Path, then):
        ru0, tc0 = resource.getrusage(resource.RUSAGE_SELF), time.thread_time()
        with clocksample.during(period=1.0) as clk:
            t0 = time.time()
            if host_proc is not None:
                b_id, slot_idx, batches, _p_wall, p_cpu = host_proc.unpack_prep(prep_fut.result())
                n = len(batches)
                nxt = then()
                if cfg.get("seed") is not None:
                    seed_everything(cfg["seed"])
                with torch.no_grad(), state._maybe_ref_bf16():
                    preds = state.model.predict_many(batches)
                wf = host_proc.submit_write(b_id, preds, sdir, compute_digests=True)
                del preds, batches
                host_proc.release_slot(slot_idx)
            else:
                prepared = prep_fut.result()
                p_cpu = 0.0
                n = len(prepared)
                nxt = then()
                if cfg.get("seed") is not None:
                    seed_everything(cfg["seed"])
                with torch.no_grad(), state._maybe_ref_bf16():
                    preds = state.model.predict_many([p[2] for p in prepared])
                wf = host.submit(write, prepared, preds, sdir)
            t1 = time.time()
        tc1, ru1 = time.thread_time(), resource.getrusage(resource.RUSAGE_SELF)
        s = clk.summary()
        med = min((v["median"] for v in s.values()), default=None)
        return {
            "folds": n,
            "width": n,
            "t0": t0,
            "t1": t1,
            "wall_s": round(t1 - t0, 3),
            "s_per_fold": round((t1 - t0) / n, 4),
            "main_cpu_s": round(tc1 - tc0, 3),
            "proc_cpu_s": round((ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime), 3),
            "host_prep_cpu_s": round(p_cpu, 3),
            "aiclk": s,
            "aiclk_median": med,
            "clock_artifact": med is None or clocksample.is_clock_artifact(med, arch),
            "loadavg": [round(x, 2) for x in os.getloadavg()],
            "_next": nxt,
        }, wf

    # 1) Warmup blocks (no timing lock held)
    for w in range(a.warmup):
        ps = stage_paths(f"warm{w}")
        r, wf = fold_wide(submit_prep(ps), work / f"out_warm{w}", lambda: None)
        r.pop("_next")
        r["digests"], r["plddt"], w_cpu = finish_write(wf)
        r["host_write_cpu_s"] = round(w_cpu, 3)
        rec["warmup"].append(r)
        if w == 0:
            rec["a2t_sparse"] = a2t_sparse_state()
            if rec["a2t_sparse"]["set"]:
                raise SystemExit(f"dit_sparse_a2t is ON: {rec['a2t_sparse']}")
        print(
            f"[warm {w}] {r['s_per_fold']:.4f} s/fold  wall={r['wall_s']:.3f}s  "
            f"aiclk={r['aiclk_median']}  load={r['loadavg'][0]}  dg={r['digests'][0]}",
            flush=True,
        )
        dump()

    # 1b) Optional concurrent pre-lock barrier so all N chips enter steady state together
    if a.barrier_dir and a.barrier_n > 1:
        bdir = Path(a.barrier_dir)
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / f"ready_c{chip}").write_text(f"{os.getpid()}\n")
        t_b = time.perf_counter()
        while len(list(bdir.glob("ready_c*"))) < a.barrier_n:
            if time.perf_counter() - t_b > 300.0:
                break
            time.sleep(0.2)
        rec["barrier_wait_s"] = round(time.perf_counter() - t_b, 2)

    # 2) Acquire timing lock for steady window
    lock_fh = None
    if a.timing_lock:
        t_lk = time.perf_counter()
        lock_fh = open(a.timing_lock, "a+")
        lock_op = fcntl.LOCK_SH if a.timing_lock_mode == "sh" else fcntl.LOCK_EX
        fcntl.flock(lock_fh.fileno(), lock_op)
        wait_s = round(time.perf_counter() - t_lk, 2)
        rec["timing_lock_wait_s"] = wait_s
        rec["timing_lock_mode"] = a.timing_lock_mode
        print(f"[lock] acquired {a.timing_lock} ({a.timing_lock_mode}) after {wait_s:.2f}s", flush=True)
        if wait_s > 5.0:
            ps = stage_paths("warm_postlock")
            r, wf = fold_wide(submit_prep(ps), work / "out_warm_postlock", lambda: None)
            r.pop("_next")
            r["digests"], r["plddt"], w_cpu = finish_write(wf)
            r["host_write_cpu_s"] = round(w_cpu, 3)
            rec["warmup"].append(r)
            print(f"[warm postlock] {r['s_per_fold']:.4f} s/fold  aiclk={r['aiclk_median']}", flush=True)
            dump()

    # 3) Steady window (>= duration_s), overlapped host prep + CIF write
    try:
        t_steady_mono = time.monotonic()
        b = 0
        nxt = submit_prep(stage_paths(f"b{b}"))
        last = None
        while True:
            sdir = work / f"out_b{b}"
            # Keep feeding blocks until steady window reaches duration_s
            def queue_next(idx=b + 1):
                return submit_prep(stage_paths(f"b{idx}"))

            r, wf = fold_wide(nxt, sdir, queue_next)
            nxt = r.pop("_next")
            if last is not None:
                lr, lwf = last
                lr["digests"], lr["plddt"], w_cpu = finish_write(lwf)
                lr["host_write_cpu_s"] = round(w_cpu, 3)
                rec["blocks"].append(lr)
                dump()
            elapsed = time.monotonic() - t_steady_mono
            print(
                f"[steady {b}] {r['s_per_fold']:.4f} s/fold  wall={r['wall_s']:.3f}s  "
                f"aiclk={r['aiclk_median']}  load={r['loadavg'][0]}  elapsed={elapsed:.1f}s",
                flush=True,
            )
            last = (r, wf)
            b += 1
            if elapsed >= a.duration_s:
                break
        # Drain the pre-queued next prep and last write
        if host_proc is not None:
            b_id, s_idx, _b, _, _ = host_proc.unpack_prep(nxt.result())
            del _b
            host_proc.release_slot(s_idx)
            host_proc.drop_block(b_id)
        else:
            nxt.result()
        if last is not None:
            lr, lwf = last
            lr["digests"], lr["plddt"], w_cpu = finish_write(lwf)
            lr["host_write_cpu_s"] = round(w_cpu, 3)
            rec["blocks"].append(lr)
            dump()
    finally:
        if host_proc is not None:
            host_proc.shutdown(wait=True)
        if host is not None:
            host.shutdown(wait=True)
        if lock_fh is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            lock_fh.close()

    # 4) Summary statistics
    blks = rec["blocks"]
    n_folds = sum(x["folds"] for x in blks)
    steady_wall = blks[-1]["t1"] - blks[0]["t0"]
    spf = [x["s_per_fold"] for x in blks]
    mean_spf = steady_wall / n_folds
    blk_mean = statistics.mean(spf)
    blk_med = statistics.median(spf)
    blk_sd = statistics.stdev(spf) if len(spf) > 1 else 0.0
    cv_pct = 100.0 * blk_sd / blk_mean if blk_mean else 0.0
    clks = [x["aiclk_median"] for x in blks if x["aiclk_median"] is not None]
    loads = [x["loadavg"][0] for x in blks]
    warm_sets = {tuple(x["digests"]) for x in rec["warmup"]}
    steady_sets = {tuple(x["digests"]) for x in blks}
    proc_cpu_pf = sum(x["proc_cpu_s"] for x in blks) / n_folds
    host_cpu_pf = sum(x.get("host_prep_cpu_s", 0.0) + x.get("host_write_cpu_s", 0.0) for x in blks) / n_folds

    rec["summary"] = {
        "n_blocks": len(blks),
        "n_folds": n_folds,
        "steady_wall_s": round(steady_wall, 3),
        "mean_s_per_fold": round(mean_spf, 4),
        "block_mean_s_per_fold": round(blk_mean, 4),
        "block_median_s_per_fold": round(blk_med, 4),
        "block_stdev_s_per_fold": round(blk_sd, 4),
        "block_min_s_per_fold": round(min(spf), 4),
        "block_max_s_per_fold": round(max(spf), 4),
        "cv_pct": round(cv_pct, 3),
        "aiclk_median_of_blocks": round(statistics.median(clks), 1) if clks else None,
        "aiclk_min_block_median": min(clks) if clks else None,
        "aiclk_max_block_median": max(clks) if clks else None,
        "n_clock_artifacts": sum(1 for x in blks if x["clock_artifact"]),
        "loadavg_min": min(loads) if loads else None,
        "loadavg_max": max(loads) if loads else None,
        "main_cpu_s_per_fold": round(sum(x["main_cpu_s"] for x in blks) / n_folds, 3),
        "proc_cpu_s_per_fold": round(proc_cpu_pf, 3),
        "host_cpu_s_per_fold": round(host_cpu_pf, 3),
        "total_cpu_s_per_fold": round(proc_cpu_pf + host_cpu_pf, 3),
        "warm_digest_sets": len(warm_sets),
        "steady_digest_sets": len(steady_sets),
        "all_digests_identical": len(warm_sets | steady_sets) == 1,
        "steady_digest_sample": blks[0]["digests"] if blks else [],
    }
    rec["maxrss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    dump()
    print("SUMMARY", json.dumps(rec["summary"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
