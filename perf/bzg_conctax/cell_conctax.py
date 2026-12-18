#!/usr/bin/env python3
"""Single-chip Boltz-2 cell harness with host CPU/thread affinity instrumentation (bzg-conctax).

Matches perf/bzg_cell1/cell1.py's exact model load, warmup, predict_many, hostlane,
and steady-state loop on origin/main, adding:
  - optional per-thread CPU pinning (--main-cpus, --bg-cpus)
  - optional host runtime tuning (--park-threads: drop numpy THP hint + interop=1)
  - pre-lock concurrent barrier (--barrier-dir / --barrier-n) so all N chips enter
    the steady window simultaneously
  - per-block host diagnostics (prep_wait_s, cpu_mhz, voluntary/involuntary ctx switches, psr)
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
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def parse_cpuset(spec: str) -> set[int]:
    cpus: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def pin_other_threads(main_tid: int, bg_cpus: set[int]) -> int:
    """Pin every thread in /proc/self/task except main_tid to bg_cpus. Returns count pinned."""
    n = 0
    try:
        tids = [int(x) for x in os.listdir("/proc/self/task") if x.isdigit()]
    except OSError:
        return 0
    for tid in tids:
        if tid == main_tid:
            continue
        try:
            os.sched_setaffinity(tid, bg_cpus)
            n += 1
        except (OSError, PermissionError):
            pass
    return n


def read_thread_csw(tid: int) -> tuple[int, int]:
    vcsw = nvcsw = 0
    try:
        with open(f"/proc/self/task/{tid}/status") as f:
            for line in f:
                if line.startswith("voluntary_ctxt_switches:"):
                    vcsw = int(line.split()[1])
                elif line.startswith("nonvoluntary_ctxt_switches:"):
                    nvcsw = int(line.split()[1])
    except OSError:
        pass
    return vcsw, nvcsw


def read_thread_psr(tid: int) -> int:
    try:
        raw = Path(f"/proc/self/task/{tid}/stat").read_text()
        fields = raw.rsplit(")", 1)[1].split()
        return int(fields[36])
    except Exception:
        return -1


def sample_cpu_mhz(cpus: list[int]) -> float | None:
    vals = []
    for c in cpus:
        try:
            khz = int(Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq").read_text().strip())
            vals.append(khz / 1000.0)
        except OSError:
            pass
    return round(statistics.median(vals), 1) if vals else None


def wait_barrier(barrier_dir: Path, n_expected: int, tag: str, timeout_s: float = 300.0) -> float:
    barrier_dir.mkdir(parents=True, exist_ok=True)
    (barrier_dir / f"ready_{tag}").write_text(f"{os.getpid()} {time.time():.3f}\n")
    t0 = time.monotonic()
    while True:
        ready = len(list(barrier_dir.glob("ready_*")))
        if ready >= n_expected:
            return round(time.monotonic() - t0, 2)
        if time.monotonic() - t0 >= timeout_s:
            return round(time.monotonic() - t0, 2)
        time.sleep(0.25)


def a2t_sparse_state() -> dict:
    import gc
    from tt_bio.tenstorrent import TorchWrapper, lever

    caches = [o._runtime_cache for o in gc.get_objects()
              if isinstance(o, TorchWrapper) and "a2t_sparse" in getattr(o, "_runtime_cache", {})]
    vals = [c["a2t_sparse"] is not None for c in caches]
    return {"lever": lever("dit_sparse_a2t"), "caches": len(caches), "set": any(vals) or lever("dit_sparse_a2t")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--duration-s", type=float, default=120.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--target", default="cfcb")
    ap.add_argument("--timing-lock", default="")
    ap.add_argument("--timing-lock-mode", choices=("ex", "sh"), default="sh")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="unspecified")
    ap.add_argument("--main-cpus", default="")
    ap.add_argument("--bg-cpus", default="")
    ap.add_argument("--park-threads", action="store_true")
    ap.add_argument("--interop-threads", type=int, default=0)
    ap.add_argument("--barrier-dir", default="")
    ap.add_argument("--barrier-n", type=int, default=0)
    a = ap.parse_args()

    chip = os.environ["TT_VISIBLE_DEVICES"]
    main_tid = threading.get_native_id()
    main_cpus = parse_cpuset(a.main_cpus) if a.main_cpus else None
    bg_cpus = parse_cpuset(a.bg_cpus) if a.bg_cpus else None

    if main_cpus:
        os.sched_setaffinity(main_tid, main_cpus)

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
        "arm": a.arm,
        "pid": os.getpid(),
        "git": git_sha,
        "width": a.width,
        "warmup_target": a.warmup,
        "duration_target_s": a.duration_s,
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY"),
        "numpy_hugepage": os.environ.get("NUMPY_MADVISE_HUGEPAGE"),
        "park_threads": a.park_threads,
        "affinity": sorted(os.sched_getaffinity(0)),
        "main_cpus": sorted(main_cpus) if main_cpus else None,
        "bg_cpus": sorted(bg_cpus) if bg_cpus else None,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "warmup": [],
        "blocks": [],
    }

    def dump() -> None:
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1) + "\n")
        os.replace(tmp, out_path)

    dump()

    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(REPO / "perf"))
    sys.path.insert(0, str(REPO / "perf" / "other512"))

    if a.park_threads:
        from tt_bio.runtime import drop_numpy_hugepage_hint
        drop_numpy_hugepage_hint()

    import torch
    torch.set_grad_enabled(False)
    if a.threads:
        torch.set_num_threads(a.threads)
    interop = a.interop_threads or (1 if a.park_threads else 0)
    if interop:
        try:
            torch.set_num_interop_threads(interop)
        except RuntimeError:
            pass
    rec["torch_threads"] = torch.get_num_threads()
    rec["torch_interop_threads"] = torch.get_num_interop_threads()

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
    patch_boltz2_cfg(diffusion_trace=None)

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

    def _init_host_worker() -> None:
        if bg_cpus:
            try:
                os.sched_setaffinity(0, bg_cpus)
            except OSError:
                pass

    host = ThreadPoolExecutor(1, thread_name_prefix="bzg-host", initializer=_init_host_worker)

    def apply_thread_pins() -> None:
        if main_cpus:
            os.sched_setaffinity(main_tid, main_cpus)
        if bg_cpus:
            pin_other_threads(main_tid, bg_cpus)

    apply_thread_pins()
    dump()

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

    def stage_paths(tag: str) -> list[Path]:
        d = work / "inputs" / tag
        d.mkdir(parents=True, exist_ok=True)
        ps = []
        for i in range(a.width):
            p = d / f"{tag}_{i}.yaml"
            shutil.copy(tgt, p)
            ps.append(p)
        return ps

    freq_cpus = sorted(main_cpus) if main_cpus else sorted(os.sched_getaffinity(0))

    def fold_wide(prep_fut, sdir: Path, then):
        apply_thread_pins()
        ru0, tc0 = resource.getrusage(resource.RUSAGE_SELF), time.thread_time()
        vc0, nvc0 = read_thread_csw(main_tid)
        with clocksample.during(period=1.0) as clk:
            t0 = time.time()
            tw0 = time.perf_counter()
            prepared = prep_fut.result()
            prep_wait_s = time.perf_counter() - tw0
            nxt = then()
            if cfg.get("seed") is not None:
                seed_everything(cfg["seed"])
            with torch.no_grad(), state._maybe_ref_bf16():
                preds = state.model.predict_many([p[2] for p in prepared])
            t1 = time.time()
        tc1, ru1 = time.thread_time(), resource.getrusage(resource.RUSAGE_SELF)
        vc1, nvc1 = read_thread_csw(main_tid)
        s = clk.summary()
        med = min((v["median"] for v in s.values()), default=None)
        n = len(prepared)
        psr = read_thread_psr(main_tid)
        mhz = sample_cpu_mhz([psr] if psr >= 0 else freq_cpus[:4])
        return {
            "folds": n,
            "width": n,
            "t0": t0,
            "t1": t1,
            "wall_s": round(t1 - t0, 3),
            "s_per_fold": round((t1 - t0) / n, 4),
            "prep_wait_s": round(prep_wait_s, 4),
            "main_cpu_s": round(tc1 - tc0, 3),
            "proc_cpu_s": round((ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime), 3),
            "main_vcsw": vc1 - vc0,
            "main_nvcsw": nvc1 - nvc0,
            "main_psr": psr,
            "cpu_mhz": mhz,
            "aiclk": s,
            "aiclk_median": med,
            "clock_artifact": med is None or clocksample.is_clock_artifact(med, arch),
            "loadavg": [round(x, 2) for x in os.getloadavg()],
            "_next": nxt,
        }, host.submit(write, prepared, preds, sdir)

    # 1) Warmup blocks
    for w in range(a.warmup):
        ps = stage_paths(f"warm{w}")
        r, wf = fold_wide(host.submit(prep, ps), work / f"out_warm{w}", lambda: None)
        r.pop("_next")
        r["digests"], r["plddt"] = wf.result()
        rec["warmup"].append(r)
        if w == 0:
            apply_thread_pins()
            rec["a2t_sparse"] = a2t_sparse_state()
            if rec["a2t_sparse"]["set"]:
                raise SystemExit(f"dit_sparse_a2t is ON: {rec['a2t_sparse']}")
        print(
            f"[warm {w}] arm={a.arm} {r['s_per_fold']:.4f} s/fold  aiclk={r['aiclk_median']}  "
            f"psr={r['main_psr']}  mhz={r['cpu_mhz']}  load={r['loadavg'][0]}  dg={r['digests'][0]}",
            flush=True,
        )
        dump()

    # 1b) Concurrent barrier so all chips enter the timing lock / steady window together
    if a.barrier_dir and a.barrier_n > 1:
        bw = wait_barrier(Path(a.barrier_dir), a.barrier_n, f"c{chip}")
        rec["barrier_wait_s"] = bw
        print(f"[barrier] chip={chip} waited {bw:.2f}s for {a.barrier_n} chips", flush=True)
        dump()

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
            r, wf = fold_wide(host.submit(prep, ps), work / "out_warm_postlock", lambda: None)
            r.pop("_next")
            r["digests"], r["plddt"] = wf.result()
            rec["warmup"].append(r)
            print(f"[warm postlock] {r['s_per_fold']:.4f} s/fold  aiclk={r['aiclk_median']}", flush=True)
            dump()

    # 3) Steady window (>= duration_s), overlapped host prep + CIF write
    try:
        t_steady_mono = time.monotonic()
        b = 0
        nxt = host.submit(prep, stage_paths(f"b{b}"))
        last = None
        while True:
            sdir = work / f"out_b{b}"

            def queue_next(idx=b + 1):
                return host.submit(prep, stage_paths(f"b{idx}"))

            r, wf = fold_wide(nxt, sdir, queue_next)
            nxt = r.pop("_next")
            if last is not None:
                lr, lwf = last
                lr["digests"], lr["plddt"] = lwf.result()
                rec["blocks"].append(lr)
                dump()
            elapsed = time.monotonic() - t_steady_mono
            print(
                f"[steady {b}] arm={a.arm} {r['s_per_fold']:.4f} s/fold  prep_w={r['prep_wait_s']:.3f}s  "
                f"aiclk={r['aiclk_median']}  psr={r['main_psr']}  mhz={r['cpu_mhz']}  "
                f"nvcsw={r['main_nvcsw']}  load={r['loadavg'][0]}  elapsed={elapsed:.1f}s",
                flush=True,
            )
            last = (r, wf)
            b += 1
            if elapsed >= a.duration_s:
                break
        nxt.result()
        if last is not None:
            lr, lwf = last
            lr["digests"], lr["plddt"] = lwf.result()
            rec["blocks"].append(lr)
            dump()
    finally:
        host.shutdown(wait=True)
        if lock_fh is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            lock_fh.close()

    # 4) Summary statistics (identical fields to cell1.py + host diagnostics)
    blks = rec["blocks"]
    n_folds = sum(x["folds"] for x in blks)
    steady_wall = blks[-1]["t1"] - blks[0]["t0"]
    spf = [x["s_per_fold"] for x in blks]
    spf_ov = [x["s_per_fold"] for x in blks[1:]] if len(blks) > 1 else spf
    mean_spf = steady_wall / n_folds
    blk_mean = statistics.mean(spf)
    blk_med = statistics.median(spf)
    blk_sd = statistics.stdev(spf) if len(spf) > 1 else 0.0
    cv_pct = 100.0 * blk_sd / blk_mean if blk_mean else 0.0
    clks = [x["aiclk_median"] for x in blks if x["aiclk_median"] is not None]
    loads = [x["loadavg"][0] for x in blks]
    mhzs = [x["cpu_mhz"] for x in blks if x["cpu_mhz"] is not None]
    warm_sets = {tuple(x["digests"]) for x in rec["warmup"]}
    steady_sets = {tuple(x["digests"]) for x in blks}

    rec["summary"] = {
        "n_blocks": len(blks),
        "n_folds": n_folds,
        "steady_wall_s": round(steady_wall, 3),
        "mean_s_per_fold": round(mean_spf, 4),
        "block_mean_s_per_fold": round(blk_mean, 4),
        "block_median_s_per_fold": round(blk_med, 4),
        "overlapped_median_s_per_fold": round(statistics.median(spf_ov), 4),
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
        "proc_cpu_s_per_fold": round(sum(x["proc_cpu_s"] for x in blks) / n_folds, 3),
        "prep_wait_b0_s": blks[0]["prep_wait_s"] if blks else None,
        "prep_wait_ov_mean_s": round(statistics.mean(x["prep_wait_s"] for x in blks[1:]), 4) if len(blks) > 1 else None,
        "main_nvcsw_per_block": round(statistics.mean(x["main_nvcsw"] for x in blks), 1) if blks else None,
        "cpu_mhz_median": round(statistics.median(mhzs), 1) if mhzs else None,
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
