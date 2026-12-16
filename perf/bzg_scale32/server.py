#!/usr/bin/env python3
"""N-chip Boltz-2 server on one Galaxy host: one resident process per chip, one shared work queue.

    server.py --chips 0,1,2,3 --mode capped --folds-per-chip 12 --block 4 --out run.json

The parent stages `folds-per-chip x N` copies of the fixture into a shared queue directory and
starts one worker per chip (TT_VISIBLE_DEVICES=<chip>). Each worker opens its chip, loads the model
once, runs --warmup private folds, then waits at a barrier so every chip enters the steady window
together. After the barrier each worker claims up to --block targets at a time (atomic rename out of
the queue) and folds them through `_WorkerState.predict_many`, which for Boltz-2 streams the host
stages (featurise + embed fold i+1, write fold i-1) beside the chip's fold i.

--width B > 1 is serving width with cross-fold batching (B2, `Boltz2.predict_many`): each worker claims
B targets, runs their trunks and confidence one by one and their 200 diffusion steps as one batch, while
one host thread featurises block k+1 and writes block k-1's files beside the chip. A block's wall runs
from the end of the previous block (including any wait on its host prep) to the end of its fold.

Modes (host CPU recipe):
    default  torch/OMP threads left at their defaults, no affinity (what every row did before 12:25Z)
    capped   OMP/MKL/torch threads = --threads, each worker pinned with taskset to one physical
             core and its SMT sibling (core c and c+--smt-offset), cores handed out CCD-first so
             the first 8 chips each own an L3 (cores 0,4,8,...; then 1,5,9,...)

Full-box runs (--duration-s): the queue is staged deep enough for the window and the parent touches
`stop` at t_go + duration; workers finish their block and exit, so folds/h is folds over a fixed steady
window. Dead chips do not sink the run: chips whose ARC heartbeat is dead are skipped before launch,
a worker that dies or is not ready by --ready-timeout is dropped at the barrier, and one that dies or
stalls (no block for --stall-s) after it is killed (SIGINT, then SIGKILL) and its claimed targets go
back to the queue. Every --sample-s the parent records loadavg, MemAvailable and per worker RSS,
process CPU and main-thread CPU from /proc, so host saturation is visible next to the fold walls.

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
        tmp = log.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        os.replace(tmp, log)                   # the parent reads it while we run

    dump()                                     # pid on disk before the slow model load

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

    if a.width > 1:
        from concurrent.futures import ThreadPoolExecutor
        from tt_bio import hostlane
        from tt_bio.main import write_result
        from tt_bio.runtime import seed_everything

        host = ThreadPoolExecutor(1, thread_name_prefix="bzg-host")
        prep = hostlane.beside(lambda paths: [state._prefetch_boltz2(p, cfg, embed=False) for p in paths])

        def write(prepared, preds, sdir):
            sdir.mkdir(parents=True, exist_ok=True)
            pl = []
            for (_f, st, batch, _s), pred in zip(prepared, preds):
                m, _best = write_result(pred, batch, st, sdir, cfg["output_format"], cfg["write_pae"],
                                        cfg["write_pde"], cfg["write_embeddings"], cfg.get("contact_cutoff", 8.0))
                pl.append(round(float(m["plddt"]), 6))
            dg = sorted(hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sdir.rglob("*.cif"))
            assert len(dg) == len(prepared), f"{len(dg)} CIFs for {len(prepared)} targets"
            return dg, pl
        write = hostlane.beside(write)

        def fold_wide(prep_fut, sdir, then):
            """Fold one block of --width targets; `then()` queues the next block's host prep once this
            block's inputs are in hand. Returns (record, future of this block's write)."""
            ru0, tc0 = resource.getrusage(resource.RUSAGE_SELF), time.thread_time()
            with clocksample.during(period=1.0) as clk:
                t0 = time.time()
                prepared = prep_fut.result()
                nxt = then()
                if cfg.get("seed") is not None:
                    seed_everything(cfg["seed"])
                with torch.no_grad(), state._maybe_ref_bf16():
                    preds = state.model.predict_many([p[2] for p in prepared])
                t1 = time.time()
            tc1, ru1 = time.thread_time(), resource.getrusage(resource.RUSAGE_SELF)
            s = clk.summary()
            med = min((v["median"] for v in s.values()), default=None)
            n = len(prepared)
            return {"folds": n, "width": n, "t0": t0, "t1": t1, "wall_s": round(t1 - t0, 3),
                    "s_per_fold": round((t1 - t0) / n, 4),
                    "main_cpu_s": round(tc1 - tc0, 3),
                    "proc_cpu_s": round((ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime), 3),
                    "aiclk": s, "aiclk_median": med,
                    "clock_artifact": med is None or clocksample.is_clock_artifact(med, arch),
                    "loadavg": os.getloadavg(), "_next": nxt}, host.submit(write, prepared, preds, sdir)

        def settle_wide(r, wf, got):
            r["digests"], r["plddt"] = wf.result()
            settle(r, got)

    priv = run / f"priv_c{chip}"
    priv.mkdir(exist_ok=True)
    for w in range(a.warmup):
        if a.width == 1:
            p = priv / f"warm{w}.yaml"
            shutil.copy(tgt, p)
            r = fold_block([p], run / f"out_c{chip}" / f"warm{w}")
        else:
            ps = [priv / f"warm{w}_{i}.yaml" for i in range(a.width)]
            for p in ps:
                shutil.copy(tgt, p)
            r, wf = fold_wide(host.submit(prep, ps), run / f"out_c{chip}" / f"warm{w}", lambda: None)
            r.pop("_next")
            r["digests"], r["plddt"] = wf.result()
        rec["warmup"].append(r)
        dump()
    (run / f"ready_{chip}").touch()
    while not (run / "go").exists():
        time.sleep(0.1)

    q, mine, done = run / "queue", run / f"claimed_c{chip}", run / f"done_c{chip}"
    mine.mkdir(exist_ok=True)
    done.mkdir(exist_ok=True)

    def claim(n):
        got = []
        if (run / "stop").exists():
            return got
        for f in sorted(q.glob("*.yaml")):
            try:
                os.rename(f, mine / f.name)
            except FileNotFoundError:
                continue
            got.append(mine / f.name)
            if len(got) == n:
                break
        return got

    def settle(r, got):
        r["targets"] = [g.name for g in got]
        for g in got:
            os.rename(g, done / g.name)
        rec["blocks"].append(r)
        dump()

    b = 0
    if a.width == 1:
        while got := claim(a.block):
            r = fold_block(got, run / f"out_c{chip}" / f"b{b}")
            settle(r, got)
            b += 1
    else:
        # while block k folds, the host thread preps block k+1 (queued first: it gates the next fold),
        # then writes block k; that write is settled into the record one block later.
        got = claim(a.width)
        nxt = host.submit(prep, got) if got else None
        last = None
        while got:
            sdir = run / f"out_c{chip}" / f"b{b}"
            following = claim(a.width)
            r, wf = fold_wide(nxt, sdir, lambda: host.submit(prep, following) if following else None)
            nxt = r.pop("_next")
            if last:
                settle_wide(*last)
            last = (r, wf, got)
            got = following
            if got and (run / "stop").exists():      # claimed before the stop: hand it back unfolded
                nxt.result()
                for g in got:
                    os.rename(g, q / g.name)
                got = []
            b += 1
        if last:
            settle_wide(*last)
        host.shutdown(wait=True)
    rec["done"] = time.time()
    rec["maxrss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    dump()
    return 0


# ---------------------------------------------------------------------------------------- parent
TCK = os.sysconf("SC_CLK_TCK")


def proc_sample(pid):
    """(RSS MB, process CPU s, main-thread CPU s) of a live pid from /proc, else None."""
    try:
        st = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        mt = Path(f"/proc/{pid}/task/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        rss = next(int(l.split()[1]) for l in open(f"/proc/{pid}/status") if l.startswith("VmRSS:"))
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    # fields after "comm)" start at stat field 3, so utime (14) and stime (15) sit at 11 and 12
    return (round(rss / 1024, 1), (int(st[11]) + int(st[12])) / TCK, (int(mt[11]) + int(mt[12])) / TCK)


def meminfo():
    m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
    return {"mem_total_gb": round(m["MemTotal"] / 2**20, 1), "mem_avail_gb": round(m["MemAvailable"] / 2**20, 1)}


def rates(samples, c, lo, hi):
    """Median (process CPUs, main-thread core fraction) of worker c between consecutive samples in [lo, hi]."""
    pts = [(r["t"], r["w"][c]) for r in samples if lo <= r["t"] <= hi and c in r["w"]]
    pc, mc = [], []
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t1 - t0 > 0.5:
            pc.append((v1[1] - v0[1]) / (t1 - t0))
            mc.append((v1[2] - v0[2]) / (t1 - t0))
    return (round(statistics.median(pc), 3) if pc else None, round(statistics.median(mc), 3) if mc else None)


def parent(a) -> int:
    req = [c.strip() for c in a.chips.split(",") if c.strip()]
    run = Path(a.run_dir or f"/tmp/bzg-scale32-{int(time.time())}")
    if run.exists():
        shutil.rmtree(run)
    (run / "queue").mkdir(parents=True)
    out = {"doc": __doc__.split("\n")[0], "chips_requested": req, "mode": a.mode, "threads": a.threads,
           "target": a.target, "block": a.block, "duration_s": a.duration_s,
           "commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                                    text=True).stdout.strip(),
           "host": os.uname().nodename, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "run_dir": str(run)}

    # 1. skip chips whose ARC is dead (sysfs only, opens no device)
    sys.path.insert(0, str(REPO))
    from tt_bio.runtime import dead_heartbeats
    dead = dead_heartbeats([int(c) for c in req]) if a.skip_dead else {}
    chips = [c for c in req if int(c) not in dead]
    out["skipped_dead"] = {str(k): v for k, v in dead.items()}
    out["chips"] = chips
    if not chips:
        out["error"] = "every requested chip reads a dead ARC heartbeat"
        Path(a.out).write_text(json.dumps(out, indent=1))
        return 2

    per_chip_q = a.folds_per_chip
    if a.duration_s:            # deep enough that no chip drains the queue inside the window
        per_chip_q = int(a.duration_s / a.min_fold_s) + 2 * a.block
    fix = REPO / "perf" / "size512" / "fixtures" / f"{a.target}_512.yaml"
    for k in range(per_chip_q * len(chips)):
        shutil.copy(fix, run / "queue" / f"fold_{k:05d}.yaml")

    procs, status = {}, {}
    for i, chip in enumerate(chips):
        env = dict(os.environ, TT_VISIBLE_DEVICES=chip)
        cmd = [sys.executable, __file__, "--worker", "--run-dir", str(run), "--target", a.target,
               "--block", str(a.block), "--width", str(a.width), "--warmup", str(a.warmup)]
        if a.mode == "capped":
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env[k] = str(a.threads)
            core = int(chip) if a.cores == "chip" else ccd_core(i)
            cmd = ["taskset", "-c", f"{core},{core + a.smt_offset}"] + cmd + ["--threads", str(a.threads)]
        else:
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env.pop(k, None)
        if a.chip_locks:
            cmd = ["flock", "-w", str(a.lock_wait), f"/tmp/bzg-chip-{chip}.lock"] + cmd
        lf = open(run / f"w{chip}.log", "w")
        procs[chip] = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=str(REPO),
                                       start_new_session=True)
        status[chip] = "starting"

    samples, last_sample = [], [0.0]

    def wpid(c):
        try:
            return json.loads((run / f"w{c}.json").read_text())["pid"]
        except (OSError, ValueError, KeyError):
            return None

    def sample(phase, force=False):
        now = time.time()
        if not force and now - last_sample[0] < a.sample_s:
            return
        last_sample[0] = now
        row = {"t": round(now, 2), "phase": phase, "loadavg": os.getloadavg(), **meminfo(), "w": {}}
        for c in chips:
            pid = wpid(c) if procs[c].poll() is None else None
            v = proc_sample(pid) if pid else None
            if v:
                row["w"][c] = v
        samples.append(row)

    def kill(c, why):
        """SIGINT the worker's session (a clean ttnn close), SIGKILL after 30 s if it is wedged."""
        status[c] = why
        p = procs[c]
        for sig, grace in ((2, 30), (9, 10)):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                break
            try:
                p.wait(grace)
                break
            except subprocess.TimeoutExpired:
                continue

    def requeue(c):
        """A dropped chip's claimed-but-unfinished targets go back to the queue for the others."""
        n = 0
        for f in (run / f"claimed_c{c}").glob("*.yaml"):
            os.rename(f, run / "queue" / f.name)
            n += 1
        return n

    # 2. barrier: drop a worker that dies or is not ready in time, go with the rest
    t_launch = time.time()
    while True:
        for c in chips:
            if status[c] == "starting":
                if (run / f"ready_{c}").exists():
                    status[c] = "ready"
                elif procs[c].poll() is not None:
                    status[c] = f"died before the barrier rc={procs[c].returncode}"
        pending = [c for c in chips if status[c] == "starting"]
        if not pending:
            break
        if time.time() - t_launch > a.ready_timeout:
            for c in pending:
                kill(c, f"not ready after {a.ready_timeout} s, killed")
            break
        sample("startup")
        time.sleep(0.5)
    live = [c for c in chips if status[c] == "ready"]
    out["t_ready"] = time.time()
    out["dropped_at_barrier"] = {c: status[c] for c in chips if c not in live}
    if not live:
        out["error"] = "no worker reached the barrier"
        out["host_samples"] = samples
        Path(a.out).write_text(json.dumps(out, indent=1))
        return 2

    # 3. steady window
    out["t_go"] = t_go = time.time()
    out["loadavg_go"] = os.getloadavg()
    (run / "go").touch()
    sample("go", force=True)
    t_stop = t_go + a.duration_s if a.duration_s else None
    requeued = {}
    while any(procs[c].poll() is None for c in live):
        now = time.time()
        if t_stop and now >= t_stop and not (run / "stop").exists():
            (run / "stop").touch()
            out["t_stop"] = now
            sample("stop", force=True)
        for c in live:
            if status[c] != "ready":
                continue
            p = procs[c]
            if p.poll() is not None:
                if p.returncode != 0:
                    status[c] = f"died rc={p.returncode}"
                    requeued[c] = requeue(c)
                continue
            last = max(t_go, (run / f"w{c}.json").stat().st_mtime)
            if now - last > a.stall_s:
                kill(c, f"stalled: no block for {a.stall_s} s, killed")
                requeued[c] = requeue(c)
        sample("steady" if not (run / "stop").exists() else "drain")
        time.sleep(1.0)
    out["t_end"] = time.time()
    for c in live:
        if status[c] == "ready":
            status[c] = "ok"
    out["status"] = status
    out["requeued"] = requeued
    out["rcs"] = {c: procs[c].returncode for c in chips}
    out["host_samples"] = samples

    # 4. tabulate over [t_go, window end]; a block that straddles the end counts pro rata
    workers = {}
    for c in chips:
        try:
            workers[c] = json.loads((run / f"w{c}.json").read_text())
        except (OSError, ValueError):
            workers[c] = {"blocks": [], "warmup": []}
    out["workers"] = workers
    ok = [c for c in live if status[c] == "ok"]
    if t_stop:
        t_win = t_stop
    else:
        t_win = min((max((b["t1"] for b in workers[c]["blocks"]), default=t_go) for c in ok or live),
                    default=t_go)

    def in_window(bs, end):
        return sum(b["folds"] * max(0.0, min(b["t1"], end) - max(b["t0"], t_go)) / (b["t1"] - b["t0"])
                   for b in bs)

    per_chip = {}
    for c in live:
        bs = workers[c]["blocks"]
        f = sum(b["folds"] for b in bs)
        # a chip dropped mid-window is rated over the span it was alive, and adds only what it folded
        end = t_win if status[c] == "ok" else min(t_win, max((b["t1"] for b in bs), default=t_go))
        fw = in_window(bs, end)
        meds = [b["aiclk_median"] for b in bs if b["aiclk_median"]]
        pc, mc = rates(samples, c, t_go, t_win)
        per_chip[c] = {
            "status": status[c], "folds": f, "folds_in_window": round(fw, 2),
            "folds_per_hour": round(3600 * fw / (end - t_go), 1) if end > t_go else None,
            "s_per_fold": round(sum(b["wall_s"] for b in bs) / f, 3) if f else None,
            "main_cpu_per_fold": round(sum(b["main_cpu_s"] for b in bs) / f, 3) if f else None,
            "proc_cpu_per_fold": round(sum(b["proc_cpu_s"] for b in bs) / f, 3) if f else None,
            "main_thread_core_frac": mc, "process_cpus": pc,
            "rss_mb_max": max((r["w"][c][0] for r in samples if c in r["w"]), default=None),
            "aiclk_block_median_min": min(meds, default=None),
            "aiclk_block_median_med": statistics.median(meds) if meds else None,
            "clock_artifact_blocks": sum(b["clock_artifact"] for b in bs),
            "warm1_s": workers[c]["warmup"][-1]["wall_s"] if workers[c]["warmup"] else None,
            "digests": sorted({d for b in bs for d in b["digests"]}),
        }
    blocks = [b for c in live for b in workers[c]["blocks"]]
    tot = sum(b["folds"] for b in blocks)
    vals = [v["s_per_fold"] for c, v in per_chip.items() if v["s_per_fold"] and v["status"] == "ok"]
    win = [r for r in samples if t_go <= r["t"] <= t_win]
    la = [r["loadavg"][0] for r in win]
    rss_tot = [sum(v[0] for v in r["w"].values()) for r in win]
    pcs = [v["process_cpus"] for v in per_chip.values() if v["process_cpus"] is not None]
    mcs = [v["main_thread_core_frac"] for v in per_chip.values() if v["main_thread_core_frac"] is not None]
    digest_sets = {tuple(v["digests"]) for v in per_chip.values() if v["status"] == "ok" and v["folds"]}
    out["summary"] = {
        "n_requested": len(req), "n_skipped_dead": len(dead), "n_launched": len(chips),
        "n_live_at_go": len(live), "n_ok": len(ok), "mode": a.mode, "threads": a.threads,
        "window_s": round(t_win - t_go, 1), "folds": tot,
        "folds_in_window": round(sum(v["folds_in_window"] for v in per_chip.values()), 2),
        "folds_per_hour_server": round(3600 * sum(v["folds_in_window"] for v in per_chip.values())
                                       / (t_win - t_go), 1) if t_win > t_go else None,
        "s_per_fold_chip_mean": round(statistics.mean(vals), 3) if vals else None,
        "s_per_fold_chip_min": min(vals, default=None), "s_per_fold_chip_max": max(vals, default=None),
        "s_per_fold_chip_cv": round(statistics.pstdev(vals) / statistics.mean(vals), 4) if len(vals) > 1 else None,
        "main_cpu_per_fold": round(sum(b["main_cpu_s"] for b in blocks) / tot, 3) if tot else None,
        "proc_cpu_per_fold": round(sum(b["proc_cpu_s"] for b in blocks) / tot, 3) if tot else None,
        "main_thread_core_frac_median": round(statistics.median(mcs), 3) if mcs else None,
        "main_thread_core_frac_max": max(mcs, default=None),
        "process_cpus_median_per_chip": round(statistics.median(pcs), 3) if pcs else None,
        "process_cpus_all_workers": round(sum(pcs), 1) if pcs else None,
        "loadavg_window": [min(la), statistics.median(la), max(la)] if la else None,
        "mem_avail_gb_min": min((r["mem_avail_gb"] for r in win), default=None),
        "rss_gb_all_workers_max": round(max(rss_tot) / 1024, 1) if rss_tot else None,
        "aiclk_block_median_min": min((v["aiclk_block_median_min"] for v in per_chip.values()
                                       if v["aiclk_block_median_min"]), default=None),
        "clock_artifact_blocks": sum(b["clock_artifact"] for b in blocks),
        "digests": sorted({d for b in blocks for d in b["digests"]}),
        "digest_sets_equal_across_chips": len(digest_sets) <= 1,
        "dropped": {c: s for c, s in status.items() if s != "ok"},
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))
    return 0 if ok else 1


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
    ap.add_argument("--width", type=int, default=1,
                    help="Boltz-2 cross-fold batch width; >1 folds blocks of this many through predict_many")
    ap.add_argument("--warmup", type=int, default=2, help="private blocks (folds at --width 1) before the barrier")
    ap.add_argument("--duration-s", type=float, default=0,
                    help="steady window length; 0 = fold --folds-per-chip each and stop when the queue drains")
    ap.add_argument("--min-fold-s", type=float, default=6.0, help="queue depth for --duration-s")
    ap.add_argument("--cores", choices=("chip", "ccd"), default="chip",
                    help="capped: core = UMD chip id (the .33 recipe k,k+32) or CCD-first by launch slot")
    ap.add_argument("--no-skip-dead", dest="skip_dead", action="store_false")
    ap.add_argument("--no-chip-locks", dest="chip_locks", action="store_false",
                    help="do not hold flock /tmp/bzg-chip-<n>.lock per worker")
    ap.add_argument("--lock-wait", type=int, default=600)
    ap.add_argument("--ready-timeout", type=float, default=1800)
    ap.add_argument("--stall-s", type=float, default=600)
    ap.add_argument("--sample-s", type=float, default=10)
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
