#!/usr/bin/env python3
"""Phase 1 GIL attribution + process-isolation screen for bzg-hostgil (width-16, 160 W).

Modes:
  --mode gil          : LD_PRELOAD=gilprof.so per-thread GIL hold/wait profile across
                        plain, cell_thread, cell_write_only, cell_prep_only,
                        cell_switch_only, cell_mp
  --mode abba         : bare interleaved ABBA (plain, cell_thread, cell_mp_n0, cell_mp_n10)
  --mode fastcif_abba : bare interleaved ABBA with census82's fast to_mmcif patched in-memory
                        (plain, cell_thread, cell_mp_n10) to measure remaining GIL gap on top
                        of fast to_mmcif.
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import gc
import hashlib
import json
import os
import resource
import shutil
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(REPO / "perf"))
sys.path.insert(0, str(REPO / "perf" / "other512"))


class GilProfiler:
    """Wrapper around LD_PRELOADed gilprof.so (no-op if not loaded)."""

    def __init__(self) -> None:
        self.lib = None
        try:
            lib = ctypes.CDLL(None)
            _ = lib.gilprof_begin_calibrate
            lib.gilprof_begin_calibrate.argtypes = [ctypes.c_int]
            lib.gilprof_calibrated.restype = ctypes.c_int
            lib.gilprof_dump_json.argtypes = [ctypes.c_char_p, ctypes.c_int]
            lib.gilprof_dump_json.restype = ctypes.c_int
            self.lib = lib
            self._calibrate()
        except AttributeError:
            self.lib = None

    def _calibrate(self) -> None:
        assert self.lib is not None
        started = threading.Event()
        done = threading.Event()

        def sentinel():
            tid = threading.get_native_id()
            self.lib.gilprof_begin_calibrate(tid)
            started.set()
            # Yield GIL so main reliably enters its pure-Python hold loop before sentinel
            # wakes into take_gil -> pthread_cond_timedwait (avoids CPython ctypes convoy).
            time.sleep(0.02)
            while not done.is_set() and not self.lib.gilprof_calibrated():
                time.sleep(0.005)

        t = threading.Thread(target=sentinel, name="gil-calib", daemon=True)
        t.start()
        started.wait(timeout=2.0)
        # Hold the GIL in pure Python (no ctypes calls) long enough for sentinel to hit cond_timedwait
        deadline = time.perf_counter() + 0.15
        acc = 0
        while time.perf_counter() < deadline:
            acc += 1
        done.set()
        t.join(timeout=2.0)
        if not self.lib.gilprof_calibrated():
            raise RuntimeError("gilprof.so failed to calibrate GIL mutex/condvar")

    def start(self) -> None:
        if self.lib is not None:
            self.lib.gilprof_start()

    def stop_and_read(self) -> list[dict]:
        if self.lib is None:
            return []
        self.lib.gilprof_stop()
        buf = ctypes.create_string_buffer(65536)
        self.lib.gilprof_dump_json(buf, len(buf))
        return json.loads(buf.value.decode("utf-8"))


def _install_fast_mmcif_from_ref(ref_write_py: Path) -> None:
    """Load census82's fast to_mmcif in-memory for stacked diagnostic pricing only."""
    import importlib.util
    import tt_bio.data.write as wmod
    import tt_bio.main as mmod

    spec = importlib.util.spec_from_file_location("_census82_write", ref_write_py)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    wmod.to_mmcif = mod.to_mmcif
    mmod.to_mmcif = mod.to_mmcif


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("gil", "abba", "fastcif_abba", "tune"), required=True)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--timing-lock", default="")
    ap.add_argument("--timing-lock-mode", choices=("ex", "sh"), default="sh")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fast-write-py", default="")
    a = ap.parse_args()

    work = Path(a.work_dir)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)

    import clocksample
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    from fold_ab_multi import patch_boltz2_cfg
    from tt_bio import hostlane
    from tt_bio.hostproc import Boltz2HostProcess
    from tt_bio.main import (
        _resolve_recycling_steps,
        _resolve_sampling_steps,
        to_batch,
        write_result,
    )
    from tt_bio.runtime import seed_everything

    if a.mode == "fastcif_abba":
        assert a.fast_write_py and Path(a.fast_write_py).exists(), f"missing {a.fast_write_py}"
        _install_fast_mmcif_from_ref(Path(a.fast_write_py))

    gil = GilProfiler() if a.mode == "gil" else None
    if a.mode == "gil":
        assert gil is not None and gil.lib is not None, "LD_PRELOAD=gilprof.so required for --mode gil"

    chip = os.environ["TT_VISIBLE_DEVICES"]
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    patch_boltz2_cfg(diffusion_trace=None)

    fixdir = REPO / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / "cfcb_512.yaml", fixdir / "cfcb_512.a3m"
    _one, meta, state = B.build_fold("boltz2", work / f"msa_c{chip}", tgt, a3m)[:3]
    cfg = meta["job_cfg"]
    arch = meta["hardware"]

    def stage_paths(tag: str) -> list[Path]:
        d = work / "inputs" / tag
        d.mkdir(parents=True, exist_ok=True)
        ps = []
        for i in range(a.width):
            p = d / f"{tag}_{i}.yaml"
            shutil.copy(tgt, p)
            ps.append(p)
        return ps

    def _prep_list(paths: list[Path]):
        t0, c0 = time.perf_counter(), time.thread_time()
        res = []
        for p in paths:
            feats, st = state.prepare(p, method=cfg.get("method"), progress=state.pfn)
            res.append((feats, st, to_batch(feats, state.torch_device), None))
        return res, time.perf_counter() - t0, time.thread_time() - c0

    def _write_list(prepared, preds, sdir: Path):
        t0, c0 = time.perf_counter(), time.thread_time()
        sdir.mkdir(parents=True, exist_ok=True)
        for (_f, st, batch, _s), pred in zip(prepared, preds):
            write_result(
                pred, batch, st, sdir, cfg["output_format"],
                cfg["write_pae"], cfg["write_pde"], cfg["write_embeddings"],
                cfg.get("contact_cutoff", 8.0),
            )
        dg = sorted(hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sdir.rglob("*.cif"))
        assert len(dg) == len(prepared)
        return dg, time.perf_counter() - t0, time.thread_time() - c0

    prep_beside = hostlane.beside(_prep_list)
    write_beside = hostlane.beside(_write_list)

    plain_prep, _, _ = _prep_list(stage_paths("plain_init"))
    plain_batches = [p[2] for p in plain_prep]

    # 2 warm blocks
    warm_preds = None
    for w in range(2):
        if cfg.get("seed") is not None:
            seed_everything(cfg["seed"])
        with torch.no_grad(), state._maybe_ref_bf16():
            warm_preds = state.model.predict_many(plain_batches)
        print(f"[warm {w}] done", flush=True)
    ref_digests, _, _ = _write_list(plain_prep, warm_preds, work / "ref_cifs")
    print(f"[ref] digests={ref_digests[0]}.. ({len(ref_digests)})", flush=True)

    # Start persistent host processes cleanly (for fastcif_abba, worker must also load fast write.py via sitecustomize?
    # Better: pass env BZG_FAST_WRITE_PY if set — or spawn hostproc directly!)
    mp_procs: dict[str, Boltz2HostProcess] = {}
    if a.mode in ("gil", "fastcif_abba"):
        mp_procs["mp_n10"] = Boltz2HostProcess(cfg, nice=10, torch_threads=1)
    elif a.mode == "abba":
        mp_procs["mp_n0"] = Boltz2HostProcess(cfg, nice=0, torch_threads=a.threads)
        mp_procs["mp_n10"] = Boltz2HostProcess(cfg, nice=10, torch_threads=a.threads)
    elif a.mode == "tune":
        mp_procs["mp_n10_t2"] = Boltz2HostProcess(cfg, nice=10, torch_threads=2)
        mp_procs["mp_n10_t1"] = Boltz2HostProcess(cfg, nice=10, torch_threads=1)
        mp_procs["mp_n19_t1"] = Boltz2HostProcess(cfg, nice=19, torch_threads=1)
        mp_procs["mp_idle_t1"] = Boltz2HostProcess(cfg, nice=19, torch_threads=1, sched_idle=True)

    def run_plain(switch_20us: bool = False):
        old_sw = sys.getswitchinterval()
        if switch_20us:
            sys.setswitchinterval(2e-5)
        try:
            ru0, tc0 = resource.getrusage(resource.RUSAGE_SELF), time.thread_time()
            with clocksample.during(period=0.5) as clk:
                if gil:
                    gil.start()
                t0 = time.perf_counter()
                if cfg.get("seed") is not None:
                    seed_everything(cfg["seed"])
                with torch.no_grad(), state._maybe_ref_bf16():
                    _ = state.model.predict_many(plain_batches)
                t1 = time.perf_counter()
                gil_rows = gil.stop_and_read() if gil else []
            tc1, ru1 = time.thread_time(), resource.getrusage(resource.RUSAGE_SELF)
        finally:
            if switch_20us:
                sys.setswitchinterval(old_sw)
        s = clk.summary()
        med = min((v["median"] for v in s.values()), default=None)
        return {
            "arm": "cell_switch_only" if switch_20us else "plain",
            "wall_s": round(t1 - t0, 4),
            "s_per_fold": round((t1 - t0) / a.width, 4),
            "main_cpu_s_per_fold": round((tc1 - tc0) / a.width, 3),
            "proc_cpu_s_per_fold": round(((ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)) / a.width, 3),
            "aiclk_median": med,
            "clock_artifact": med is None or clocksample.is_clock_artifact(med, arch),
            "load1": round(os.getloadavg()[0], 2),
            "digests_match": True,
            "gil": gil_rows,
        }

    def run_thread_arm(arm: str, do_write: bool, do_prep: bool):
        host = ThreadPoolExecutor(1, thread_name_prefix=f"bzg-{arm[:8]}")
        try:
            tag = f"{arm}_{time.time_ns()}"
            # Pre-stage block 1 inputs ready, submit block 0 write + block 2 prep beside block 1
            f_prep1 = host.submit(prep_beside, stage_paths(tag + "_1")) if do_prep else None
            prep1 = f_prep1.result()[0] if f_prep1 else plain_prep

            f_write0 = host.submit(write_beside, plain_prep, warm_preds, work / f"out_{tag}_0") if do_write else None
            f_prep2 = host.submit(prep_beside, stage_paths(tag + "_2")) if do_prep else None

            ru0, tc0 = resource.getrusage(resource.RUSAGE_SELF), time.thread_time()
            with clocksample.during(period=0.5) as clk:
                if gil:
                    gil.start()
                t0 = time.perf_counter()
                if cfg.get("seed") is not None:
                    seed_everything(cfg["seed"])
                with torch.no_grad(), state._maybe_ref_bf16():
                    preds1 = state.model.predict_many([p[2] for p in prep1])
                t1 = time.perf_counter()
                gil_rows = gil.stop_and_read() if gil else []
            tc1, ru1 = time.thread_time(), resource.getrusage(resource.RUSAGE_SELF)

            w_wall, w_cpu, dg = 0.0, 0.0, ref_digests
            if f_write0 is not None:
                dg, w_wall, w_cpu = f_write0.result()
            p_wall, p_cpu = 0.0, 0.0
            if f_prep2 is not None:
                _, p_wall, p_cpu = f_prep2.result()
            # Also verify preds1 CIF digest matches ref
            dg1, _, _ = _write_list(prep1, preds1, work / f"out_{tag}_1")
            s = clk.summary()
            med = min((v["median"] for v in s.values()), default=None)
            return {
                "arm": arm,
                "wall_s": round(t1 - t0, 4),
                "s_per_fold": round((t1 - t0) / a.width, 4),
                "main_cpu_s_per_fold": round((tc1 - tc0) / a.width, 3),
                "proc_cpu_s_per_fold": round(((ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)) / a.width, 3),
                "host_write_wall": round(w_wall, 3),
                "host_write_cpu": round(w_cpu, 3),
                "host_prep_wall": round(p_wall, 3),
                "host_prep_cpu": round(p_cpu, 3),
                "aiclk_median": med,
                "clock_artifact": med is None or clocksample.is_clock_artifact(med, arch),
                "load1": round(os.getloadavg()[0], 2),
                "digests_match": (dg == ref_digests) and (dg1 == ref_digests),
                "digest_0": dg1[0],
                "gil": gil_rows,
            }
        finally:
            host.shutdown(wait=True)

    def run_mp_arm(arm: str, proc: Boltz2HostProcess):
        tag = f"{arm}_{time.time_ns()}"
        # Prime block 0 in hostproc so it has metadata to write beside block 1, and block 1 ready to fold
        f_p0 = proc.submit_prep(stage_paths(tag + "_0"))
        b0_id, s0_idx, _b0, _, _ = proc.unpack_prep(f_p0.result())
        del _b0
        proc.release_slot(s0_idx)

        f_p1 = proc.submit_prep(stage_paths(tag + "_1"))
        p1_res = f_p1.result()

        # Now steady state: submit write(b0) + prep(b2) right as block 1 starts (exactly like cell1.py!)
        f_w0 = proc.submit_write(b0_id, warm_preds, work / f"out_{tag}_0")

        ru0, tc0 = resource.getrusage(resource.RUSAGE_SELF), time.thread_time()
        with clocksample.during(period=0.5) as clk:
            if gil:
                gil.start()
            t0 = time.perf_counter()
            b1_id, s1_idx, batches1, p1_w, p1_c = proc.unpack_prep(p1_res)
            t_unpack = time.perf_counter() - t0
            f_p2 = proc.submit_prep(stage_paths(tag + "_2"))
            if cfg.get("seed") is not None:
                seed_everything(cfg["seed"])
            with torch.no_grad(), state._maybe_ref_bf16():
                preds1 = state.model.predict_many(batches1)
            t_send0 = time.perf_counter()
            f_w1 = proc.submit_write(b1_id, preds1, work / f"out_{tag}_1")
            t_send = time.perf_counter() - t_send0
            t1 = time.perf_counter()
            gil_rows = gil.stop_and_read() if gil else []
        tc1, ru1 = time.thread_time(), resource.getrusage(resource.RUSAGE_SELF)

        del preds1, batches1
        proc.release_slot(s1_idx)

        dg0, _pl0, _m0, w0_w, w0_c = f_w0.result()
        dg1, _pl1, _m1, w1_w, w1_c = f_w1.result()
        b2_id, s2_idx, _b2, p2_w, p2_c = proc.unpack_prep(f_p2.result())
        del _b2
        proc.release_slot(s2_idx)
        proc.drop_block(b2_id)

        s = clk.summary()
        med = min((v["median"] for v in s.values()), default=None)
        return {
            "arm": arm,
            "wall_s": round(t1 - t0, 4),
            "s_per_fold": round((t1 - t0) / a.width, 4),
            "ipc_unpack_ms": round(t_unpack * 1000, 2),
            "ipc_send_write_ms": round(t_send * 1000, 2),
            "main_cpu_s_per_fold": round((tc1 - tc0) / a.width, 3),
            "proc_cpu_s_per_fold": round(((ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)) / a.width, 3),
            "host_write_wall": round(w0_w, 3),
            "host_write_cpu": round(w0_c, 3),
            "host_prep_wall": round(p2_w, 3),
            "host_prep_cpu": round(p2_c, 3),
            "aiclk_median": med,
            "clock_artifact": med is None or clocksample.is_clock_artifact(med, arch),
            "load1": round(os.getloadavg()[0], 2),
            "digests_match": (dg0 == ref_digests) and (dg1 == ref_digests),
            "digest_0": dg1[0],
            "gil": gil_rows,
        }

    if a.mode == "gil":
        arm_seq = ["plain", "cell_thread", "cell_write_only", "cell_prep_only", "cell_switch_only", "cell_mp_n10"]
    elif a.mode == "abba":
        arm_seq = ["plain", "cell_thread", "cell_mp_n0", "cell_mp_n10"]
    elif a.mode == "tune":
        arm_seq = ["plain", "cell_thread", "cell_mp_n10_t2", "cell_mp_n10_t1", "cell_mp_n19_t1", "cell_mp_idle_t1"]
    else:
        arm_seq = ["plain", "cell_thread", "cell_mp_n10"]

    rows: list[dict] = []
    rec: dict = {
        "mode": a.mode,
        "chip": chip,
        "width": a.width,
        "rounds": a.rounds,
        "ref_digest_0": ref_digests[0],
        "rows": rows,
    }

    def dump():
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=2) + "\n")
        os.replace(tmp, out_path)

    def _run_arm(arm: str) -> dict:
        if arm == "plain":
            return run_plain(False)
        if arm == "cell_switch_only":
            return run_plain(True)
        if arm == "cell_thread":
            return run_thread_arm("cell_thread", True, True)
        if arm == "cell_write_only":
            return run_thread_arm("cell_write_only", True, False)
        if arm == "cell_prep_only":
            return run_thread_arm("cell_prep_only", False, True)
        if arm.startswith("cell_mp_"):
            key = arm[len("cell_"):]
            return run_mp_arm(arm, mp_procs[key])
        raise ValueError(arm)

    try:
        for r in range(a.rounds):
            order = arm_seq if (r % 2 == 0) else list(reversed(arm_seq))
            lock_fh = None
            try:
                if a.timing_lock:
                    t_lk = time.perf_counter()
                    lock_fh = open(a.timing_lock, "a+")
                    op = fcntl.LOCK_SH if a.timing_lock_mode == "sh" else fcntl.LOCK_EX
                    fcntl.flock(lock_fh.fileno(), op)
                    w_lk = time.perf_counter() - t_lk
                    print(f"[r{r} lock] acquired {a.timing_lock} ({a.timing_lock_mode}) after {w_lk:.2f}s", flush=True)
                    if w_lk > 5.0:
                        if cfg.get("seed") is not None:
                            seed_everything(cfg["seed"])
                        with torch.no_grad(), state._maybe_ref_bf16():
                            _ = state.model.predict_many(plain_batches)
                for arm in order:
                    res = _run_arm(arm)
                    res["round"] = r
                    rows.append(res)
                    print(
                        f"[r{r} {arm:17s}] {res['s_per_fold']:.4f} s/f  wall={res['wall_s']:.3f}s  "
                        f"aiclk={res['aiclk_median']}  main_cpu={res['main_cpu_s_per_fold']:.3f}  "
                        f"match={res['digests_match']}  load={res['load1']}",
                        flush=True,
                    )
                    if res.get("gil"):
                        for g in res["gil"]:
                            if g["hold_s"] >= 0.01 or g["wait_s"] >= 0.01:
                                print(
                                    f"    GIL tid={g['tid']} ({g['name']}) acq={g['acquires']} cont={g['contended']} "
                                    f"handoff={g['handoffs_in']} hold={g['hold_s']:.3f}s wait={g['wait_s']:.3f}s "
                                    f"cond={g['cond_wait_s']:.3f}s max_w={g['max_wait_ms']:.2f}ms hist={g['hist_wait']}",
                                    flush=True,
                                )
                    dump()
            finally:
                if lock_fh is not None:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                    lock_fh.close()
    finally:
        for p in mp_procs.values():
            p.shutdown(wait=True)

    # Summarize by arm
    summary: dict[str, dict] = {}
    for arm in arm_seq:
        ar = [x for x in rows if x["arm"] == arm]
        spfs = [x["s_per_fold"] for x in ar]
        clks = [x["aiclk_median"] for x in ar if x["aiclk_median"] is not None]
        summary[arm] = {
            "n": len(ar),
            "s_per_fold_med": round(statistics.median(spfs), 4),
            "s_per_fold_vals": spfs,
            "aiclk_med": round(statistics.median(clks), 1) if clks else None,
            "all_digests_match": all(x["digests_match"] for x in ar),
        }
    rec["summary"] = summary
    dump()
    print("SUMMARY", json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
