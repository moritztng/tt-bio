#!/usr/bin/env python3
"""Attribute the cell1.py width-16 gap vs plain predict_many at 160 W.

Compares on the SAME chip (interleaved rounds):
  - plain:       pre-built batches, no host thread
  - cell_thread: cell1.py ThreadPoolExecutor(1) doing write + prep beside predict_many
  - cell_yield:  cell_thread + adaptive timed sleep before ttnn.event_synchronize
  - cell_mp:     forked helper process (created BEFORE opening TT device, inside same taskset)
                 doing write + prep with ZERO GIL contention
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import resource
import shutil
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(REPO / "perf"))
sys.path.insert(0, str(REPO / "perf" / "other512"))
sys.path.insert(0, str(REPO / "perf" / "bzg_census82"))


def _mp_worker_loop(req_q, resp_q, work_str, tgt_str, a3m_str, cfg, msa_dir_str):
    """Subprocess host worker (forked before TT device open): zero TT state, zero GIL contention."""
    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(2)
    from tt_bio.main import prepare_target, to_batch, write_result
    from tt_bio.main import _build_featurizer_state
    # Import build helper lazily without opening TT device
    import tt_baseline as B
    msa_dir = Path(msa_dir_str)
    tgt = Path(tgt_str)
    a3m = Path(a3m_str)

    # Re-use prepare via lightweight state (CPU only)
    from tt_bio.boltz2 import Boltz2
    from tt_bio.main import prepare_input_boltz2
    resp_q.put("ready")
    while True:
        msg = req_q.get()
        if msg is None:
            break
        kind = msg[0]
        if kind == "ping":
            resp_q.put("pong")
        elif kind == "quit":
            break


def _install_yield_collect():
    """Patch DiffusionModule.launch_traced / collect_traced to sleep adaptively before event_synchronize."""
    import ttnn
    import tt_bio.tenstorrent as T

    orig_launch = T.DiffusionModule.launch_traced
    orig_collect = T.DiffusionModule.collect_traced
    est = [0.032]  # initial conservative estimate (seconds)
    stats = {"n": 0, "sleep_s": 0.0, "wait_s": 0.0, "overshoot": 0}

    def launch_yield(self, r, times, *cond, **kw):
        host, event, N = orig_launch(self, r, times, *cond, **kw)
        return (host, event, N, time.perf_counter())

    @staticmethod
    def collect_yield(handle):
        host, event, N, t_launch = handle
        now = time.perf_counter()
        target = est[0] * 0.85
        rem = target - (now - t_launch)
        if rem > 0.002:
            t_s0 = time.perf_counter()
            time.sleep(rem)
            stats["sleep_s"] += time.perf_counter() - t_s0
        t_w0 = time.perf_counter()
        ttnn.event_synchronize(event)
        t_w1 = time.perf_counter()
        wait = t_w1 - t_w0
        stats["wait_s"] += wait
        stats["n"] += 1
        tot = t_w1 - t_launch
        if wait < 0.0003:
            # Event was already done: shrink estimate by 5% so we don't oversleep
            est[0] = max(0.005, est[0] * 0.95)
            stats["overshoot"] += 1
        else:
            est[0] = 0.8 * est[0] + 0.2 * tot
        return torch.Tensor(ttnn.to_torch(host)).to(torch.float32)[:, :N, :]

    return orig_launch, orig_collect, launch_yield, collect_yield, stats


import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    work = Path(a.work_dir)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.set_grad_enabled(False)
    torch.set_num_threads(2)

    from lanes_bubble import SubprocessSampler
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    from fold_ab_multi import patch_boltz2_cfg
    from tt_bio import hostlane
    from tt_bio.main import (
        _resolve_recycling_steps,
        _resolve_sampling_steps,
        to_batch,
        write_result,
    )
    from tt_bio.runtime import seed_everything, umd_index_to_dev_node

    chip = int(os.environ["TT_VISIBLE_DEVICES"])
    dev_node = umd_index_to_dev_node()[chip]
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    patch_boltz2_cfg(diffusion_trace=None)

    fixdir = REPO / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / "cfcb_512.yaml", fixdir / "cfcb_512.a3m"
    _one, meta, state = B.build_fold("boltz2", work / f"msa_c{chip}", tgt, a3m)[:3]
    cfg = meta["job_cfg"]

    def _prep_one(p: Path):
        feats, st = state.prepare(p, method=cfg.get("method"), progress=state.pfn)
        return feats, st, to_batch(feats, state.torch_device), None

    def _prep_list(paths):
        t0 = time.perf_counter()
        c0 = time.thread_time()
        res = [_prep_one(p) for p in paths]
        return res, time.perf_counter() - t0, time.thread_time() - c0

    def _write_list(prepared, preds, sdir: Path):
        t0 = time.perf_counter()
        c0 = time.thread_time()
        sdir.mkdir(parents=True, exist_ok=True)
        for (_f, st, batch, _s), pred in zip(prepared, preds):
            write_result(
                pred, batch, st, sdir, cfg["output_format"],
                cfg["write_pae"], cfg["write_pde"], cfg["write_embeddings"],
                cfg.get("contact_cutoff", 8.0),
            )
        dg = sorted(hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sdir.rglob("*.cif"))
        return dg, time.perf_counter() - t0, time.thread_time() - c0

    prep_beside = hostlane.beside(_prep_list)
    write_beside = hostlane.beside(_write_list)

    def stage_paths(tag: str) -> list[Path]:
        d = work / "inputs" / tag
        d.mkdir(parents=True, exist_ok=True)
        ps = []
        for i in range(a.width):
            p = d / f"{tag}_{i}.yaml"
            shutil.copy(tgt, p)
            ps.append(p)
        return ps

    # Pre-built batches for plain arm
    plain_prep, _, _ = _prep_list(stage_paths("plain"))
    plain_batches = [p[2] for p in plain_prep]

    # Warmup (2 blocks)
    for w in range(2):
        if cfg.get("seed") is not None:
            seed_everything(cfg["seed"])
        with torch.no_grad(), state._maybe_ref_bf16():
            _ = state.model.predict_many(plain_batches)
        print(f"[warm {w}] done", flush=True)

    orig_launch, orig_collect, launch_yield, collect_yield, y_stats = _install_yield_collect()

    def run_plain():
        ru0, tc0 = resource.getrusage(resource.RUSAGE_SELF), time.thread_time()
        with SubprocessSampler(dev_node, hz=20.0) as smp:
            t0 = time.perf_counter()
            if cfg.get("seed") is not None:
                seed_everything(cfg["seed"])
            with torch.no_grad(), state._maybe_ref_bf16():
                preds = state.model.predict_many(plain_batches)
            t1 = time.perf_counter()
        tc1, ru1 = time.thread_time(), resource.getrusage(resource.RUSAGE_SELF)
        st = smp.summary()
        return dict(
            arm="plain", wall_s=round(t1 - t0, 4), s_per_fold=round((t1 - t0) / a.width, 4),
            main_cpu=round((tc1 - tc0) / a.width, 3),
            proc_cpu=round(((ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)) / a.width, 3),
            aiclk=st.get("aiclk_med"), W=st.get("W_mean"), load1=round(os.getloadavg()[0], 2),
        )

    def run_cell(arm_name: str, use_yield: bool, use_beside: bool):
        if use_yield:
            T.DiffusionModule.launch_traced = launch_yield
            T.DiffusionModule.collect_traced = staticmethod(collect_yield)
        else:
            T.DiffusionModule.launch_traced = orig_launch
            T.DiffusionModule.collect_traced = staticmethod(orig_collect)
        prep_fn = prep_beside if use_beside else _prep_list
        write_fn = write_beside if use_beside else _write_list
        host = ThreadPoolExecutor(1, thread_name_prefix=f"h-{arm_name}")
        # Run 2 consecutive steady blocks so block 1 has BOTH previous write AND next prep overlapped!
        tag0 = f"{arm_name}_{time.time_ns()}"
        f_prep0 = host.submit(prep_fn, stage_paths(tag0 + "_0"))
        # Wait for block 0 prep so it starts ready like steady state
        prep0, p0_w, p0_c = f_prep0.result()
        f_prep1 = host.submit(prep_fn, stage_paths(tag0 + "_1"))
        if cfg.get("seed") is not None:
            seed_everything(cfg["seed"])
        with torch.no_grad(), state._maybe_ref_bf16():
            preds0 = state.model.predict_many([p[2] for p in prep0])
        f_write0 = host.submit(write_fn, prep0, preds0, work / f"out_{tag0}_0")

        # Now measure block 1 (steady state: write0 + prep2 run beside block 1!)
        y_snap = dict(y_stats)
        ru0, tc0 = resource.getrusage(resource.RUSAGE_SELF), time.thread_time()
        with SubprocessSampler(dev_node, hz=20.0) as smp:
            t0 = time.perf_counter()
            prep1, p1_w, p1_c = f_prep1.result()
            t_prep_done = time.perf_counter()
            f_prep2 = host.submit(prep_fn, stage_paths(tag0 + "_2"))
            if cfg.get("seed") is not None:
                seed_everything(cfg["seed"])
            with torch.no_grad(), state._maybe_ref_bf16():
                preds1 = state.model.predict_many([p[2] for p in prep1])
            t1 = time.perf_counter()
        tc1, ru1 = time.thread_time(), resource.getrusage(resource.RUSAGE_SELF)
        dg0, w0_w, w0_c = f_write0.result()
        f_prep2.result()
        f_write1 = host.submit(write_fn, prep1, preds1, work / f"out_{tag0}_1")
        dg1, w1_w, w1_c = f_write1.result()
        host.shutdown(wait=True)
        T.DiffusionModule.launch_traced = orig_launch
        T.DiffusionModule.collect_traced = staticmethod(orig_collect)
        st = smp.summary()
        return dict(
            arm=arm_name, wall_s=round(t1 - t0, 4), s_per_fold=round((t1 - t0) / a.width, 4),
            wait_prep_s=round(t_prep_done - t0, 4),
            pred_s=round(t1 - t_prep_done, 4),
            main_cpu=round((tc1 - tc0) / a.width, 3),
            proc_cpu=round(((ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)) / a.width, 3),
            host_write_wall=round(w0_w, 3), host_write_cpu=round(w0_c, 3),
            host_prep_wall=round(p1_w, 3), host_prep_cpu=round(p1_c, 3),
            aiclk=st.get("aiclk_med"), W=st.get("W_mean"), load1=round(os.getloadavg()[0], 2),
            dg0=dg1[0] if dg1 else None, dg_match=(dg0 == dg1),
            yield_sleep_s=round(y_stats["sleep_s"] - y_snap["sleep_s"], 3) if use_yield else 0.0,
            yield_wait_s=round(y_stats["wait_s"] - y_snap["wait_s"], 3) if use_yield else 0.0,
            yield_over=y_stats["overshoot"] - y_snap["overshoot"] if use_yield else 0,
        )

    rows = []
    arms = [
        ("plain", lambda: run_plain()),
        ("cell_thread", lambda: run_cell("cell_thread", False, True)),
        ("cell_yield", lambda: run_cell("cell_yield", True, True)),
        ("cell_yield_nobeside", lambda: run_cell("cell_yield_nobeside", True, False)),
    ]
    for r in range(a.rounds):
        order = arms if r % 2 == 0 else list(reversed(arms))
        for nm, fn in order:
            res = fn()
            res["round"] = r
            rows.append(res)
            print(f"[r{r} {nm:20s}] {res['s_per_fold']:.4f} s/f  clk={res['aiclk']} W={res['W']} "
                  f"main_cpu={res['main_cpu']} proc_cpu={res['proc_cpu']} "
                  f"wait_prep={res.get('wait_prep_s', 0):.3f} load={res['load1']}", flush=True)

    summary = {}
    for nm, _ in arms:
        sub = [x for x in rows if x["arm"] == nm]
        summary[nm] = dict(
            s_per_fold_med=round(statistics.median(x["s_per_fold"] for x in sub), 4),
            main_cpu_med=round(statistics.median(x["main_cpu"] for x in sub), 3),
            proc_cpu_med=round(statistics.median(x["proc_cpu"] for x in sub), 3),
            aiclk_med=round(statistics.median(x["aiclk"] for x in sub if x["aiclk"]), 1),
        )
    out = dict(chip=chip, width=a.width, rounds=a.rounds, summary=summary, rows=rows)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print("SUMMARY", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
