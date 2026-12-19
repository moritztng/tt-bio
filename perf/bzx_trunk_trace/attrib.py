#!/usr/bin/env python3
"""Phase-1 attribution for bzx-trunk-trace (L1a, L1b, L5) on cdk2x2_512."""
import hashlib, json, os, sys, time
from pathlib import Path

TREE = Path("/home/ttuser/.coworker/wt/bzx-trunk-trace")
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(TREE / "perf"))
sys.path.insert(0, str(TREE / "perf" / "other512"))

import torch
import ttnn
import tt_bio.tenstorrent as T
import tt_bio.boltz2 as B2
import tt_baseline as B
import clocksample
from tt_bio.main import _resolve_sampling_steps, _resolve_recycling_steps
from fold_ab_multi import patch_boltz2_cfg

def dram_mb(dev):
    mv = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
    return {
        "banks": int(mv.num_banks),
        "alloc_per_bank_mb": round(mv.total_bytes_allocated_per_bank / (1 << 20), 1),
        "free_per_bank_mb": round(mv.total_bytes_free_per_bank / (1 << 20), 1),
        "largest_free_per_bank_mb": round(mv.largest_contiguous_bytes_free_per_bank / (1 << 20), 1),
        "total_alloc_mb": round(mv.total_bytes_allocated_per_bank * mv.num_banks / (1 << 20), 1),
        "total_free_mb": round(mv.total_bytes_free_per_bank * mv.num_banks / (1 << 20), 1),
    }

def main():
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    patch_boltz2_cfg(diffusion_trace=True)

    fixdir = TREE / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / "cdk2x2_512.yaml", fixdir / "cdk2x2_512.a3m"
    msa_dir = TREE / ".msa_xmodel_boltz2_512"
    one_fold, meta, state = B.build_fold("boltz2", msa_dir, tgt, a3m, fast=False, trace=True)[:3]
    dev = T.get_device()
    struct_dir = Path(meta["struct_dir"])

    def cif_sha():
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
                for p in sorted(struct_dir.glob("*.cif"))}

    # Cold fold
    t0 = time.perf_counter()
    cold_s, _ = one_fold()
    print(f"[cold] {cold_s:.3f}s cif={cif_sha()} dram_after={dram_mb(dev)}", flush=True)

    # 2 warm plain folds
    for i in range(2):
        tc0, tp0 = time.thread_time(), time.process_time()
        with clocksample.during(period=0.5) as clk:
            fs, _ = one_fold()
        mc, pc = time.thread_time() - tc0, time.process_time() - tp0
        cs = clk.summary().get(0) or {}
        print(f"[warm{i}] wall={fs:.3f}s main_cpu={mc:.3f}s proc_cpu={pc:.3f}s "
              f"aiclk={cs.get('median')}/{cs.get('min')} load={open('/proc/loadavg').read().split()[0]} "
              f"cif={cif_sha()}", flush=True)

    # Measure L1b + L5 pure replay floor + host piece breakdown on fold 3
    dm = state.model.structure_module.score_model
    trunk = state.model._tt_trunk_module()
    conf_pf = state.model.confidence_module.pairformer_stack

    # Wrap DiffusionModule methods to time L1b and capture pure-replay floor
    orig_pop = dm._populate_diffusion_cache
    orig_prime = dm._prime_memos
    orig_cap = dm._capture_diff_trace
    orig_rel = dm._release_trace
    orig_exec = dm._execute_traced
    orig_fwd_tr = dm.forward_traced
    orig_trunk_fwd = trunk.forward
    orig_sample = state.model.structure_module.sample
    orig_conf_fwd = state.model.confidence_module.forward

    timings = {}
    step_stats = {"d2h": 0.0, "h2d_r": 0.0, "h2d_t": 0.0, "host_tt_r": 0.0, "host_tt_t": 0.0,
                  "exec_call": 0.0, "during": 0.0, "pad": 0.0, "n": 0}
    pure_replay_info = {}

    def w_trunk(*a, **kw):
        ttnn.synchronize_device(dev)
        t0, c0 = time.perf_counter(), time.thread_time()
        out = orig_trunk_fwd(*a, **kw)
        ttnn.synchronize_device(dev)
        timings["trunk_wall"] = time.perf_counter() - t0
        timings["trunk_cpu"] = time.thread_time() - c0
        timings["dram_after_trunk"] = dram_mb(dev)
        return out

    def w_conf(*a, **kw):
        ttnn.synchronize_device(dev)
        t0, c0 = time.perf_counter(), time.thread_time()
        out = orig_conf_fwd(*a, **kw)
        ttnn.synchronize_device(dev)
        timings["conf_wall"] = time.perf_counter() - t0
        timings["conf_cpu"] = time.thread_time() - c0
        return out

    def w_cap(r_padded, times, large_seq_len, B_, N_padded, capture=True):
        t0 = time.perf_counter()
        # replicate _capture_diff_trace timing around prime + sync + capture_trace
        orig_ct = T.capture_trace
        ct_time = [0.0]
        def w_ct(d, fn):
            s0 = time.perf_counter()
            res = orig_ct(d, fn)
            ct_time[0] += time.perf_counter() - s0
            return res
        T.capture_trace = w_ct
        try:
            res = orig_cap(r_padded, times, large_seq_len, B_, N_padded, capture=capture)
        finally:
            T.capture_trace = orig_ct
        timings["diff_cap_total"] = time.perf_counter() - t0
        timings["diff_cap_trace_only"] = ct_time[0]
        timings["dram_after_diff_cap"] = dram_mb(dev)
        return res

    def w_prime(large_seq_len):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        res = orig_prime(large_seq_len)
        ttnn.synchronize_device(dev)
        timings["diff_prime_memos"] = time.perf_counter() - t0
        return res

    def w_pop(*a, **kw):
        first = dm._first_forward_pass
        if first:
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
        res = orig_pop(*a, **kw)
        if first:
            ttnn.synchronize_device(dev)
            timings["diff_pop_cache"] = time.perf_counter() - t0
        return res

    def w_rel():
        if getattr(dm, "_diff_trace", None) is not None and not pure_replay_info:
            # Before releasing the trace, time 200 PURE execute_trace replays back-to-back!
            tr = dm._diff_trace
            ttnn.synchronize_device(dev)
            with clocksample.during(period=0.3) as clk:
                t0 = time.perf_counter()
                for _ in range(200):
                    ttnn.execute_trace(dev, tr["tid"], cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                dt = time.perf_counter() - t0
            cs = clk.summary().get(0) or {}
            pure_replay_info["200_pure_replays_s"] = round(dt, 4)
            pure_replay_info["ms_per_step"] = round(dt * 1000 / 200, 3)
            pure_replay_info["aiclk"] = cs
            # Also time 200 blocking replays (shows pure sync+launch overhead)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(200):
                ttnn.execute_trace(dev, tr["tid"], cq_id=0, blocking=True)
            dt_blk = time.perf_counter() - t0
            pure_replay_info["200_blocking_replays_s"] = round(dt_blk, 4)
            pure_replay_info["ms_per_step_blocking"] = round(dt_blk * 1000 / 200, 3)
        t0 = time.perf_counter()
        orig_rel()
        timings["diff_release_trace"] = timings.get("diff_release_trace", 0.0) + (time.perf_counter() - t0)

    def w_sample(*a, **kw):
        ttnn.synchronize_device(dev)
        t0, c0 = time.perf_counter(), time.thread_time()
        out = orig_sample(*a, **kw)
        ttnn.synchronize_device(dev)
        timings["sample_wall"] = time.perf_counter() - t0
        timings["sample_cpu"] = time.thread_time() - c0
        return out

    trunk.forward = w_trunk
    state.model.confidence_module.forward = w_conf
    dm._populate_diffusion_cache = w_pop
    dm._prime_memos = w_prime
    dm._capture_diff_trace = w_cap
    dm._release_trace = w_rel
    state.model.structure_module.sample = w_sample

    with clocksample.during(period=0.5) as clk:
        fs, _ = one_fold()
    cs = clk.summary().get(0) or {}
    print(f"[attrib_fold] wall={fs:.3f}s aiclk={cs.get('median')}/{cs.get('min')} cif={cif_sha()}", flush=True)
    print(f"[timings] {json.dumps(timings, indent=2)}", flush=True)
    print(f"[pure_replay] {json.dumps(pure_replay_info, indent=2)}", flush=True)

    # Restore and run ONE more fold timing host-side pieces inside sample() (no syncs added to steps,
    # just pure host perf_counter around host functions + D2H/H2D)
    trunk.forward = orig_trunk_fwd
    state.model.confidence_module.forward = orig_conf_fwd
    dm._populate_diffusion_cache = orig_pop
    dm._prime_memos = orig_prime
    dm._capture_diff_trace = orig_cap
    dm._release_trace = orig_rel
    state.model.structure_module.sample = orig_sample

    # Time synced-per-layer trunk to get exact real trunk issue CPU
    orig_pf_call = trunk.pairformer.__call__
    orig_msa_call = trunk.msa.__call__
    layer_stats = {"pf_layers_wall": 0.0, "pf_layers_cpu": 0.0, "pf_layers_n": 0,
                   "msa_layers_wall": 0.0, "msa_layers_cpu": 0.0, "msa_layers_n": 0,
                   "conf_pf_layers_wall": 0.0, "conf_pf_layers_cpu": 0.0, "conf_pf_layers_n": 0}
    orig_pf_layers = [l.__call__ for l in trunk.pairformer.blocks]
    orig_msa_layers = [l.__call__ for l in trunk.msa.blocks]
    orig_conf_layers = [l.__call__ for l in conf_pf.module.blocks]

    def wrap_layer(orig, key_w, key_c, key_n):
        def w(*a, **kw):
            ttnn.synchronize_device(dev)
            t0, c0 = time.perf_counter(), time.thread_time()
            r = orig(*a, **kw)
            c1 = time.thread_time()
            ttnn.synchronize_device(dev)
            t1 = time.perf_counter()
            layer_stats[key_w] += t1 - t0
            layer_stats[key_c] += c1 - c0  # pure issue CPU BEFORE synchronize_device!
            layer_stats[key_n] += 1
            return r
        return w

    for i, l in enumerate(trunk.pairformer.blocks):
        l.__call__ = wrap_layer(orig_pf_layers[i], "pf_layers_wall", "pf_layers_cpu", "pf_layers_n")
    for i, l in enumerate(trunk.msa.blocks):
        l.__call__ = wrap_layer(orig_msa_layers[i], "msa_layers_wall", "msa_layers_cpu", "msa_layers_n")
    for i, l in enumerate(conf_pf.module.blocks):
        l.__call__ = wrap_layer(orig_conf_layers[i], "conf_pf_layers_wall", "conf_pf_layers_cpu", "conf_pf_layers_n")

    # Also time host pieces in diffusion sample
    diff_host = {"wra": 0.0, "wra_svd": 0.0, "rot": 0.0, "precond": 0.0, "denoised": 0.0,
                 "host_tt_rm": 0.0, "host_tt": 0.0, "copy_h2d": 0.0, "to_torch": 0.0, "n_steps": 0}
    orig_wra = B2.weighted_rigid_align
    orig_rot = B2.rotate_points
    orig_svd = torch.linalg.svd
    orig_pre = state.model.structure_module._precondition
    orig_den = state.model.structure_module._denoised
    orig_htt_rm = dm._host_tt_rm
    orig_htt = dm._host_tt
    orig_ch2d = ttnn.copy_host_to_device_tensor
    orig_tt = ttnn.to_torch

    in_sample = [False]
    def w_samp2(*a, **kw):
        in_sample[0] = True
        try:
            return orig_sample(*a, **kw)
        finally:
            in_sample[0] = False
    state.model.structure_module.sample = w_samp2

    def w_wra(*a, **kw):
        if not in_sample[0]: return orig_wra(*a, **kw)
        t0 = time.perf_counter(); r = orig_wra(*a, **kw); diff_host["wra"] += time.perf_counter() - t0; return r
    def w_svd(*a, **kw):
        if not in_sample[0]: return orig_svd(*a, **kw)
        t0 = time.perf_counter(); r = orig_svd(*a, **kw); diff_host["wra_svd"] += time.perf_counter() - t0; return r
    def w_rot(*a, **kw):
        if not in_sample[0]: return orig_rot(*a, **kw)
        t0 = time.perf_counter(); r = orig_rot(*a, **kw); diff_host["rot"] += time.perf_counter() - t0; return r
    def w_pre(*a, **kw):
        if not in_sample[0]: return orig_pre(*a, **kw)
        t0 = time.perf_counter(); r = orig_pre(*a, **kw); diff_host["precond"] += time.perf_counter() - t0; diff_host["n_steps"] += 1; return r
    def w_den(*a, **kw):
        if not in_sample[0]: return orig_den(*a, **kw)
        t0 = time.perf_counter(); r = orig_den(*a, **kw); diff_host["denoised"] += time.perf_counter() - t0; return r
    def w_htt_rm(*a, **kw):
        if not in_sample[0]: return orig_htt_rm(*a, **kw)
        t0 = time.perf_counter(); r = orig_htt_rm(*a, **kw); diff_host["host_tt_rm"] += time.perf_counter() - t0; return r
    def w_htt(*a, **kw):
        if not in_sample[0]: return orig_htt(*a, **kw)
        t0 = time.perf_counter(); r = orig_htt(*a, **kw); diff_host["host_tt"] += time.perf_counter() - t0; return r
    def w_ch2d(*a, **kw):
        if not in_sample[0]: return orig_ch2d(*a, **kw)
        t0 = time.perf_counter(); r = orig_ch2d(*a, **kw); diff_host["copy_h2d"] += time.perf_counter() - t0; return r
    def w_tt(*a, **kw):
        if not in_sample[0]: return orig_tt(*a, **kw)
        t0 = time.perf_counter(); r = orig_tt(*a, **kw); diff_host["to_torch"] += time.perf_counter() - t0; return r

    B2.weighted_rigid_align = w_wra
    torch.linalg.svd = w_svd
    B2.rotate_points = w_rot
    state.model.structure_module._precondition = w_pre
    state.model.structure_module._denoised = w_den
    dm._host_tt_rm = w_htt_rm
    dm._host_tt = w_htt
    ttnn.copy_host_to_device_tensor = w_ch2d
    ttnn.to_torch = w_tt

    with clocksample.during(period=0.5) as clk:
        fs, _ = one_fold()
    cs = clk.summary().get(0) or {}
    print(f"[layer_synced_fold] wall={fs:.3f}s aiclk={cs.get('median')}/{cs.get('min')}", flush=True)
    print(f"[layer_stats] {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in layer_stats.items()}, indent=2)}", flush=True)
    print(f"[diff_host] {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in diff_host.items()}, indent=2)}", flush=True)

if __name__ == "__main__":
    main()
