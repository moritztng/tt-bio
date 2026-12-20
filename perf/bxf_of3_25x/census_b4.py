#!/usr/bin/env python3
"""Wave 0 census for BXF-OF3-25X: unsynced B=1/4/8 + synced B=4 stage & diffusion-step breakdown."""
from __future__ import annotations

import argparse
import functools
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "perf"))
sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))

A100_S = 1.4983  # OpenBind-0 MPS N=4 on A100-SXM4-40GB


def load_of3_and_host(fixture_yaml: Path, seed: int = 101):
    from tt_bio.worker import _WorkerState, openfold3_host_inputs
    cfg = {
        "model": "openfold3",
        "fast": True,
        "recycling_steps": 3,
        "sampling_steps": 200,
        "diffusion_samples": 1,
        "write_pae": False,
        "seed": seed,
    }
    from tt_bio import weights
    cfg["of3_ckpt"] = str(weights.fetch("openfold3"))
    cfg["msa_dir"] = os.path.join(os.environ.get("TT_BIO_CACHE", "/home/ttuser/bzg/cache"), "msa")
    cfg["of3_max_msa_seqs"] = None
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    model = state.model
    host = openfold3_host_inputs(fixture_yaml, cfg, model_name="openfold3")
    return model, host


def run_unsynced(model, host, B: int, reps: int, clocksample):
    from tt_bio.worker import openfold3_device_fold_many
    from tt_bio import addcmul_at, dit_mcast
    import torch

    hosts = [host] * B
    # Warm 1
    _ = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
    addcmul_at.STATS[:] = [0, 0]
    dit_mcast.STATS_GRES[:] = [0, 0]
    dit_mcast.STATS_FUSED[:] = [0, 0]
    dit_mcast.STATS_QKVG[:] = [0, 0]

    times = []
    clks = []
    last_res = None
    for _ in range(reps):
        with clocksample.during(period=0.15) as clk:
            t0 = time.perf_counter()
            res = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
            dt = time.perf_counter() - t0
        times.append(dt / B)
        clks.extend(clk.clocks.get(0, []))
        last_res = res

    med_s = statistics.median(times)
    ratio = 4.0 * A100_S / med_s
    plddts = [float(r.confidence["plddt"]) for r in last_res]
    fin = all(bool(torch.isfinite(r.samples[0].coordinates).all()) for r in last_res)
    max_diff = 0.0
    if B > 1:
        c0 = last_res[0].samples[0].coordinates
        max_diff = max(float((r.samples[0].coordinates - c0).abs().max()) for r in last_res[1:])
    clk_sorted = sorted(clks)
    clk_info = {
        "n": len(clk_sorted),
        "min": clk_sorted[0] if clk_sorted else None,
        "med": statistics.median(clk_sorted) if clk_sorted else None,
        "max": clk_sorted[-1] if clk_sorted else None,
    }
    rec = {
        "B": B,
        "reps": reps,
        "s_per_fold": round(med_s, 4),
        "ratio_4x": round(ratio, 3),
        "all": [round(t, 4) for t in times],
        "clk": clk_info,
        "fin": fin,
        "max_slot_diff": round(max_diff, 6),
        "plddts": [round(p, 6) for p in plddts],
        "addcmul": list(addcmul_at.STATS),
        "gres": list(dit_mcast.STATS_GRES),
        "fused": list(dit_mcast.STATS_FUSED),
        "qkvg": list(dit_mcast.STATS_QKVG),
    }
    print(f"[UNSYNC B={B}] {med_s:.4f}s/f ({ratio:.2f}x) all={rec[all]} "
          f"clk=min={clk_info[min]}/med={clk_info[med]}/max={clk_info[max]}(n={clk_info[n]}) "
          f"fin={fin} max_slot_diff={max_diff:.6f} p0={plddts[0]:.4f} "
          f"addcmul={rec[addcmul]} gres={rec[gres]} fused={rec[fused]} qkvg={rec[qkvg]}",
          flush=True)
    return rec


def run_synced_census(model, host, B: int):
    import ttnn
    from tt_bio.worker import openfold3_device_fold_many
    from tt_bio import openfold3_sample_diffusion as sd_mod

    dev = model.device
    acc = defaultdict(float)
    cnt = defaultdict(int)
    restores = []

    def wrap_method(obj, name, key):
        if obj is None or not hasattr(obj, name):
            return
        orig = getattr(obj, name)
        def wrapper(*args, **kwargs):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            out = orig(*args, **kwargs)
            ttnn.synchronize_device(dev)
            acc[key] += (time.perf_counter() - t0) * 1000.0
            cnt[key] += 1
            return out
        setattr(obj, name, wrapper)
        restores.append((obj, name, orig))

    # Top-level fold stages
    wrap_method(model, "input_glue", "input_glue")
    wrap_method(model.trunk, "glue", "trunk_glue")
    wrap_method(model.trunk, "template_embedder", "trunk_template")
    wrap_method(model.trunk, "msa_embedder", "trunk_msa_emb")
    wrap_method(model.trunk, "msa_module", "trunk_msa_mod")
    wrap_method(model.trunk, "pairformer", "trunk_pairformer")
    if model.confidence_head is not None:
        wrap_method(model.confidence_head, "forward", "confidence_forward")
    wrap_method(model.sampler.dc, "pair", "dc_pair")
    wrap_method(model.sampler.dm, "_invariants", "dm_invariants")

    # Instrument Pairformer sub-stages inside trunk.pairformer.blocks
    pf = getattr(model.trunk, "pairformer", None)
    if pf is not None and hasattr(pf, "blocks"):
        for blk in pf.blocks:
            for attr, key in (
                ("tri_mul_out", "pf_tri_mul_out"),
                ("tri_mul_in", "pf_tri_mul_in"),
                ("tri_att_start", "pf_tri_att_start"),
                ("tri_att_end", "pf_tri_att_end"),
                ("pair_transition", "pf_tz"),
                ("transition_z", "pf_tz"),
                ("single_attn", "pf_apb"),
                ("apb", "pf_apb"),
                ("single_transition", "pf_ts"),
                ("transition_s", "pf_ts"),
            ):
                if hasattr(blk, attr):
                    sub = getattr(blk, attr)
                    if callable(sub):
                        wrap_method(blk, attr, key)

    # Also instrument rollout_many stage breakdown without breaking trace capture
    orig_rm = model.sampler.rollout_many
    rm_stats = {}

    def rm_probe(*args, **kwargs):
        ttnn.synchronize_device(dev)
        t_rm0 = time.perf_counter()
        orig_cf = model.sampler.dm.denoise_cross_fold
        # Temporarily measure 1 stage using hooks inside ttnn? Simpler: wrap c_host_to_dev & exec_trace & begin/end
        orig_h2d = ttnn.copy_host_to_device_tensor
        orig_exec = ttnn.execute_trace
        orig_beg = ttnn.begin_trace_capture
        orig_end = ttnn.end_trace_capture
        orig_rel = ttnn.release_trace
        h2d_t = [0.0, 0]
        exec_t = [0.0, 0]
        cap_t = [0.0]
        rel_t = [0.0]
        beg_t = [0.0]

        def w_h2d(*a, **k):
            t0 = time.perf_counter()
            r = orig_h2d(*a, **k)
            h2d_t[0] += (time.perf_counter() - t0) * 1000.0
            h2d_t[1] += 1
            return r

        def w_exec(*a, **k):
            t0 = time.perf_counter()
            r = orig_exec(*a, **k)
            ttnn.synchronize_device(dev)
            exec_t[0] += (time.perf_counter() - t0) * 1000.0
            exec_t[1] += 1
            return r

        def w_beg(*a, **k):
            ttnn.synchronize_device(dev)
            beg_t[0] = time.perf_counter()
            return orig_beg(*a, **k)

        def w_end(*a, **k):
            r = orig_end(*a, **k)
            ttnn.synchronize_device(dev)
            cap_t[0] += (time.perf_counter() - beg_t[0]) * 1000.0
            return r

        def w_rel(*a, **k):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            r = orig_rel(*a, **k)
            ttnn.synchronize_device(dev)
            rel_t[0] += (time.perf_counter() - t0) * 1000.0
            return r

        ttnn.copy_host_to_device_tensor = w_h2d
        ttnn.execute_trace = w_exec
        ttnn.begin_trace_capture = w_beg
        ttnn.end_trace_capture = w_end
        ttnn.release_trace = w_rel
        try:
            out = orig_rm(*args, **kwargs)
        finally:
            ttnn.copy_host_to_device_tensor = orig_h2d
            ttnn.execute_trace = orig_exec
            ttnn.begin_trace_capture = orig_beg
            ttnn.end_trace_capture = orig_end
            ttnn.release_trace = orig_rel
        ttnn.synchronize_device(dev)
        tot = (time.perf_counter() - t_rm0) * 1000.0
        rm_stats["total_ms"] = tot
        rm_stats["h2d_ms"] = h2d_t[0]
        rm_stats["h2d_calls"] = h2d_t[1]
        rm_stats["exec_trace_ms"] = exec_t[0]
        rm_stats["exec_trace_calls"] = exec_t[1]
        rm_stats["capture_ms"] = cap_t[0]
        rm_stats["release_ms"] = rel_t[0]
        rm_stats["other_setup_step0_readback_ms"] = tot - (h2d_t[0] + exec_t[0] + cap_t[0] + rel_t[0])
        return out

    model.sampler.rollout_many = rm_probe
    try:
        ttnn.synchronize_device(dev)
        t_all0 = time.perf_counter()
        _ = openfold3_device_fold_many(model, [host] * B, sampling_steps=200, distogram=False)
        ttnn.synchronize_device(dev)
        all_ms = (time.perf_counter() - t_all0) * 1000.0
    finally:
        model.sampler.rollout_many = orig_rm
        for obj, name, orig in restores:
            setattr(obj, name, orig)

    print(f"\n=== SYNCED STAGE BREAKDOWN (B={B}, per-fold ms = total / {B}) ===", flush=True)
    print(f"  total_synced: {all_ms:.1f} ms batch ({all_ms/B:.1f} ms/fold)", flush=True)
    stage_per_fold = {}
    for k in sorted(acc.keys()):
        print(f"  {k:24s}: {acc[k]:8.1f} ms batch  ({acc[k]/B:7.1f} ms/fold, n={cnt[k]})", flush=True)
        stage_per_fold[k] = round(acc[k] / B, 2)
    print(f"\n=== ROLLOUT_MANY SPLIT (B={B}, per-fold ms) ===", flush=True)
    for k, v in rm_stats.items():
        if k.endswith("_ms"):
            print(f"  {k:32s}: {v:8.1f} ms batch ({v/B:7.1f} ms/fold)", flush=True)
        else:
            print(f"  {k:32s}: {v}", flush=True)

    # Now measure 1 untraced synced diffusion step breakdown (with TRACE temporarily off)
    print(f"\n=== 1-STEP UNTRACED DIFFUSION BREAKDOWN (B={B}, ms/step & x200/B ms/fold) ===", flush=True)
    step_acc = defaultdict(float)
    step_cnt = defaultdict(int)
    step_restores = []

    def swrap(obj, name, key):
        if obj is None or not hasattr(obj, name):
            return
        orig = getattr(obj, name)
        def wrapper(*a, **k):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            out = orig(*a, **k)
            ttnn.synchronize_device(dev)
            step_acc[key] += (time.perf_counter() - t0) * 1000.0
            step_cnt[key] += 1
            return out
        setattr(obj, name, wrapper)
        step_restores.append((obj, name, orig))

    dm = model.sampler.dm
    swrap(model.sampler.dc, "single", "dc_single")
    swrap(dm.npe, "ql_at_np", "npe_ql")
    swrap(dm, "enc_at", "enc_at")
    swrap(dm, "_si_glue", "si_glue")
    swrap(dm, "dit", "token_dit")
    swrap(dm, "dec", "dec")
    # Also wrap individual DiT block stages on all 24 blocks
    for blk in getattr(dm.dit, "blocks", []):
        swrap(blk, "_fuse_adaln", "dit_adaln")
        swrap(blk, "_cond", "dit_cond")
        swrap(blk, "_apb", "dit_apb")
        swrap(blk, "_transition", "dit_trans")
    # Wrap ttnn.matmul briefly to isolate mean_B @ qproj & linear_q?
    # Better: wrap dm._lin to count qproj vs rest, and time denoise_cross_fold total
    swrap(dm, "denoise_cross_fold", "denoise_cross_fold")

    orig_trace = sd_mod.TRACE
    sd_mod.TRACE = False
    # Temporarily patch step_limit? Run 1 step by passing t_list[:2] via wrapper on rollout_many
    orig_rm2 = model.sampler.rollout_many
    def rm_one_step(*args, **kwargs):
        # Args: xl_inits, atom_masks_host, si_trunks, si_inputs, zij_pads, cl_pads, plms, amcs,
        #       idxs_host, kidx_list, valid_list, mb_list, means_host, tok_masks, tok_pads, tok_col_pads,
        #       n_atoms, NP, nb, n_token, n_tok_pad, rots_list, trans_list, noise_list, t_list, c_tau_list, step_scale
        args = list(args)
        # Keep 2 steps (warmup step 0 + timed step 1)
        args[24] = args[24][:2]
        args[25] = args[25][:2]
        step_acc.clear(); step_cnt.clear()
        # Run with 2 steps, record only second step by hooking denoise_cross_fold call count
        # Actually run 1 warmup rollout of 1 step? Even simpler: clear after first denoise call
        orig_dcf = dm.denoise_cross_fold
        seen = [0]
        def gate_dcf(*a, **k):
            seen[0] += 1
            if seen[0] == 2:
                step_acc.clear(); step_cnt.clear()
            return orig_dcf(*a, **k)
        dm.denoise_cross_fold = gate_dcf
        try:
            return orig_rm2(*args, **kwargs)
        finally:
            dm.denoise_cross_fold = orig_dcf

    model.sampler.rollout_many = rm_one_step
    try:
        _ = openfold3_device_fold_many(model, [host] * B, sampling_steps=200, distogram=False)
    finally:
        sd_mod.TRACE = orig_trace
        model.sampler.rollout_many = orig_rm2
        for obj, name, orig in step_restores:
            setattr(obj, name, orig)

    step_out = {}
    for k in sorted(step_acc.keys()):
        ms_step = step_acc[k]
        ms_fold = ms_step * 200.0 / B
        print(f"  {k:24s}: {ms_step:7.3f} ms/step  ({ms_fold:7.1f} ms/fold @200/B, n={step_cnt[k]})", flush=True)
        step_out[k] = {"ms_step": round(ms_step, 3), "ms_fold_200": round(ms_fold, 1), "n": step_cnt[k]}

    return {
        "total_synced_ms_fold": round(all_ms / B, 2),
        "stages_ms_fold": stage_per_fold,
        "rollout_many": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in rm_stats.items()},
        "step_breakdown": step_out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fixture", type=Path, default=REPO / "perf/size512/fixtures/cfcb_512.yaml")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--batches", default="1,4,8")
    args = ap.parse_args()

    import clocksample
    import tt_bio.tenstorrent as T
    print(f"[INFO] tt_bio={T.__file__}", flush=True)
    model, host = load_of3_and_host(args.fixture)
    print(f"[INFO] n_levers={len(T.active_levers())} levers={sorted(T.active_levers())}", flush=True)

    # Print Pairformer block attrs once for debugging
    pf = getattr(model.trunk, "pairformer", None)
    if pf is not None and getattr(pf, "blocks", None):
        print(f"[INFO] pf.blocks={len(pf.blocks)} attrs={[a for a in dir(pf.blocks[0]) if not a.startswith(__)]}", flush=True)
    dm = model.sampler.dm
    print(f"[INFO] dm.dit.blocks={len(getattr(dm.dit, blocks, []))} "
          f"dit_blk_attrs={[a for a in dir(dm.dit.blocks[0]) if not a.startswith(__)] if getattr(dm.dit, blocks, None) else []}",
          flush=True)

    out = {"unsynced": {}, "synced_b4": None}
    for bs in [int(x) for x in args.batches.split(",") if x.strip()]:
        try:
            out["unsynced"][f"B{bs}"] = run_unsynced(model, host, bs, args.reps, clocksample)
        except Exception as e:
            import traceback
            print(f"[UNSYNC B={bs}] FAILED: {e}", flush=True)
            traceback.print_exc()
            out["unsynced"][f"B{bs}"] = {"error": str(e)}

    try:
        out["synced_b4"] = run_synced_census(model, host, 4)
    except Exception as e:
        import traceback
        print(f"[SYNCED B=4] FAILED: {e}", flush=True)
        traceback.print_exc()
        out["synced_b4"] = {"error": str(e)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"[DONE] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
