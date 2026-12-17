#!/usr/bin/env python3
"""Contraction floor/screen/sweep for bzg-kl-contract at Boltz-2 B=8 trunk shape [1, 128, 512, 512].

Modes:
  mm_sweep  - sweep ttnn.matmul program configs (2D mcast, 1D mcast, Reuse) vs main bmm_res
  bres_diag - per-pipe ablation + knob sweep of bmm_res (ns, depth, a_depth, tail_split, READ_ROT, fidelity)
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]

C, N = 128, 512
_CLK_PATH = None


def clk() -> int:
    global _CLK_PATH
    if _CLK_PATH is None:
        from tt_bio.runtime import umd_index_to_dev_node, visible_device_indices
        nodes = umd_index_to_dev_node()
        idx = visible_device_indices(os.environ.get("TT_VISIBLE_DEVICES", ""))[0]
        _CLK_PATH = f"/sys/class/tenstorrent/tenstorrent!{nodes[idx]}/tt_aiclk"
    with open(_CLK_PATH) as f:
        return int(f.read())


def emit(event: str, **kw):
    print(json.dumps(dict(event=event, **kw)), flush=True)


def make_inputs(dev, torch, ttnn, l1_a: bool = True):
    gen = torch.Generator().manual_seed(42)
    a_t = (torch.randn(1, C, N, N, generator=gen) * 0.25).bfloat16().float()
    b_t = (torch.randn(1, C, N, N, generator=gen) * 0.25).bfloat16().float()
    a_mc = ttnn.L1_MEMORY_CONFIG if l1_a else ttnn.DRAM_MEMORY_CONFIG
    a = ttnn.from_torch(a_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=a_mc)
    b = ttnn.from_torch(b_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return a_t, b_t, a, b


def f64_ref(torch, a_t, b_t, ta: bool, tb: bool):
    aa = a_t.double().transpose(-2, -1) if ta else a_t.double()
    bb = b_t.double().transpose(-2, -1) if tb else b_t.double()
    return torch.matmul(aa, bb)


def ckc_for(ttnn, dev, fid_name: str):
    fid = getattr(ttnn.MathFidelity, fid_name)
    return ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=fid, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True)


def time_fn(dev, ttnn, fn, calls: int, reps: int):
    # Warmup
    out = fn()
    ttnn.synchronize_device(dev)
    ttnn.deallocate(out)
    samples = []
    for _ in range(reps):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter_ns()
        c_mid = 0
        for i in range(calls):
            out = fn()
            if i == calls // 2:
                c_mid = clk()
            ttnn.deallocate(out)
        ttnn.synchronize_device(dev)
        ms = (time.perf_counter_ns() - t0) / (1e6 * calls)
        samples.append((ms, c_mid, os.getloadavg()[0]))
    return samples


def run_mm_sweep(dev, torch, ttnn, T, args):
    from tt_bio import bmm_res as BR, triatt_qkv
    emit("meta", mode="mm_sweep", grid=tuple(T.COMPUTE_GRID_MAIN), free_idle=triatt_qkv._free_l1(dev))
    a_t, b_t, a, b = make_inputs(dev, torch, ttnn, l1_a=True)
    free_with_a = triatt_qkv._free_l1(dev)
    out_probe = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, C, N, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
    free_with_ax = triatt_qkv._free_l1(dev)
    ttnn.deallocate(out_probe)
    emit("l1", free_with_a=free_with_a, free_with_ax=free_with_ax)
    ckc = ckc_for(ttnn, dev, "HiFi3")
    gx, gy = T.COMPUTE_GRID_MAIN  # 12, 10

    def mm_configs():
        cands = []
        # 2D mcast variants: per_core_M/N, in0_block_w, out_subblock, transpose_mcast
        for pm, pn in ((2, 2), (2, 4), (4, 2), (4, 4)):
            for ibw in (1, 2, 4, 8, 16):
                for sh, sw in ((1, 1), (1, 2), (2, 1), (2, 2)):
                    if sh > pm or sw > pn or sh * sw > 4:
                        continue
                    for tm in (False, True):
                        if tm and (pm, pn, sh, sw) != (2, 2, 1, 1):
                            continue
                        name = f"2d_m{pm}n{pn}_k{ibw}_s{sh}x{sw}{'_tm' if tm else ''}"
                        pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                            compute_with_storage_grid_size=(gx, gy),
                            in0_block_w=ibw, out_subblock_h=sh, out_subblock_w=sw,
                            out_block_h=pm, out_block_w=pn,
                            per_core_M=pm, per_core_N=pn,
                            transpose_mcast=tm, fused_activation=None,
                        )
                        cands.append((name, pc))
        # 1D mcast variants (in0 and in1)
        for m0 in (True, False):
            for pm, pn in ((16, 1), (16, 2), (1, 16), (2, 16), (4, 16), (16, 4)):
                if m0 and pm != 16:
                    continue
                if not m0 and pn != 16:
                    continue
                for ibw in (2, 4, 8, 16):
                    for sh, sw in ((1, 1), (1, 2), (2, 1), (2, 2)):
                        if sh > pm or sw > pn or sh * sw > 4:
                            continue
                        name = f"1d_{'m0' if m0 else 'm1'}_m{pm}n{pn}_k{ibw}_s{sh}x{sw}"
                        pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                            compute_with_storage_grid_size=(gx, gy),
                            in0_block_w=ibw, out_subblock_h=sh, out_subblock_w=sw,
                            out_block_h=pm, out_block_w=pn,
                            per_core_M=pm, per_core_N=pn,
                            fuse_batch=False, fused_activation=None, mcast_in0=m0,
                        )
                        cands.append((name, pc))
        # Reuse (per-channel)
        for ibw in (1, 2, 4, 8):
            for sh, sw in ((1, 1), (2, 2)):
                pc = ttnn.MatmulMultiCoreReuseProgramConfig(
                    compute_with_storage_grid_size=(gx, gy),
                    in0_block_w=ibw, out_subblock_h=sh, out_subblock_w=sw,
                    per_core_M=16, per_core_N=16,
                )
                cands.append((f"reuse_k{ibw}_s{sh}x{sw}", pc))
        return cands

    cands = mm_configs()
    for direction, ta, tb in (("out", False, True), ("in", True, False)):
        ref64 = f64_ref(torch, a_t, b_t, ta, tb)
        ref_norm = float(ref64.norm())

        # Baseline: main's bmm_res auto_l1
        def call_bres(ta=ta, tb=tb):
            sp, dep, ad, ag, bud = (2, 1, 2, 4, 580 * 1024) if ta else (2, 2, 1, 0, 602000)
            return BR.matmul(a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                             split=sp, depth=dep, a_depth=ad, ta_ag=ag, budget=bud,
                             tail_split=4, out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG)

        o0 = call_bres()
        ttnn.synchronize_device(dev)
        ctrl = ttnn.to_torch(o0).reshape(1, C, N, N).contiguous()
        ttnn.deallocate(o0)
        ctrl_rms = float((ctrl.double() - ref64).norm() / ref_norm)
        s0 = time_fn(dev, ttnn, call_bres, args.calls, args.reps)
        base_ms = statistics.median(r[0] for r in s0)
        emit("arm", dir=direction, name="bmm_res_main", ms=round(base_ms, 4),
             mhz=statistics.median(r[1] for r in s0), max_load=round(max(r[2] for r in s0), 2),
             eq=True, rel_rms=round(ctrl_rms, 6))

        # Stock production _triangle_mul_program_config
        prod_pc = T._triangle_mul_program_config(16, True, (1, 1), False, 561152 + 298112)
        all_cands = [("ttnn_prod", prod_pc)] + cands
        best = (base_ms, "bmm_res_main")
        for name, pc in all_cands:
            def call_mm(pc=pc, ta=ta, tb=tb):
                return ttnn.matmul(a, b, compute_kernel_config=ckc, memory_config=ttnn.L1_MEMORY_CONFIG,
                                   program_config=pc, dtype=ttnn.bfloat8_b, transpose_a=ta, transpose_b=tb)
            try:
                o = call_mm()
                ttnn.synchronize_device(dev)
            except Exception as exc:
                emit("skip", dir=direction, name=name, err=str(exc).splitlines()[0][:140])
                continue
            raw = ttnn.to_torch(o).reshape(1, C, N, N).contiguous()
            ttnn.deallocate(o)
            eq = bool(torch.equal(raw, ctrl))
            rms = float((raw.double() - ref64).norm() / ref_norm)
            s = time_fn(dev, ttnn, call_mm, args.calls, args.reps)
            med = statistics.median(r[0] for r in s)
            emit("arm", dir=direction, name=name, ms=round(med, 4),
                 d_vs_bres=round(med - base_ms, 4),
                 mhz=statistics.median(r[1] for r in s), max_load=round(max(r[2] for r in s), 2),
                 eq=eq, rel_rms=round(rms, 6))
            if med < best[0]:
                best = (med, name)
        emit("dir_best", dir=direction, best_name=best[1], best_ms=round(best[0], 4), bres_ms=round(base_ms, 4))

    ttnn.deallocate(a)
    ttnn.deallocate(b)


def run_bres_diag(dev, torch, ttnn, T, args):
    from tt_bio import bmm_res as BR, triatt_qkv
    emit("meta", mode="bres_diag", grid=tuple(T.COMPUTE_GRID_MAIN), free_idle=triatt_qkv._free_l1(dev))
    a_t, b_t, a, b = make_inputs(dev, torch, ttnn, l1_a=True)
    out_probe = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, C, N, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
    free_ax = triatt_qkv._free_l1(dev)
    ttnn.deallocate(out_probe)
    emit("l1", free_with_ax=free_ax)

    for direction, ta, tb in (("out", False, True), ("in", True, False)):
        ref64 = f64_ref(torch, a_t, b_t, ta, tb)
        ref_norm = float(ref64.norm())
        ckc3 = ckc_for(ttnn, dev, "HiFi3")
        ckc2 = ckc_for(ttnn, dev, "HiFi2")
        ckc4 = ckc_for(ttnn, dev, "HiFi4")

        def run_cfg(name, sp, dep, ad, ag, ts, bud, rrot=True, abl=0, ckc=ckc3, ctrl=None, l1_out=True):
            BR.READ_ROT = rrot
            omc = ttnn.L1_MEMORY_CONFIG if l1_out else ttnn.DRAM_MEMORY_CONFIG

            def call():
                return BR.matmul(a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                                 split=sp, depth=dep, a_depth=ad, ta_ag=ag, budget=bud,
                                 tail_split=ts, abl=abl, out_dtype=ttnn.bfloat8_b, out_memory_config=omc)
            try:
                o = call()
                if o is None:
                    emit("declined", dir=direction, name=name)
                    return None
                ttnn.synchronize_device(dev)
            except Exception as exc:
                emit("skip", dir=direction, name=name, err=str(exc).splitlines()[0][:140])
                return None
            raw = ttnn.to_torch(o).reshape(1, C, N, N).contiguous()
            ttnn.deallocate(o)
            eq = True if ctrl is None else bool(torch.equal(raw, ctrl))
            rms = float((raw.double() - ref64).norm() / ref_norm) if abl == 0 else -1.0
            s = time_fn(dev, ttnn, call, args.calls, args.reps)
            med = statistics.median(r[0] for r in s)
            emit("diag", dir=direction, name=name, ms=round(med, 4),
                 mhz=statistics.median(r[1] for r in s), max_load=round(max(r[2] for r in s), 2),
                 eq=eq, rel_rms=round(rms, 6))
            return raw if ctrl is None else med

        # Default main baseline
        if ta:
            base_args = (2, 1, 2, 4, 4, 580 * 1024)
        else:
            base_args = (2, 2, 1, 0, 4, 602000)
        ctrl = run_cfg("main_base", *base_args, rrot=True, abl=0, ckc=ckc3)

        # Stage ablations on main_base (1=no_mm, 2=no_wr, 4=no_a, 8=no_b)
        for aname, abl in (
            ("abl_no_mm_DM_ONLY", 1),
            ("abl_no_wr", 2),
            ("abl_no_a", 4),
            ("abl_no_b", 8),
            ("abl_compute_plus_wr", 4 | 8),
            ("abl_COMPUTE_ONLY", 2 | 4 | 8),
            ("abl_B_ONLY", 1 | 2 | 4),
            ("abl_A_ONLY", 1 | 2 | 8),
            ("abl_WR_ONLY", 1 | 4 | 8),
            ("abl_FLOOR", 1 | 2 | 4 | 8),
        ):
            run_cfg(aname, *base_args, rrot=True, abl=abl, ckc=ckc3, ctrl=ctrl)

        # Fidelity check on compute-only AND full op
        for fn_name, ckc in (("HiFi2", ckc2), ("HiFi4", ckc4)):
            run_cfg(f"full_{fn_name}", *base_args, rrot=True, abl=0, ckc=ckc, ctrl=ctrl)
            run_cfg(f"compute_only_{fn_name}", *base_args, rrot=True, abl=2 | 4 | 8, ckc=ckc, ctrl=ctrl)

        # Existing knob sweep (ns, depth, a_depth, tail_split, READ_ROT)
        knobs = [
            ("rrot_off", *base_args, False),
            ("ns2_d1_ad2_ts4", 2, 1, 2, 4 if ta else 0, 4, 580 * 1024, True),
            ("ns2_d1_ad2_ts2", 2, 1, 2, 4 if ta else 0, 2, 580 * 1024, True),
            ("ns2_d1_ad2_ts1", 2, 1, 2, 4 if ta else 0, 1, 580 * 1024, True),
            ("ns2_d2_ad2_ts4", 2, 2, 2, 4 if ta else 0, 4, 610 * 1024, True),
            ("ns2_d2_ad1_ts2", 2, 2, 1, 0, 2, 602000, True),
            ("ns2_d2_ad1_ts1", 2, 2, 1, 0, 1, 602000, True),
            ("ns1_d1_ad1_ts8", 1, 1, 1, 0, 8, 602000, True),
            ("ns1_d1_ad1_ts4", 1, 1, 1, 0, 4, 602000, True),
            ("ns1_d1_ad1_ts1", 1, 1, 1, 0, 1, 602000, True),
            ("ns1_d1_ad2_ts8", 1, 1, 2, 4 if ta else 0, 8, 610 * 1024, True),
            ("ns4_d2_ad2_ts2", 4, 2, 2, 4 if ta else 0, 2, 580 * 1024, True),
            ("ns4_d2_ad2_ts1", 4, 2, 2, 4 if ta else 0, 1, 580 * 1024, True),
            ("ns4_d1_ad2_ts2", 4, 1, 2, 4 if ta else 0, 2, 580 * 1024, True),
        ]
        for kname, sp, dep, ad, ag, ts, bud, rr in knobs:
            run_cfg(kname, sp, dep, ad, ag, ts, bud, rrot=rr, abl=0, ckc=ckc3, ctrl=ctrl)

    ttnn.deallocate(a)
    ttnn.deallocate(b)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("mm_sweep", "bres_diag"), required=True)
    ap.add_argument("--calls", type=int, default=12)
    ap.add_argument("--reps", type=int, default=6)
    args = ap.parse_args()
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    import ttnn
    from tt_bio import tenstorrent as T
    dev = T.get_device()
    try:
        if args.mode == "mm_sweep":
            run_mm_sweep(dev, torch, ttnn, T, args)
        else:
            run_bres_diag(dev, torch, ttnn, T, args)
    finally:
        ttnn.close_device(dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
