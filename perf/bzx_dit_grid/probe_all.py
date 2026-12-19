#!/usr/bin/env python3
"""Traced microbench of all bzx-dit-grid sub-levers at exact cdk2x2_512 token-DiT shapes."""
from __future__ import annotations
import json, statistics as st, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import torch, ttnn, clocksample
from tt_bio import ln_split, mm_generic as MG, mm_gres, tenstorrent as T
from tt_bio.mm_gate import KERNEL_DIR as MM_GATE_KDIR

torch.manual_seed(42)

def to_tt(t, dev, mc=ttnn.DRAM_MEMORY_CONFIG, dt=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

def bench_trace(dev, fn, n_ops=64, rounds=12, dealloc=True):
    out = fn()
    ttnn.synchronize_device(dev)
    if dealloc and out is not None:
        ttnn.deallocate(out)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(n_ops):
        o = fn()
        if dealloc and o is not None:
            ttnn.deallocate(o)
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    # Warm trace
    for _ in range(4):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    times = []
    with clocksample.during(period=0.1) as clk:
        t_start = time.perf_counter()
        while len(times) < rounds or (time.perf_counter() - t_start) < 0.25:
            t0 = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            times.append((time.perf_counter() - t0) * 1e6 / n_ops)
    summ = clk.summary()
    c0 = next(iter(summ.values()), {}) if isinstance(summ, dict) else {}
    ttnn.release_trace(dev, tid)
    return {"med_us": round(st.median(times), 3), "min_us": round(min(times), 3),
            "clk_med": c0.get("median_mhz"), "clk_min": c0.get("min_mhz"), "n": len(times)}

def rel_rms(got, ref):
    g = got.float(); r = ref.float()
    return float((g - r).pow(2).mean().sqrt() / (r.pow(2).mean().sqrt() + 1e-12))

def build_mm_gres_mapped(dev, x, w, b, gate_win, resid, blk, log_grid, ckc, map_fn,
                         out_mc=ttnn.L1_MEMORY_CONFIG, transpose=True, no_bias=False):
    """Build mm_gres with logical grid `log_grid=(lx_n, ly_n)` mapped via `map_fn(lx, ly)->(px, py)`."""
    M_blk, K_blk, N_blk, sh, sw = blk
    lx_n, ly_n = log_grid
    ck = MG.ckc_args(ckc)
    math_fidelity, math_approx_mode, fp32_dest_acc_en, dst_full_sync_en = ck

    g_t, page0, wt, gmt = gate_win
    in0_shape = [int(d) for d in x.padded_shape]
    in1_shape = [int(d) for d in w.padded_shape]
    M = 1
    for d in in0_shape[:-1]: M *= d
    K, N = in0_shape[-1], in1_shape[-1]
    M_tiles, K_tiles, N_tiles = M // 32, K // 32, N // 32

    in0_ts, in1_ts = MG.tile_bytes(x.dtype), MG.tile_bytes(w.dtype)
    out_ts = MG.tile_bytes(resid.dtype)
    in2_ts = MG.tile_bytes(b.dtype) if b is not None else in1_ts
    in3_ts = in1_ts
    interm_fmt = ttnn.float32 if fp32_dest_acc_en else ttnn.bfloat16
    interm_ts = MG.tile_bytes(interm_fmt)

    in0_noc = MG.NOC_FOR_DRAM_READ if transpose else MG.NOC_FOR_DRAM_WRITE
    in0_risc = ttnn.DataMovementProcessor.RISCV_0 if transpose else ttnn.DataMovementProcessor.RISCV_1
    in1_noc = MG.NOC_FOR_DRAM_WRITE if transpose else MG.NOC_FOR_DRAM_READ
    in1_risc = ttnn.DataMovementProcessor.RISCV_1 if transpose else ttnn.DataMovementProcessor.RISCV_0
    in0_axis = lx_n if transpose else ly_n
    in1_axis = ly_n if transpose else lx_n

    padded_M = MG._round_up(M_tiles, in0_axis)
    padded_N = MG._round_up(N_tiles, in1_axis)
    padded_K = MG._round_up(K_tiles, K_blk)
    M_tpc, N_tpc = padded_M // in0_axis, padded_N // in1_axis
    K_blocks = padded_K // K_blk
    M_bpc, N_bpc = MG._div_up(M_tpc, M_blk), MG._div_up(N_tpc, N_blk)

    in0_block, in1_block, out_block = M_blk * K_blk, K_blk * N_blk, M_blk * N_blk

    def coords_to_crs(coords):
        # group into horizontal spans
        by_y = {}
        for px, py in coords:
            by_y.setdefault(py, []).append(px)
        ranges = []
        for py in sorted(by_y):
            xs = sorted(by_y[py])
            s = e = xs[0]
            for xv in xs[1:]:
                if xv == e + 1: e = xv
                else:
                    ranges.append(ttnn.CoreRange(ttnn.CoreCoord(s, py), ttnn.CoreCoord(e, py)))
                    s = e = xv
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(s, py), ttnn.CoreCoord(e, py)))
        return ttnn.CoreRangeSet(ranges)

    all_phys = [map_fn(lx, ly) for lx in range(lx_n) for ly in range(ly_n)]
    core_grid = coords_to_crs(all_phys)

    shape = [int(d) for d in x.shape][:-1] + [int(w.shape[-1])]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), resid.dtype, ttnn.TILE_LAYOUT, dev, out_mc)

    cbs = [
        MG._cb(0, core_grid, in0_ts, in0_block * 2, x.dtype),
        MG._cb(1, core_grid, in1_ts, in1_block * 2, w.dtype),
        MG._cb(2, core_grid, out_ts, out_block * 2, out.dtype),
        MG._cb(3, core_grid, interm_ts, out_block, interm_fmt),
        MG._cb(4, core_grid, in2_ts, N_blk * 2, b.dtype),
        MG._cb(5, core_grid, MG.tile_bytes(resid.dtype), out_block, resid.dtype),
        MG._cb(6, core_grid, MG.tile_bytes(g_t.dtype), out_block, g_t.dtype),
    ]
    sem_vals = [MG.INVALID, MG.INVALID, MG.VALID, MG.INVALID, MG.INVALID, MG.VALID]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_grid, initial_value=v) for i, v in enumerate(sem_vals)]

    acc_in0 = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    acc_in1 = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    acc_out = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    acc_in2 = list(ttnn.TensorAccessorArgs(b).get_compile_time_args())
    acc_extra = (list(ttnn.TensorAccessorArgs(resid).get_compile_time_args())
                 + list(ttnn.TensorAccessorArgs(g_t).get_compile_time_args()))

    defs = [("MM_RESID", "1"), ("MM_GRES", "1"), ("MM_GRES_GATE_WT", str(wt)),
            ("MM_GRES_GATE_MT", str(gmt)), ("FUSE_BIAS", "1")]

    in0_is_writer, in1_is_writer = not transpose, transpose
    k_bpc = MG._div_up(K_blocks, in1_axis if transpose else in0_axis)

    def phys_noc(px, py):
        p = dev.worker_core_from_logical_core(ttnn.CoreCoord(px, py))
        return int(p.x), int(p.y)

    rt = {"in0_sender": [], "in0_recv": [], "in1_sender": [], "in1_recv": [], "compute": []}
    s0_coords, r0_coords, s1_coords, r1_coords = [], [], [], []

    in0_addr, in1_addr, out_addr, bias_addr = x.buffer_address(), w.buffer_address(), out.buffer_address(), b.buffer_address()
    extra_addrs = [resid.buffer_address(), g_t.buffer_address(), page0]

    for lx in range(lx_n):
        for ly in range(ly_n):
            px, py = map_fn(lx, ly)
            in0_idx = lx if transpose else ly
            in1_idx = ly if transpose else lx
            # chain along in1_axis for in0, along in0_axis for in1
            if transpose:
                in0_chain = [map_fn(lx, j) for j in range(ly_n)]
                in0_pos = ly
                in1_chain = [map_fn(i, ly) for i in range(lx_n)]
                in1_pos = lx
            else:
                in0_chain = [map_fn(i, ly) for i in range(lx_n)]
                in0_pos = lx
                in1_chain = [map_fn(lx, j) for j in range(ly_n)]
                in1_pos = ly

            in0_prev = phys_noc(*in0_chain[max(in0_pos - 1, 0)])
            in0_next = phys_noc(*in0_chain[min(in0_pos + 1, len(in0_chain) - 1)])
            in1_prev = phys_noc(*in1_chain[max(in1_pos - 1, 0)])
            in1_next = phys_noc(*in1_chain[min(in1_pos + 1, len(in1_chain) - 1)])

            M_start, M_end = M_tpc * in0_idx, M_tpc * (in0_idx + 1)
            N_start, N_end = N_tpc * in1_idx, N_tpc * (in1_idx + 1)
            defer_k = min(ly * k_bpc, K_blocks - 1)

            cc = ttnn.CoreCoord(px, py)
            a0 = [in0_addr, bias_addr, 0, int(in0_pos == len(in0_chain) - 1),
                  in0_next[0], in0_next[1], in0_prev[0], in0_prev[1],
                  M_start, M_end, N_start, N_end, defer_k, *extra_addrs, out_addr]
            a1 = [in1_addr, bias_addr, int(in1_pos == len(in1_chain) - 1),
                  in1_next[0], in1_next[1], in1_prev[0], in1_prev[1],
                  M_start, M_end, N_start, N_end, defer_k, *extra_addrs, out_addr]
            if in1_idx == 0:
                rt["in0_sender"].append((cc, a0)); s0_coords.append((px, py))
            else:
                rt["in0_recv"].append((cc, a0)); r0_coords.append((px, py))
            if in0_idx == 0:
                rt["in1_sender"].append((cc, a1)); s1_coords.append((px, py))
            else:
                rt["in1_recv"].append((cc, a1)); r1_coords.append((px, py))
            rt["compute"].append((cc, [M_start, M_end, N_start, N_end]))

    def dm_ct(ts, sem_ids, is_wr, is_inj, acc_m, tail):
        return ([M_tiles, padded_M, K_tiles, padded_K, N_tiles, padded_N,
                 M_blk, K_blk, N_blk, M_bpc, N_bpc,
                 ts, out_ts, in2_ts, *sem_ids, int(is_wr), int(is_inj), 1, N_tiles] + tail
                + acc_m + acc_out + acc_in2 + acc_extra)

    def dm_k(src, coords, ct, args, risc, noc):
        return ttnn.KernelDescriptor(
            kernel_source=str(MM_GATE_KDIR / src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=coords_to_crs(coords), compile_time_args=ct, runtime_args=args, defines=defs,
            config=ttnn.DataMovementConfigDescriptor(processor=risc, noc=noc))

    kernels = [
        dm_k("dm_in0_sender.cpp", s0_coords, dm_ct(in0_ts, [0,1,2], in0_is_writer, True, acc_in0, [in3_ts]), rt["in0_sender"], in0_risc, in0_noc),
        dm_k("dm_in0_sender.cpp", r0_coords, dm_ct(in0_ts, [0,1,2], in0_is_writer, False, acc_in0, [in3_ts]), rt["in0_recv"], in0_risc, in0_noc),
        dm_k("dm_in1_sender_out.cpp", s1_coords, dm_ct(in1_ts, [3,4,5], in1_is_writer, True, acc_in1, []), rt["in1_sender"], in1_risc, in1_noc),
        dm_k("dm_in1_sender_out.cpp", r1_coords, dm_ct(in1_ts, [3,4,5], in1_is_writer, False, acc_in1, []), rt["in1_recv"], in1_risc, in1_noc),
        ttnn.KernelDescriptor(
            kernel_source=str(MM_GATE_KDIR / "compute.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_grid,
            compile_time_args=[K_blocks, M_blk, K_blk, N_blk, M_bpc, N_bpc, sh, sw],
            runtime_args=rt["compute"],
            defines=[("FUSE_BIAS", "1"), ("MM_RESID", "1"), ("MM_GRES", "1")],
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=math_fidelity, math_approx_mode=math_approx_mode,
                fp32_dest_acc_en=fp32_dest_acc_en, dst_full_sync_en=dst_full_sync_en)),
    ]
    pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    ttnn.generic_op([x, w, resid, g_t, out], pd)
    return out

def main():
    dev = T.get_device()
    results = {}
    ckc_h4 = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    ckc_h2 = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    ckc_lo = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)

    # =========================================================================
    # 1. mm_gres: b_to_a [512, 1536]x[1536, 768] and o_proj [512, 1024]x[1024, 768]
    # =========================================================================
    print("=== 1. mm_gres (b_to_a K=48, o_proj K=32) ===", flush=True)
    res_t = torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.5
    gate_t = torch.sigmoid(torch.randn(1, 512, 12288, dtype=torch.bfloat16) * 0.5)
    resid_l1 = to_tt(res_t, dev, ttnn.L1_MEMORY_CONFIG)
    gate_l1 = to_tt(gate_t, dev, ttnn.L1_MEMORY_CONFIG)
    gwin = (gate_l1, 0, 768, None)
    zrow = mm_gres._zero_row(dev, 768)

    # Map logical (lx, ly) for (8, 12) -> 96 cores on 11x10
    def map_8x12(lx, ly):
        if ly < 10: return (lx, ly)
        return (8 + (ly - 10), lx)
    # Map logical (lx, ly) for (12, 8) -> 96 cores on 11x10
    def map_12x8(lx, ly):
        if lx < 10: return (lx, ly)
        return (ly, 8 + (lx - 10))
    # Map logical (lx, ly) for (16, 6) -> 96 cores on 11x10
    def map_16x6(lx, ly):
        # 16 rows x 6 cols: lx in 0..9 -> (lx, ly) [60 cores]; lx in 10..15 -> (ly, 6+(lx-10))? y=6..11 > 9!
        # Better: lx in 0..10 (11) x ly in 0..5 (6) = 66 cores; lx in 11..15 (5) x ly in 0..5 (6) = 30 cores on y=6..9? 4 rows x 11 = 44 cores!
        idx = lx * 6 + ly
        return (idx % 11, idx // 11)

    for name, K in [("b_to_a", 1536), ("o_proj", 1024)]:
        x_t = torch.randn(1, 512, K, dtype=torch.bfloat16) * 0.25
        w_t = torch.randn(K, 768, dtype=torch.bfloat16) * 0.05
        # For b_to_a, real input is 8x8 BLOCK_SHARDED in L1; for o_proj, L1 interleaved
        if name == "b_to_a":
            cores88 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0,0), ttnn.CoreCoord(7,7))})
            mc_x = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1,
                                     ttnn.ShardSpec(cores88, [64, 192], ttnn.ShardOrientation.ROW_MAJOR))
            x_d = to_tt(x_t, dev, mc_x)
        else:
            x_d = to_tt(x_t, dev, ttnn.L1_MEMORY_CONFIG)
        x_l1i = to_tt(x_t, dev, ttnn.L1_MEMORY_CONFIG)
        w_b8 = to_tt(w_t, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
        w_b4 = to_tt(w_t, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat4_b)
        ref_f64 = (res_t.double() + gate_t[..., :768].double() * (x_t.double() @ w_t.double()))

        # Baseline: (2,4,3,1,3) on (8,8), HiFi2, bfp8
        ref_out = mm_gres.matmul_gate_add(x_d, w_b8, None, gwin, resid_l1, (2,4,3,1,3), (8,8), ckc_h2,
                                          memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True)
        ref_pt = ttnn.to_torch(ref_out); ttnn.deallocate(ref_out)
        r_base = bench_trace(dev, lambda: mm_gres.matmul_gate_add(
            x_d, w_b8, None, gwin, resid_l1, (2,4,3,1,3), (8,8), ckc_h2,
            memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True))
        print(f"  {name} base 8x8 (2,4,3,1,3) HiFi2 b8: {r_base} f64_rms={rel_rms(ref_pt, ref_f64):.6f}", flush=True)
        results[f"{name}_base"] = r_base

        # Test variants
        variants = [
            ("96c_8x12_24222_h2_b8_sh", x_d, w_b8, (2,4,2,2,2), (8,12), map_8x12, True, ckc_h2),
            ("96c_8x12_24212_h2_b8_sh", x_d, w_b8, (2,4,2,1,2), (8,12), map_8x12, True, ckc_h2),
            ("96c_12x8_24222_h2_b8_sh", x_d, w_b8, (2,4,2,2,2), (12,8), map_12x8, False, ckc_h2),
            ("96c_8x12_28222_h2_b8_sh", x_d, w_b8, (2,8,2,2,2), (8,12), map_8x12, True, ckc_h2),
            ("96c_8x12_24222_h2_b8_l1i", x_l1i, w_b8, (2,4,2,2,2), (8,12), map_8x12, True, ckc_h2),
            ("96c_16x6_14414_h2_b8_l1i", x_l1i, w_b8, (1,4,4,1,4), (16,6), map_16x6, True, ckc_h2),
            ("96c_8x12_24222_lo_b8_sh", x_d, w_b8, (2,4,2,2,2), (8,12), map_8x12, True, ckc_lo),
            ("96c_8x12_24222_lo_b4_sh", x_d, w_b4, (2,4,2,2,2), (8,12), map_8x12, True, ckc_lo),
            ("8x8_24313_lo_b8", x_d, w_b8, (2,4,3,1,3), (8,8), lambda x,y:(x,y), True, ckc_lo),
            ("8x8_24313_lo_b4", x_d, w_b4, (2,4,3,1,3), (8,8), lambda x,y:(x,y), True, ckc_lo),
        ]
        win_d = mm_gres.gate_window(gwin, 16)
        for vname, xv, wv, blk, lgrid, mfn, tr, ckc in variants:
            try:
                o = build_mm_gres_mapped(dev, xv, wv, zrow, win_d, resid_l1, blk, lgrid, ckc, mfn, transpose=tr)
                pt = ttnn.to_torch(o); ttnn.deallocate(o)
                eq = bool(torch.equal(pt, ref_pt))
                merr = float((pt.float() - ref_pt.float()).abs().max())
                f64r = rel_rms(pt, ref_f64)
                # capture using pre-built descriptor via lambda
                # Build once? build_mm_gres_mapped allocates out each time, works inside trace!
                r = bench_trace(dev, lambda xv=xv, wv=wv, blk=blk, lgrid=lgrid, mfn=mfn, tr=tr, ckc=ckc:
                                build_mm_gres_mapped(dev, xv, wv, zrow, win_d, resid_l1, blk, lgrid, ckc, mfn, transpose=tr))
                r["eq"] = eq; r["max_diff"] = round(merr, 5); r["f64_rms"] = round(f64r, 6)
                print(f"  {name} {vname}: {r}", flush=True)
                results[f"{name}_{vname}"] = r
            except Exception as e:
                print(f"  {name} {vname}: ERR {e}", flush=True)
        ttnn.deallocate(x_d); ttnn.deallocate(x_l1i); ttnn.deallocate(w_b8); ttnn.deallocate(w_b4)

    # =========================================================================
    # 2. fc12g: [512, 768] x [768, 4608] -> [512, 1536]
    # =========================================================================
    print("\n=== 2. fc12g ===", flush=True)
    a_t = torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.5
    wg_t = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
    ws_t = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
    wa_t = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
    w123_t = T._fc12_interleave(wg_t, ws_t, wa_t, gx=8)
    a_l1 = to_tt(a_t, dev, ttnn.L1_MEMORY_CONFIG)
    w123_b8 = to_tt(w123_t, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
    w123_b4 = to_tt(w123_t, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat4_b)
    cores88 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0,0), ttnn.CoreCoord(7,7))})
    mc88 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1,
                             ttnn.ShardSpec(cores88, [64, 192], ttnn.ShardOrientation.ROW_MAJOR))
    ref_fc_f64 = (torch.nn.functional.silu(a_t.double() @ wg_t.double())
                  * (a_t.double() @ ws_t.double()) * (a_t.double() @ wa_t.double()))

    o_fc_base = T._fc12g(a_l1, w123_b8, mc88, 2, 6, 8, 8, 8, ckc_h2, ttnn.bfloat16, products=3, defines={"FC12G_MUL_SFPU": "1"})
    pt_fc_base = ttnn.to_torch(o_fc_base); ttnn.deallocate(o_fc_base)
    r_fc_base = bench_trace(dev, lambda: T._fc12g(a_l1, w123_b8, mc88, 2, 6, 8, 8, 8, ckc_h2, ttnn.bfloat16, products=3, defines={"FC12G_MUL_SFPU": "1"}))
    r_fc_base["f64_rms"] = round(rel_rms(pt_fc_base, ref_fc_f64), 6)
    print(f"  fc12g base 8x8 bw=8 HiFi2 b8 SFPU: {r_fc_base}", flush=True)
    results["fc12g_base"] = r_fc_base

    for vname, wv, bw, ckc, defs in [
        ("bw12_h2_b8_sfpu", w123_b8, 12, ckc_h2, {"FC12G_MUL_SFPU": "1"}),
        ("bw24_h2_b8_sfpu", w123_b8, 24, ckc_h2, {"FC12G_MUL_SFPU": "1"}),
        ("bw8_h2_b8_fpu", w123_b8, 8, ckc_h2, {}),
        ("bw24_h2_b8_fpu", w123_b8, 24, ckc_h2, {}),
        ("bw8_lo_b8_sfpu", w123_b8, 8, ckc_lo, {"FC12G_MUL_SFPU": "1"}),
        ("bw24_lo_b8_sfpu", w123_b8, 24, ckc_lo, {"FC12G_MUL_SFPU": "1"}),
        ("bw24_lo_b4_sfpu", w123_b4, 24, ckc_lo, {"FC12G_MUL_SFPU": "1"}),
        ("bw8_lo_b4_sfpu", w123_b4, 8, ckc_lo, {"FC12G_MUL_SFPU": "1"}),
    ]:
        try:
            o = T._fc12g(a_l1, wv, mc88, 2, 6, bw, 8, 8, ckc, ttnn.bfloat16, products=3, defines=defs)
            pt = ttnn.to_torch(o); ttnn.deallocate(o)
            eq = bool(torch.equal(pt, pt_fc_base))
            merr = float((pt.float() - pt_fc_base.float()).abs().max())
            r = bench_trace(dev, lambda wv=wv, bw=bw, ckc=ckc, defs=defs:
                            T._fc12g(a_l1, wv, mc88, 2, 6, bw, 8, 8, ckc, ttnn.bfloat16, products=3, defines=defs))
            r["eq"] = eq; r["max_diff"] = round(merr, 5); r["f64_rms"] = round(rel_rms(pt, ref_fc_f64), 6)
            print(f"  fc12g {vname}: {r}", flush=True)
            results[f"fc12g_{vname}"] = r
        except Exception as e:
            print(f"  fc12g {vname}: ERR {e}", flush=True)

    # =========================================================================
    # 3. ln_split.adaln: [512, 768] L1->L1, G=6, LN_FAST, SIG_W=1
    # =========================================================================
    print("\n=== 3. ln_split.adaln ===", flush=True)
    sc_t = torch.randn(1, 512, 12288, dtype=torch.bfloat16) * 0.5
    sh_t = torch.randn(1, 512, 12288, dtype=torch.bfloat16) * 0.5
    sc_l1 = to_tt(sc_t, dev, ttnn.L1_MEMORY_CONFIG)
    sh_l1 = to_tt(sh_t, dev, ttnn.L1_MEMORY_CONFIG)
    w_sc, w_sh = (sc_l1, 0, 768, None), (sh_l1, 0, 768, None)

    def run_adaln_cfg(fid, fp32_acc, im_dt, fast=True, sig_w=True):
        pad = [1, 512, 768]
        ws, wb = ln_split._win(w_sc, 512, 768), ln_split._win(w_sh, 512, 768)
        old_im = ln_split.IM_DTYPE
        ln_split.IM_DTYPE = im_dt
        out = ttnn.allocate_tensor_on_device(a_l1.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        entry = ln_split._build(a_l1, out, sc_l1, sh_l1, 6, 1e-5, (ws[0], ws[1], wb[0], wb[1]), sig_w=sig_w, fast=fast)
        ln_split.IM_DTYPE = old_im
        entry["kernels"][2].config = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=fp32_acc)
        entry["kernels"][0].common_runtime_args = [a_l1.buffer_address(), sc_l1.buffer_address(), sh_l1.buffer_address(), ws[2], wb[2]]
        entry["kernels"][1].common_runtime_args = [out.buffer_address()]
        pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
        ttnn.generic_op([a_l1, sc_l1, sh_l1, out], pd)
        return out

    af64 = a_t.double()
    mean64 = af64.mean(-1, keepdim=True)
    var64 = ((af64 - mean64) ** 2).mean(-1, keepdim=True)
    ln_ref64 = (af64 - mean64) * torch.rsqrt(var64 + 1e-5) * torch.sigmoid(sc_t[..., :768].double()) + sh_t[..., :768].double()

    o_ln_base = run_adaln_cfg(ttnn.MathFidelity.HiFi4, True, ttnn.float32)
    pt_ln_base = ttnn.to_torch(o_ln_base); ttnn.deallocate(o_ln_base)
    for vname, fid, fp32_acc, im_dt in [
        ("h4_f32acc_f32im", ttnn.MathFidelity.HiFi4, True, ttnn.float32),
        ("h2_f32acc_f32im", ttnn.MathFidelity.HiFi2, True, ttnn.float32),
        ("lo_f32acc_f32im", ttnn.MathFidelity.LoFi, True, ttnn.float32),
        ("h2_f32acc_bf16im", ttnn.MathFidelity.HiFi2, True, ttnn.bfloat16),
        ("h2_bf16acc_bf16im", ttnn.MathFidelity.HiFi2, False, ttnn.bfloat16),
        ("lo_bf16acc_bf16im", ttnn.MathFidelity.LoFi, False, ttnn.bfloat16),
    ]:
        try:
            o = run_adaln_cfg(fid, fp32_acc, im_dt)
            pt = ttnn.to_torch(o); ttnn.deallocate(o)
            eq = bool(torch.equal(pt, pt_ln_base))
            merr = float((pt.float() - pt_ln_base.float()).abs().max())
            r = bench_trace(dev, lambda fid=fid, fp32_acc=fp32_acc, im_dt=im_dt: run_adaln_cfg(fid, fp32_acc, im_dt))
            r["eq"] = eq; r["max_diff"] = round(merr, 5); r["f64_rms"] = round(rel_rms(pt, ln_ref64), 6)
            print(f"  ln_split {vname}: {r}", flush=True)
            results[f"ln_{vname}"] = r
        except Exception as e:
            print(f"  ln_split {vname}: ERR {e}", flush=True)

    # =========================================================================
    # 4. qkv [512,768]x[768,3072], gate [512,768]x[768,1024], cond [512,768]x[768,12288]
    # =========================================================================
    print("\n=== 4. qkv / gate / cond (HiFi2 vs LoFi, bf16/b8/b4) ===", flush=True)
    for lname, N, has_bias, use_1d in [
        ("qkv", 3072, True, False),
        ("gate", 1024, False, False),
        ("cond_chunk", 12288, True, True),
    ]:
        w_t = torch.randn(768, N, dtype=torch.bfloat16) * 0.05
        b_t = torch.randn(1, N, dtype=torch.bfloat16) * 0.05 if has_bias else None
        b_d = to_tt(b_t, dev) if b_t is not None else None
        w_map = {
            "bf16": to_tt(w_t, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat16),
            "b8": to_tt(w_t, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b),
            "b4": to_tt(w_t, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat4_b),
        }
        ref64 = a_t.double() @ w_t.double() + (b_t.double() if b_t is not None else 0.0)
        cfg1d = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
            in0_block_w=2, out_subblock_h=1, out_subblock_w=4,
            per_core_M=16, per_core_N=4, fuse_batch=True, mcast_in0=True,
        ) if use_1d else None
        for wtag in (["bf16", "b8", "b4"] if use_1d else ["b8", "b4"]):
            for ftag, ckc in [("h2", ckc_h2), ("lo", ckc_lo)]:
                if use_1d:
                    fn = lambda w=w_map[wtag], ckc=ckc: ttnn.linear(
                        a_l1, w, bias=b_d, program_config=cfg1d, compute_kernel_config=ckc,
                        memory_config=ttnn.L1_MEMORY_CONFIG, dtype=ttnn.bfloat16)
                else:
                    fn = lambda w=w_map[wtag], ckc=ckc: ttnn.linear(
                        a_l1, w, bias=b_d, core_grid=ttnn.CoreGrid(y=10, x=11), compute_kernel_config=ckc,
                        memory_config=ttnn.L1_MEMORY_CONFIG, dtype=ttnn.bfloat16)
                o = fn(); pt = ttnn.to_torch(o); ttnn.deallocate(o)
                r = bench_trace(dev, fn, n_ops=32)
                r["f64_rms"] = round(rel_rms(pt, ref64), 6)
                print(f"  {lname} {ftag}_{wtag}: {r}", flush=True)
                results[f"{lname}_{ftag}_{wtag}"] = r
        for t in w_map.values(): ttnn.deallocate(t)
        if b_d is not None: ttnn.deallocate(b_d)

    out_path = ROOT / "perf/bzx_dit_grid/out/probe_all.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}", flush=True)

if __name__ == "__main__":
    main()
