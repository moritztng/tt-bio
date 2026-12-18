#!/usr/bin/env python3
"""Quick traced screen of:
1) ln_split.adaln: DRAM->DRAM vs L1->L1, and G=6 vs G=8 parity + speed
2) fc12g: DRAM in vs L1 in
3) dit_ew_f32.mul_sigmoid_inplace traced us
4) qkvg with explicit ProgramConfig (matching qkv + g K-block)
"""
from __future__ import annotations
import json, statistics as st, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import torch, ttnn, clocksample
from tt_bio import ln_split, dit_ew_f32, tenstorrent as T

torch.manual_seed(42)

def to_tt(t, dev, mc=ttnn.DRAM_MEMORY_CONFIG, dt=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

def bench_trace(dev, fn, n_ops=32, rounds=10, dealloc=True):
    out = fn()
    ttnn.synchronize_device(dev)
    if dealloc and out is not None:
        if isinstance(out, (list, tuple)):
            for x in out: ttnn.deallocate(x)
        else:
            ttnn.deallocate(out)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(n_ops):
        o = fn()
        if dealloc and o is not None:
            if isinstance(o, (list, tuple)):
                for x in o: ttnn.deallocate(x)
            else:
                ttnn.deallocate(o)
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    times = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        times.append((time.perf_counter() - t0) * 1e6 / n_ops)
    ttnn.release_trace(dev, tid)
    return st.median(times), min(times)

def adaln_custom(a, scale, shift, g, out_mc, sig_w=True):
    pad = [int(d) for d in a.padded_shape]
    k = pad[-1]
    ws, wb = ln_split._win(scale, pad[-2], k), ln_split._win(shift, pad[-2], k)
    dev = a.device()
    out = ttnn.allocate_tensor_on_device(a.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mc)
    aff = (ws[0], ws[1], wb[0], wb[1])
    entry = ln_split._build(a, out, scale[0], shift[0], g, 1e-5, aff, sig_w=sig_w)
    reader, writer, _ = entry["kernels"]
    reader.common_runtime_args = [a.buffer_address(), scale[0].buffer_address(), shift[0].buffer_address(), ws[2], wb[2]]
    writer.common_runtime_args = [out.buffer_address()]
    ttnn.generic_op([a, scale[0], shift[0], out],
                    ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"]))
    return out

def main():
    dev = ttnn.open_device(device_id=0, trace_region_size=32 * 1024 * 1024)
    try:
        ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
        a_t = torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.5
        sc_t = torch.randn(1, 512, 36864, dtype=torch.bfloat16) * 0.5
        sh_t = torch.randn(1, 512, 36864, dtype=torch.bfloat16) * 0.5
        a_d = to_tt(a_t, dev, ttnn.DRAM_MEMORY_CONFIG)
        a_l = to_tt(a_t, dev, ttnn.L1_MEMORY_CONFIG)
        sc = to_tt(sc_t, dev); sh = to_tt(sh_t, dev)
        w_sc = (sc, 0, 768, None); w_sh = (sh, 0, 768, None)

        ref_g6 = ttnn.to_torch(adaln_custom(a_d, w_sc, w_sh, 6, ttnn.DRAM_MEMORY_CONFIG))
        got_l1 = ttnn.to_torch(adaln_custom(a_l, w_sc, w_sh, 6, ttnn.L1_MEMORY_CONFIG))
        got_g4 = ttnn.to_torch(adaln_custom(a_l, w_sc, w_sh, 4, ttnn.L1_MEMORY_CONFIG))
        a256_d = to_tt(a_t[:, :256, :].contiguous(), dev, ttnn.DRAM_MEMORY_CONFIG)
        sc256 = to_tt(sc_t[:, :256, :768].contiguous(), dev)
        sh256 = to_tt(sh_t[:, :256, :768].contiguous(), dev)
        r6_256 = ttnn.to_torch(adaln_custom(a256_d, (sc256, 0, 768, None), (sh256, 0, 768, None), 6, ttnn.DRAM_MEMORY_CONFIG))
        r8_256 = ttnn.to_torch(adaln_custom(a256_d, (sc256, 0, 768, None), (sh256, 0, 768, None), 8, ttnn.DRAM_MEMORY_CONFIG))
        diff68 = (r6_256 - r8_256).abs()
        print("ln_split parity:", {
            "g6_l1_eq": bool(torch.equal(ref_g6, got_l1)),
            "g4_vs_g6_eq": bool(torch.equal(ref_g6, got_g4)),
            "g4_vs_g6_n_diff": int((ref_g6 != got_g4).sum()),
            "g8_vs_g6_eq": bool(torch.equal(r6_256, r8_256)),
            "g8_vs_g6_n_diff": int((r6_256 != r8_256).sum()),
            "g8_vs_g6_max": float(diff68.max()),
        }, flush=True)

        w3_t = torch.randn(768, 4608, dtype=torch.bfloat16) * 0.04
        w3 = to_tt(w3_t, dev)
        c88 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})
        mc_bs = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1,
                                  ttnn.ShardSpec(c88, [64, 192], ttnn.ShardOrientation.ROW_MAJOR))
        bw3 = T._dit_fc123g_kb(2, 6, 24, T._transition_kb("fc1", 24), True, 2048, 2048, 2048)
        ref_fc = ttnn.to_torch(T._fc12g(a_d, w3, mc_bs, 2, 6, bw3, 8, 8, ckc, ttnn.bfloat16, products=3, defines={"FC12G_MUL_SFPU": "1"}))
        l1_fc = ttnn.to_torch(T._fc12g(a_l, w3, mc_bs, 2, 6, bw3, 8, 8, ckc, ttnn.bfloat16, products=3, defines={"FC12G_MUL_SFPU": "1"}))
        print("fc12g parity:", {"l1_eq": bool(torch.equal(ref_fc, l1_fc)), "bw3": bw3}, flush=True)

        o_l1 = to_tt(torch.randn(1, 512, 1024, dtype=torch.bfloat16), dev, ttnn.L1_MEMORY_CONFIG)
        g_l1 = to_tt(torch.randn(1, 512, 1024, dtype=torch.bfloat16), dev, ttnn.L1_MEMORY_CONFIG)

        wq_t = torch.randn(768, 3072, dtype=torch.bfloat16) * 0.04
        bq_t = torch.randn(1, 3072, dtype=torch.bfloat16) * 0.04
        wg_t = torch.randn(768, 1024, dtype=torch.bfloat16) * 0.04
        wqg_t = torch.cat([wq_t, wg_t], dim=-1).contiguous()
        bqg_t = torch.cat([bq_t, torch.zeros(1, 1024, dtype=torch.bfloat16)], dim=-1).contiguous()
        wq = to_tt(wq_t, dev); bq = to_tt(bq_t, dev); wg = to_tt(wg_t, dev)
        wqg = to_tt(wqg_t, dev); bqg = to_tt(bqg_t, dev)
        cg = ttnn.CoreGrid(y=10, x=11)
        ref_q = ttnn.to_torch(ttnn.linear(a_d, wq, bias=bq, compute_kernel_config=ckc, core_grid=cg, memory_config=ttnn.L1_MEMORY_CONFIG))
        ref_g = ttnn.to_torch(ttnn.linear(a_d, wg, compute_kernel_config=ckc, core_grid=cg, memory_config=ttnn.L1_MEMORY_CONFIG))
        for kb in (1, 2, 3, 4, 6, 8):
            pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(11, 8),
                in0_block_w=kb, out_subblock_h=2, out_subblock_w=2, out_block_h=2, out_block_w=12,
                per_core_M=2, per_core_N=12, transpose_mcast=False, fused_activation=None)
            try:
                out = ttnn.to_torch(ttnn.linear(a_l, wqg, bias=bqg, compute_kernel_config=ckc, program_config=pc, memory_config=ttnn.L1_MEMORY_CONFIG))
                print(f"qkvg 11x8 kb={kb}: q_eq={torch.equal(ref_q, out[...,:3072])} q_max={(ref_q-out[...,:3072]).abs().max():.4g} g_eq={torch.equal(ref_g, out[...,3072:])} g_max={(ref_g-out[...,3072:]).abs().max():.4g}", flush=True)
            except Exception as e:
                print(f"qkvg 11x8 kb={kb} ERR: {e}", flush=True)

        tmp_d = to_tt(a_t, dev, ttnn.DRAM_MEMORY_CONFIG)
        tmp_l = to_tt(a_t, dev, ttnn.L1_MEMORY_CONFIG)
        entry_dd = ln_split._build(a_d, tmp_d, sc, sh, 6, 1e-5, (36864//32, 16, 36864//32, 16), sig_w=True)
        entry_ll = ln_split._build(a_l, tmp_l, sc, sh, 6, 1e-5, (36864//32, 16, 36864//32, 16), sig_w=True)
        ttnn.deallocate(tmp_d); ttnn.deallocate(tmp_l)

        def run_e(e, a_in, out_mc):
            out = ttnn.allocate_tensor_on_device(a_in.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mc)
            r, w, _ = e["kernels"]
            r.common_runtime_args = [a_in.buffer_address(), sc.buffer_address(), sh.buffer_address(), 0, 0]
            w.common_runtime_args = [out.buffer_address()]
            ttnn.generic_op([a_in, sc, sh, out], ttnn.ProgramDescriptor(kernels=e["kernels"], semaphores=e["sems"], cbs=e["cbs"]))
            return out

        res = {}
        with clocksample.during(period=0.2) as clk:
            res["adaln_dd"] = bench_trace(dev, lambda: run_e(entry_dd, a_d, ttnn.DRAM_MEMORY_CONFIG))
            res["adaln_ll"] = bench_trace(dev, lambda: run_e(entry_ll, a_l, ttnn.L1_MEMORY_CONFIG))
            res["fc12g_d"]  = bench_trace(dev, lambda: T._fc12g(a_d, w3, mc_bs, 2, 6, bw3, 8, 8, ckc, ttnn.bfloat16, products=3, defines={"FC12G_MUL_SFPU": "1"}))
            res["fc12g_l"]  = bench_trace(dev, lambda: T._fc12g(a_l, w3, mc_bs, 2, 6, bw3, 8, 8, ckc, ttnn.bfloat16, products=3, defines={"FC12G_MUL_SFPU": "1"}))
            res["ew_mulsig"] = bench_trace(dev, lambda: dit_ew_f32.mul_sigmoid_inplace(o_l1, g_l1), dealloc=False)
        print("AICLK:", clk.summary())
        for k, v in res.items():
            print(f"  {k:12s}: med={v[0]:6.2f} us  min={v[1]:6.2f} us")
    finally:
        ttnn.close_device(dev)

if __name__ == "__main__":
    main()
