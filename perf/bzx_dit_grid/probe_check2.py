#!/usr/bin/env python3
"""Quick clocked check: clocksample keys, fixed-chain mm_gres, ttnn.linear multicast ref, token SDPA LoFi."""
from __future__ import annotations
import json, statistics as st, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import torch, ttnn, clocksample
from tt_bio import mm_generic as MG, mm_gres, sdpa_generic, tenstorrent as T

torch.manual_seed(42)

def to_tt(t, dev, mc=ttnn.DRAM_MEMORY_CONFIG, dt=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

def bench_trace(dev, fn, n_ops=64, rounds=12):
    out = fn()
    ttnn.synchronize_device(dev)
    if out is not None: ttnn.deallocate(out)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(n_ops):
        o = fn()
        if o is not None: ttnn.deallocate(o)
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.synchronize_device(dev)
    for _ in range(4):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    times = []
    with clocksample.during(period=0.1) as clk:
        t_start = time.perf_counter()
        while len(times) < rounds or (time.perf_counter() - t_start) < 0.35:
            t0 = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            times.append((time.perf_counter() - t0) * 1e6 / n_ops)
    summ = clk.summary()
    ttnn.release_trace(dev, tid)
    return {"med_us": round(st.median(times), 3), "min_us": round(min(times), 3), "clk": summ}

def rel_rms(got, ref):
    g = got.float(); r = ref.float()
    return float((g - r).pow(2).mean().sqrt() / (r.pow(2).mean().sqrt() + 1e-12))

def main():
    dev = T.get_device()
    ckc_h2 = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    ckc_lo = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)

    res_t = torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.5
    gate_t = torch.sigmoid(torch.randn(1, 512, 12288, dtype=torch.bfloat16) * 0.5)
    resid_l1 = to_tt(res_t, dev, ttnn.L1_MEMORY_CONFIG)
    gate_l1 = to_tt(gate_t, dev, ttnn.L1_MEMORY_CONFIG)
    gwin = (gate_l1, 0, 768, None)

    for name, K in [("b_to_a", 1536), ("o_proj", 1024)]:
        x_t = torch.randn(1, 512, K, dtype=torch.bfloat16) * 0.25
        w_t = torch.randn(K, 768, dtype=torch.bfloat16) * 0.05
        x_l1 = to_tt(x_t, dev, ttnn.L1_MEMORY_CONFIG)
        w_b8 = to_tt(w_t, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
        w_b4 = to_tt(w_t, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat4_b)

        # Real mm_gres with HiFi2/LoFi, b8/b4
        for tag, wv, ckc in [("h2_b8", w_b8, ckc_h2), ("lo_b8", w_b8, ckc_lo), ("h2_b4", w_b4, ckc_h2), ("lo_b4", w_b4, ckc_lo)]:
            r = bench_trace(dev, lambda wv=wv, ckc=ckc: mm_gres.matmul_gate_add(
                x_l1, wv, None, gwin, resid_l1, (2,4,3,1,3), (8,8), ckc,
                memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True))
            print(f"{name} mm_gres 8x8 {tag}: {r}", flush=True)

        # Stock ttnn.linear 2D mcast (just matmul, no epilogue) to see multicast reference speed
        for tag, pc in [
            ("2d_8x8_kb4", ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(8, 8), in0_block_w=4,
                out_subblock_h=1, out_subblock_w=3, per_core_M=2, per_core_N=3, transpose_mcast=False, fuse_batch=True)),
            ("2d_8x8_kb8", ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(8, 8), in0_block_w=8,
                out_subblock_h=1, out_subblock_w=3, per_core_M=2, per_core_N=3, transpose_mcast=False, fuse_batch=True)),
            ("auto_11x10", None),
        ]:
            if pc is not None:
                r = bench_trace(dev, lambda pc=pc: ttnn.linear(
                    x_l1, w_b8, program_config=pc, compute_kernel_config=ckc_h2,
                    memory_config=ttnn.L1_MEMORY_CONFIG, dtype=ttnn.bfloat16))
            else:
                r = bench_trace(dev, lambda: ttnn.linear(
                    x_l1, w_b8, core_grid=ttnn.CoreGrid(y=10, x=11), compute_kernel_config=ckc_h2,
                    memory_config=ttnn.L1_MEMORY_CONFIG, dtype=ttnn.bfloat16))
            print(f"{name} ttnn.linear {tag}: {r}", flush=True)
        ttnn.deallocate(x_l1); ttnn.deallocate(w_b8); ttnn.deallocate(w_b4)

    # Token SDPA HiFi2 vs LoFi
    print("\n=== Token SDPA HiFi2 vs LoFi ===", flush=True)
    qkv_t = torch.randn(1, 512, 3072, dtype=torch.bfloat16) * 0.25
    bias_t = torch.randn(1, 16, 512, 512, dtype=torch.bfloat16) * 0.25
    qkv_l1 = to_tt(qkv_t, dev, ttnn.L1_MEMORY_CONFIG)
    bias_b8 = to_tt(bias_t, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
    for tag, ckc in [("HiFi2", ckc_h2), ("LoFi", ckc_lo)]:
        try:
            r = bench_trace(dev, lambda ckc=ckc: sdpa_generic.sdpa_qkv_fused(
                qkv_l1, 16, 64, scale=64**-0.5, mask=bias_b8,
                q_chunk=128, k_chunk=512, compute_kernel_config=ckc,
                memory_config=ttnn.L1_MEMORY_CONFIG, no_q_subblock_push=True, reader_barrier_t=8))
            print(f"token SDPA {tag}: {r}", flush=True)
        except Exception as e:
            print(f"token SDPA {tag}: ERR {e}", flush=True)

if __name__ == "__main__":
    main()
