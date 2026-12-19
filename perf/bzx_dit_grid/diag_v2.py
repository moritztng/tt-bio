#!/usr/bin/env python3
"""Diagnostic: compare v2 vs ttnn.linear 2d_8x8_kb8, self-read col11 (no extra unicast), and NOC swap."""
import sys, time, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "perf"))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn, clocksample
from tt_bio import dit_mcast, mm_gres, mm2d_generic, tenstorrent as T
torch.manual_seed(42)

def to_tt(t, dev, mc=ttnn.DRAM_MEMORY_CONFIG, dt=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

def bench(dev, fn, n_ops=128):
    o = fn(); ttnn.synchronize_device(dev); ttnn.deallocate(o)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(n_ops):
        o = fn(); ttnn.deallocate(o)
    ttnn.end_trace_capture(dev, tid, cq_id=0); ttnn.synchronize_device(dev)
    for _ in range(4): ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    ts = []
    with clocksample.during(period=0.2) as clk:
        t0a = time.perf_counter()
        while len(ts) < 20 or (time.perf_counter() - t0a) < 0.5:
            t0 = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            ts.append((time.perf_counter() - t0) * 1e6 / n_ops)
    s = clk.summary().get(0, {})
    ttnn.release_trace(dev, tid)
    return round(st.median(ts), 3), round(min(ts), 3), s

def main():
    dev = T.get_device()
    ckc_h2 = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    res_t = torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.5
    gate_t = torch.sigmoid(torch.randn(1, 512, 12288, dtype=torch.bfloat16) * 0.5)
    resid_l1 = to_tt(res_t, dev, ttnn.L1_MEMORY_CONFIG)
    gate_l1 = to_tt(gate_t, dev, ttnn.L1_MEMORY_CONFIG)
    gwin = (gate_l1, 768, 768, None)

    for name, K in [("o_proj", 1024), ("b_to_a", 1536)]:
        x_t = torch.randn(1, 512, K, dtype=torch.bfloat16) * 0.25
        w_t = torch.randn(K, 768, dtype=torch.bfloat16) * 0.05
        x_l1 = to_tt(x_t, dev, ttnn.L1_MEMORY_CONFIG)
        w_b8 = to_tt(w_t, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)

        pc8 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 8), in0_block_w=8,
            out_subblock_h=1, out_subblock_w=3, per_core_M=2, per_core_N=3, transpose_mcast=False, fuse_batch=True)
        print(f"{name} ttnn.linear 8x8 kb8:", bench(dev, lambda: ttnn.linear(x_l1, w_b8, program_config=pc8, compute_kernel_config=ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, dtype=ttnn.bfloat16)), flush=True)

        pc8_4 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 8), in0_block_w=4,
            out_subblock_h=1, out_subblock_w=3, per_core_M=2, per_core_N=3, transpose_mcast=False, fuse_batch=True)
        print(f"{name} ttnn.linear 8x8 kb4:", bench(dev, lambda: ttnn.linear(x_l1, w_b8, program_config=pc8_4, compute_kernel_config=ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, dtype=ttnn.bfloat16)), flush=True)

        # Print physical coords of logical (0..10, 0) and (0, 0..8)
        if name == "o_proj":
            print("phys row 0:", [(x, int(dev.worker_core_from_logical_core(ttnn.CoreCoord(x,0)).x), int(dev.worker_core_from_logical_core(ttnn.CoreCoord(x,0)).y)) for x in range(11)])
            print("phys col 0:", [(y, int(dev.worker_core_from_logical_core(ttnn.CoreCoord(0,y)).x), int(dev.worker_core_from_logical_core(ttnn.CoreCoord(0,y)).y)) for y in range(10)])

        ttnn.deallocate(x_l1); ttnn.deallocate(w_b8)

if __name__ == "__main__":
    main()
