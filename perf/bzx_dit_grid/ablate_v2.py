#!/usr/bin/env python3
"""10-second ablation: where do the 4.34 us/block in v2 go vs ttnn.linear 1.76 us/block?"""
import sys, time, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "perf"))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import dit_mcast, mm2d_generic, tenstorrent as T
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
    for _ in range(25):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append((time.perf_counter() - t0) * 1e6 / n_ops)
    ttnn.release_trace(dev, tid)
    return round(st.median(ts), 3), round(min(ts), 3)

def main():
    dev = T.get_device()
    ckc_h2 = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)

    for name, K in [("o_proj", 1024), ("b_to_a", 1536)]:
        x_t = torch.randn(1, 512, K, dtype=torch.bfloat16) * 0.25
        w_t = torch.randn(K, 768, dtype=torch.bfloat16) * 0.05
        x_l1 = to_tt(x_t, dev, ttnn.L1_MEMORY_CONFIG)
        w_b8 = to_tt(w_t, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)

        # 1. mm2d_generic on 8x8 with BLOCK_SHARDED out (just to compare generic_op dispatch overhead)
        pc8 = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 8), in0_block_w=8,
            out_subblock_h=1, out_subblock_w=3, per_core_M=2, per_core_N=3,
            out_block_h=2, out_block_w=3, transpose_mcast=False, fuse_batch=True)
        cores8 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})
        mc_sh = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1,
                                  ttnn.ShardSpec(cores8, [64, 96], ttnn.ShardOrientation.ROW_MAJOR))
        def run_mm2d():
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 512, 768]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_sh)
            return mm2d_generic.generic_matmul_2d(dev, x_l1, w_b8, out, pc8, ckc_h2, key=("ablate", name))
        print(f"{name} mm2d_generic 8x8 sharded:", bench(dev, run_mm2d), flush=True)

        # 2. ttnn.linear 8x8 sharded vs L1 interleaved
        print(f"{name} ttnn.linear 8x8 sharded:", bench(dev, lambda: ttnn.linear(x_l1, w_b8, program_config=pc8, compute_kernel_config=ckc_h2, memory_config=mc_sh, dtype=ttnn.bfloat16)), flush=True)
        print(f"{name} ttnn.linear 8x8 L1 inter:", bench(dev, lambda: ttnn.linear(x_l1, w_b8, program_config=pc8, compute_kernel_config=ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, dtype=ttnn.bfloat16)), flush=True)

        # 3. Also test ttnn.linear with x in DRAM vs L1!
        x_dr = to_tt(x_t, dev, ttnn.DRAM_MEMORY_CONFIG)
        print(f"{name} ttnn.linear 8x8 x=DRAM:", bench(dev, lambda: ttnn.linear(x_dr, w_b8, program_config=pc8, compute_kernel_config=ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, dtype=ttnn.bfloat16)), flush=True)

        # 4. Test v2 with x=DRAM vs x=L1!
        res_l1 = to_tt(torch.randn(1, 512, 768, dtype=torch.bfloat16), dev, ttnn.L1_MEMORY_CONFIG)
        gate_l1 = to_tt(torch.sigmoid(torch.randn(1, 512, 12288, dtype=torch.bfloat16)), dev, ttnn.L1_MEMORY_CONFIG)
        gwin = (gate_l1, 768, 768, None)
        print(f"{name} v2 8x12 x=L1:", bench(dev, lambda: dit_mcast.matmul_gate_add_8x12v2(x_l1, w_b8, gwin, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, kb=8)), flush=True)
        print(f"{name} v2 8x12 x=DRAM:", bench(dev, lambda: dit_mcast.matmul_gate_add_8x12v2(x_dr, w_b8, gwin, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, kb=8)), flush=True)

        # 5. Test 8x8 pure matmul (no extra col, no epilogue) vs v2 with NO extra unicast (self-read col 11)
        ttnn.deallocate(x_l1); ttnn.deallocate(x_dr); ttnn.deallocate(w_b8); ttnn.deallocate(res_l1); ttnn.deallocate(gate_l1)

if __name__ == "__main__":
    main()
