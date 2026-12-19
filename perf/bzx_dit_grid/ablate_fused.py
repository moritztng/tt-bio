#!/usr/bin/env python3
"""Decompose fc12g_b2a_8x12 (Stage 1 vs Stage 2 vs DRAM vs mcast vs compute) + o_proj kb sweep."""
import sys, time, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "perf"))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn, clocksample
from tt_bio import dit_mcast, tenstorrent as T
from tt_bio.mm_generic import ckc_args, tile_bytes

torch.manual_seed(42)

def to_tt(t, dev, mc=ttnn.DRAM_MEMORY_CONFIG, dt=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)

def bench(dev, fn, n_ops=64):
    o = fn(); ttnn.synchronize_device(dev); ttnn.deallocate(o)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(n_ops):
        o = fn(); ttnn.deallocate(o)
    ttnn.end_trace_capture(dev, tid, cq_id=0); ttnn.synchronize_device(dev)
    for _ in range(4): ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    ts = []
    with clocksample.during(period=0.2) as clk:
        t0a = time.perf_counter()
        while len(ts) < 15 or (time.perf_counter() - t0a) < 0.35:
            t0 = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            ts.append((time.perf_counter() - t0) * 1e6 / n_ops)
    s = clk.summary().get(0, {})
    ttnn.release_trace(dev, tid)
    return round(st.median(ts), 3), round(min(ts), 3), s.get("med", 0)

def run_abl(dev, a, w3_12, w_ba, gwin, resid, ckc, defs):
    r_src = Path(dit_mcast.K_FC12G_B2A_R).read_text()
    w_src = Path(dit_mcast.K_FC12G_B2A_W).read_text()
    c_src = Path(dit_mcast.K_FC12G_B2A_C).read_text()

    if "SKIP_A" in defs:
        r_src = r_src.replace("if (s1_role != 0) {", "if (0) {").replace("} else {\n            noc_semaphore_set(s1_valid", "} else if (0) {\n            noc_semaphore_set(s1_valid")
    if "SKIP_S2_BMCAST" in defs:
        r_src = r_src.replace("if (c_idx == step) {", "if (0) {").replace("} else {\n            const uint32_t sx", "} else if (0) {\n            const uint32_t sx")
    if "SKIP_W1" in defs:
        w_src = w_src.replace("if (is_sender) {\n                const uint32_t ptr = get_write_ptr(cb_w1);", "if (0) {\n                const uint32_t ptr = get_write_ptr(cb_w1);").replace("} else {\n                noc_semaphore_set(w_valid, 0);\n                noc_semaphore_inc(sready_noc, 1);\n                noc_semaphore_wait(w_valid, 1);\n            }\n            cb_push_back(cb_w1", "} else if (0) {\n                noc_semaphore_set(w_valid, 0);\n                noc_semaphore_inc(sready_noc, 1);\n                noc_semaphore_wait(w_valid, 1);\n            }\n            cb_push_back(cb_w1")
    if "SKIP_W2" in defs:
        w_src = w_src.replace("if (is_sender) {\n            const uint32_t ptr = get_write_ptr(cb_w2);", "if (0) {\n            const uint32_t ptr = get_write_ptr(cb_w2);").replace("} else {\n            noc_semaphore_set(w_valid, 0);\n            noc_semaphore_inc(sready_noc, 1);\n            noc_semaphore_wait(w_valid, 1);\n        }\n        cb_push_back(cb_w2", "} else if (0) {\n            noc_semaphore_set(w_valid, 0);\n            noc_semaphore_inc(sready_noc, 1);\n            noc_semaphore_wait(w_valid, 1);\n        }\n        cb_push_back(cb_w2")
    if "SKIP_S1_C" in defs:
        c_src = c_src.replace("for (uint32_t k = 0; k < KB1; ++k) {\n                matmul_block(cb_a", "for (uint32_t k = 0; k < 0; ++k) {\n                matmul_block(cb_a")
        c_src = c_src.replace("for (uint32_t k = 0; k < KB1; ++k) {\n                        matmul_block(cb_a", "for (uint32_t k = 0; k < 0; ++k) {\n                        matmul_block(cb_a")
    if "SKIP_S2_C" in defs:
        c_src = c_src.replace("matmul_block(cb_b_mcast, cb_w2,", "// matmul_block(cb_b_mcast, cb_w2,")

    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    w_band = 12 if gx >= 12 else 11
    phys_x = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(ix, 0)).x) for ix in range(w_band)] + ([0] if w_band == 11 else [])
    phys_y = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(0, iy)).y) for iy in range(9)]
    all_crs = ttnn.CoreRangeSet([
        ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 7)),
        ttnn.CoreRange(ttnn.CoreCoord(0, 8), ttnn.CoreCoord(7, 8)),
    ])
    gate_t, g_off_el, _ = gwin[0], int(gwin[1]), int(gwin[2])
    g_col_off = g_off_el // 32
    g_stride = int(gate_t.padded_shape[-1]) // 32
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, resid.memory_config())
    fid, approx, fp32, dst_full = ckc_args(ckc)
    a_ts, w1_ts, w2_ts, g_ts, r_ts, o_ts, f32_ts = tuple(tile_bytes(t.dtype) for t in (a, w3_12, w_ba, gate_t, resid, out)) + (tile_bytes(ttnn.float32),)
    cbs = [
        dit_mcast._cb(0, all_crs, a.dtype, a_ts, 48 * a_ts),
        dit_mcast._cb(1, all_crs, w3_12.dtype, w1_ts, 96 * w1_ts),
        dit_mcast._cb(2, all_crs, a.dtype, a_ts, 8 * a_ts),
        dit_mcast._cb(3, all_crs, a.dtype, a_ts, 8 * a_ts),
        dit_mcast._cb(4, all_crs, a.dtype, a_ts, 16 * a_ts),
        dit_mcast._cb(5, all_crs, w_ba.dtype, w2_ts, 16 * w2_ts),
        dit_mcast._cb(6, all_crs, gate_t.dtype, g_ts, 4 * g_ts),
        dit_mcast._cb(7, all_crs, resid.dtype, r_ts, 4 * r_ts),
        dit_mcast._cb(8, all_crs, out.dtype, o_ts, 4 * o_ts),
        dit_mcast._cb(9, all_crs, ttnn.float32, f32_ts, 4 * f32_ts),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(7)]
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    r_ct = [24, 8, 3, 24, g_stride, w_band] + phys_x + phys_y + ta(a) + ta(gate_t) + ta(resid)
    w_ct = [24, 8, 3, 144, 24, w_band] + phys_x + phys_y + ta(w3_12) + ta(w_ba) + ta(out)
    c_defs = [("FC12G_EXACT_PARTIALS", "1")] if "EXACT" in defs else []
    ST = ttnn.KernelDescriptor.SourceType.SOURCE_CODE
    k_r = ttnn.KernelDescriptor(kernel_source=r_src, source_type=ST, core_ranges=all_crs, compile_time_args=r_ct,
        common_runtime_args=[a.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_col_off],
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1))
    k_w = ttnn.KernelDescriptor(kernel_source=w_src, source_type=ST, core_ranges=all_crs, compile_time_args=w_ct,
        common_runtime_args=[w3_12.buffer_address(), w_ba.buffer_address(), out.buffer_address()],
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0))
    k_c = ttnn.KernelDescriptor(kernel_source=c_src, source_type=ST, core_ranges=all_crs, compile_time_args=[8, 3], defines=c_defs,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full))
    prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w, k_c], cbs=cbs, semaphores=sems)
    return ttnn.generic_op([a, w3_12, w_ba, gate_t, resid, out], prog)

def main():
    dev = T.get_device()
    ckc_h2 = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    a_l1 = to_tt(torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.25, dev, ttnn.L1_MEMORY_CONFIG)
    w_gt = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
    w_sw = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
    w_ab = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
    w3_12 = to_tt(dit_mcast.interleave_w3_8x12(w_gt, w_sw, w_ab), dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
    w_ba = to_tt(torch.randn(1536, 768, dtype=torch.bfloat16) * 0.05, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
    res_l1 = to_tt(torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.5, dev, ttnn.L1_MEMORY_CONFIG)
    gate_l1 = to_tt(torch.sigmoid(torch.randn(1, 512, 12288, dtype=torch.bfloat16) * 0.5), dev, ttnn.L1_MEMORY_CONFIG)
    gwin = (gate_l1, 768, 768, None)

    print("=== fc12g_b2a_8x12 ablation (med, min, aiclk) ===", flush=True)
    for name, defs in [
        ("full_exact", ("EXACT",)),
        ("full_f32", ()),
        ("no_w1_dram", ("SKIP_W1",)),
        ("no_w2_dram", ("SKIP_W2",)),
        ("no_w1_w2_dram", ("SKIP_W1", "SKIP_W2")),
        ("no_s2_bmcast", ("SKIP_S2_BMCAST",)),
        ("no_s2_all", ("SKIP_W2", "SKIP_S2_BMCAST", "SKIP_S2_C")),
        ("no_s1_compute", ("SKIP_S1_C",)),
        ("no_s1_dram_c", ("SKIP_W1", "SKIP_A", "SKIP_S1_C")),
        ("no_dataflow_only_c", ("SKIP_A", "SKIP_W1", "SKIP_W2", "SKIP_S2_BMCAST")),
    ]:
        print(f"  {name:20s}: {bench(dev, lambda d=defs: run_abl(dev, a_l1, w3_12, w_ba, gwin, res_l1, ckc_h2, d))}", flush=True)

    print("=== o_proj & b_to_a 8x12v3 kb sweep ===", flush=True)
    xo_l1 = to_tt(torch.randn(1, 512, 1024, dtype=torch.bfloat16) * 0.25, dev, ttnn.L1_MEMORY_CONFIG)
    wo_b8 = to_tt(torch.randn(1024, 768, dtype=torch.bfloat16) * 0.05, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
    for kb in (2, 4, 8):
        print(f"  o_proj kb={kb}: {bench(dev, lambda kb=kb: dit_mcast.matmul_gate_add_8x12v3(xo_l1, wo_b8, gwin, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, kb=kb))}", flush=True)
    xb_l1 = to_tt(torch.randn(1, 512, 1536, dtype=torch.bfloat16) * 0.25, dev, ttnn.L1_MEMORY_CONFIG)
    for kb in (2, 4, 8):
        print(f"  b_to_a kb={kb}: {bench(dev, lambda kb=kb: dit_mcast.matmul_gate_add_8x12v3(xb_l1, w_ba, gwin, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, kb=kb))}", flush=True)

if __name__ == "__main__":
    main()
