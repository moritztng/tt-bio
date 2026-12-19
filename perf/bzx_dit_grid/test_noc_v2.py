#!/usr/bin/env python3
"""15-second factorial test: isolate linked=true NOC lock vs 2-sender vs 1-sender bulk in fc12g_b2a_8x12."""
import sys, time, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "perf"))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import dit_mcast, mm_gres, tenstorrent as T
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
    for _ in range(20):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append((time.perf_counter() - t0) * 1e6 / n_ops)
    ttnn.release_trace(dev, tid)
    return round(st.median(ts), 3), round(min(ts), 3)

# 1-sender writer (r=0 only) streaming into cb_w1_e/cb_w1_o (48t bulk) + cb_w2_e/cb_w2_o (48t bulk)
W_1SENDER_48 = Path(dit_mcast.K_FC12G_B2A_W).read_text().replace(
    "const bool is_odd  = (r_idx == 7);",
    "const bool is_odd  = false;"
)

# Actually write a clean 1-sender writer that uses r_idx==0 for ALL 6 blocks + 2 w2 blocks into cb_w1_e/o & cb_w2_e/o
W_1S_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT1 = get_compile_time_arg_val(0);
    constexpr uint32_t KB1 = get_compile_time_arg_val(1);
    constexpr uint32_t NB1 = get_compile_time_arg_val(2);
    constexpr uint32_t NT1_TOT = get_compile_time_arg_val(3);
    constexpr uint32_t NT2 = get_compile_time_arg_val(4);
    constexpr uint32_t W_BAND = get_compile_time_arg_val(5);
    constexpr uint32_t phys_x[12] = {
        get_compile_time_arg_val(6),  get_compile_time_arg_val(7),  get_compile_time_arg_val(8),
        get_compile_time_arg_val(9),  get_compile_time_arg_val(10), get_compile_time_arg_val(11),
        get_compile_time_arg_val(12), get_compile_time_arg_val(13), get_compile_time_arg_val(14),
        get_compile_time_arg_val(15), get_compile_time_arg_val(16), get_compile_time_arg_val(17),
    };
    constexpr uint32_t phys_y[9] = {
        get_compile_time_arg_val(18), get_compile_time_arg_val(19), get_compile_time_arg_val(20),
        get_compile_time_arg_val(21), get_compile_time_arg_val(22), get_compile_time_arg_val(23),
        get_compile_time_arg_val(24), get_compile_time_arg_val(25), get_compile_time_arg_val(26),
    };
    constexpr auto w1_args = TensorAccessorArgs<27>();
    constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    constexpr auto o_args  = TensorAccessorArgs<w2_args.next_compile_time_args_offset()>();

    const uint32_t w1_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w2_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t o_addr  = get_common_arg_val<uint32_t>(2);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t lx = 0, ly = 0;
    for (uint32_t i = 0; i < W_BAND; ++i) { if (phys_x[i] == mx) { lx = i; break; } }
    for (uint32_t i = 0; i < 9; ++i) { if (phys_y[i] == my) { ly = i; break; } }

    const uint32_t r_idx = (ly < 8) ? ly : lx;
    const uint32_t c_idx = (ly < 8) ? lx : 11;
    const uint32_t row0 = r_idx * 2, row1 = row0 + 1, n2_start = c_idx * 2;
    const bool is_sender = (r_idx == 0);

    const auto w1_acc = TensorAccessor(w1_args, w1_addr);
    const auto w2_acc = TensorAccessor(w2_args, w2_addr);
    const auto o_acc  = TensorAccessor(o_args,  o_addr);

    constexpr uint32_t cb_w1_e = tt::CBIndex::c_1;
    constexpr uint32_t cb_w1_o = tt::CBIndex::c_10;
    constexpr uint32_t cb_w2_e = tt::CBIndex::c_5;
    constexpr uint32_t cb_w2_o = tt::CBIndex::c_11;
    constexpr uint32_t cb_out  = tt::CBIndex::c_8;

    const uint32_t tb_w1 = get_tile_size(cb_w1_e);
    const uint32_t tb_w2 = get_tile_size(cb_w2_e);
    const uint32_t tb_o  = get_tile_size(cb_out);

    volatile tt_l1_ptr uint32_t* w_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* w_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    const uint32_t w_valid_addr = get_semaphore(3);

    const uint64_t mcast_e = is_sender
        ? ((c_idx < W_BAND)
            ? get_noc_multicast_addr(phys_x[c_idx], phys_y[1], phys_x[c_idx], phys_y[7], 0)
            : get_noc_multicast_addr(phys_x[1], phys_y[8], phys_x[7], phys_y[8], 0)) : 0;
    const uint64_t w_ready_noc = !is_sender
        ? ((c_idx < W_BAND)
            ? get_noc_addr(phys_x[c_idx], phys_y[0], get_semaphore(2))
            : get_noc_addr(phys_x[0], phys_y[8], get_semaphore(2))) : 0;
    if (is_sender) *w_valid = 1;

    const uint32_t w1_blk_bytes = 48 * tb_w1;
    for (uint32_t blk = 0; blk < 6; ++blk) {
        const uint32_t cb = (blk & 1) ? cb_w1_o : cb_w1_e;
        cb_reserve_back(cb, 48);
        if (is_sender) {
            const uint32_t ptr = get_write_ptr(cb);
            uint32_t p = ptr, tile_id = c_idx * 12 + blk * 2;
            for (uint32_t k = 0; k < KT1; ++k) {
                noc_async_read_page(tile_id, w1_acc, p);
                noc_async_read_page(tile_id + 1, w1_acc, p + tb_w1);
                p += 2 * tb_w1; tile_id += NT1_TOT;
            }
            noc_async_read_barrier();
            noc_semaphore_wait(w_ready, 7);
            noc_semaphore_set(w_ready, 0);
            noc_async_write_multicast(ptr, mcast_e | ptr, w1_blk_bytes, 7, true);
            noc_semaphore_set_multicast(w_valid_addr, mcast_e | w_valid_addr, 7, false);
        } else {
            noc_semaphore_set(w_valid, 0);
            noc_semaphore_inc(w_ready_noc, 1);
            noc_semaphore_wait(w_valid, 1);
        }
        cb_push_back(cb, 48);
    }

    const uint32_t w2_blk_bytes = 48 * tb_w2;
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t cb = half ? cb_w2_o : cb_w2_e;
        cb_reserve_back(cb, 48);
        if (is_sender) {
            const uint32_t ptr = get_write_ptr(cb);
            uint32_t p = ptr, tile_id = (half * 24) * NT2 + n2_start;
            for (uint32_t k = 0; k < 24; ++k) {
                noc_async_read_page(tile_id, w2_acc, p);
                noc_async_read_page(tile_id + 1, w2_acc, p + tb_w2);
                p += 2 * tb_w2; tile_id += NT2;
            }
            noc_async_read_barrier();
            noc_semaphore_wait(w_ready, 7);
            noc_semaphore_set(w_ready, 0);
            noc_async_write_multicast(ptr, mcast_e | ptr, w2_blk_bytes, 7, true);
            noc_semaphore_set_multicast(w_valid_addr, mcast_e | w_valid_addr, 7, false);
        } else {
            noc_semaphore_set(w_valid, 0);
            noc_semaphore_inc(w_ready_noc, 1);
            noc_semaphore_wait(w_valid, 1);
        }
        cb_push_back(cb, 48);
    }

    cb_wait_front(cb_out, 4);
    const uint32_t ro = get_read_ptr(cb_out);
    noc_async_write_page(row0 * NT2 + n2_start,     o_acc, ro);
    noc_async_write_page(row0 * NT2 + n2_start + 1, o_acc, ro + tb_o);
    noc_async_write_page(row1 * NT2 + n2_start,     o_acc, ro + 2 * tb_o);
    noc_async_write_page(row1 * NT2 + n2_start + 1, o_acc, ro + 3 * tb_o);
    noc_async_write_barrier();
    cb_pop_front(cb_out, 4);
}
"""

def run_custom(dev, a, w3_12, w_ba, gwin, resid, ckc, r_src, w_src, c_defs):
    gs = dev.compute_with_storage_grid_size()
    w_band = 12 if int(gs.x) >= 12 else 11
    phys_x = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(ix, 0)).x) for ix in range(w_band)] + ([0] if w_band == 11 else [])
    phys_y = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(0, iy)).y) for iy in range(9)]
    all_crs = ttnn.CoreRangeSet([
        ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 7)),
        ttnn.CoreRange(ttnn.CoreCoord(0, 8), ttnn.CoreCoord(7, 8)),
    ])
    gate_t, g_off_el, _ = gwin[0], int(gwin[1]), int(gwin[2])
    g_col_off, g_stride = g_off_el // 32, int(gate_t.padded_shape[-1]) // 32
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, resid.memory_config())
    fid, approx, fp32, dst_full = ckc_args(ckc)
    a_ts, w1_ts, w2_ts, g_ts, r_ts, o_ts, f32_ts = tuple(tile_bytes(t.dtype) for t in (a, w3_12, w_ba, gate_t, resid, out)) + (tile_bytes(ttnn.float32),)
    cbs = [
        dit_mcast._cb(0, all_crs, a.dtype, a_ts, 48 * a_ts),
        dit_mcast._cb(1, all_crs, w3_12.dtype, w1_ts, 96 * w1_ts),
        dit_mcast._cb(2, all_crs, a.dtype, a_ts, 8 * a_ts),
        dit_mcast._cb(3, all_crs, a.dtype, a_ts, 8 * a_ts),
        dit_mcast._cb(4, all_crs, a.dtype, a_ts, 96 * a_ts),
        dit_mcast._cb(5, all_crs, w_ba.dtype, w2_ts, 48 * w2_ts),
        dit_mcast._cb(6, all_crs, gate_t.dtype, g_ts, 4 * g_ts),
        dit_mcast._cb(7, all_crs, resid.dtype, r_ts, 4 * r_ts),
        dit_mcast._cb(8, all_crs, out.dtype, o_ts, 4 * o_ts),
        dit_mcast._cb(9, all_crs, ttnn.float32, f32_ts, 4 * f32_ts),
        dit_mcast._cb(10, all_crs, w3_12.dtype, w1_ts, 96 * w1_ts),
        dit_mcast._cb(11, all_crs, w_ba.dtype, w2_ts, 48 * w2_ts),
        dit_mcast._cb(12, all_crs, ttnn.bfloat16, 2048, 2048),
        dit_mcast._cb(13, all_crs, gate_t.dtype, g_ts, 4 * g_ts),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(7)]
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    r_ct = [24, 8, 3, 24, g_stride, w_band] + phys_x + phys_y + ta(a) + ta(gate_t) + ta(resid)
    w_ct = [24, 8, 3, 144, 24, w_band] + phys_x + phys_y + ta(w3_12) + ta(w_ba) + ta(out)
    ST = ttnn.KernelDescriptor.SourceType.SOURCE_CODE
    k_r = ttnn.KernelDescriptor(kernel_source=r_src, source_type=ST, core_ranges=all_crs, compile_time_args=r_ct,
        common_runtime_args=[a.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_col_off],
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1))
    k_w = ttnn.KernelDescriptor(kernel_source=w_src, source_type=ST, core_ranges=all_crs, compile_time_args=w_ct,
        common_runtime_args=[w3_12.buffer_address(), w_ba.buffer_address(), out.buffer_address()],
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0))
    k_c = ttnn.KernelDescriptor(kernel_source=dit_mcast.K_FC12G_B2A_C, core_ranges=all_crs, compile_time_args=[8, 3], defines=c_defs,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full))
    prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w, k_c], cbs=cbs, semaphores=sems)
    return ttnn.generic_op([a, w3_12, w_ba, gate_t, resid, out], prog)

def main():
    dev = T.get_device()
    ckc_h2 = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)

    # First check b_to_a standalone with sig_gate=True!
    xb_l1 = to_tt(torch.randn(1, 512, 1536, dtype=torch.bfloat16) * 0.25, dev, ttnn.L1_MEMORY_CONFIG)
    w_ba = to_tt(torch.randn(1536, 768, dtype=torch.bfloat16) * 0.05, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
    res_l1 = to_tt(torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.5, dev, ttnn.L1_MEMORY_CONFIG)
    graw_l1 = to_tt(torch.randn(1, 512, 12288, dtype=torch.bfloat16) * 0.7, dev, ttnn.L1_MEMORY_CONFIG)
    gwin = (graw_l1, 768, 768, None)
    blk8 = (2, 4, 3, 1, 3)
    print("=== b_to_a standalone sig=True ===", flush=True)
    print("  base mm_gres 8x8 sig=True :", bench(dev, lambda: mm_gres.matmul_gate_add(xb_l1, w_ba, None, gwin, res_l1, blk8, (8, 8), ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, transpose=True, sig_gate=True)), flush=True)
    print("  8x12v3 kb=4      sig=True :", bench(dev, lambda: dit_mcast.matmul_gate_add_8x12v3(xb_l1, w_ba, gwin, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, kb=4, sig_gate=True)), flush=True)
    ttnn.deallocate(xb_l1)

    a_l1 = to_tt(torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.25, dev, ttnn.L1_MEMORY_CONFIG)
    w_gt = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
    w_sw = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
    w_ab = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
    w3_12 = to_tt(dit_mcast.interleave_w3_8x12(w_gt, w_sw, w_ab), dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)

    r_v2 = Path(dit_mcast.K_FC12G_B2A_R).read_text()
    w_v2 = Path(dit_mcast.K_FC12G_B2A_W).read_text()

    # Non-linked reader: send data with linked=false, write_barrier, then flag with linked=false!
    r_nolink = r_v2.replace(
        "noc_async_write_multicast(src_ptr, ml | dst_ptr, nbytes, c_idx, send_flag);\n            if (send_flag) {\n                noc_semaphore_set_multicast(const_one_addr, ml | flag_addr, c_idx, false);\n            }",
        "noc_async_write_multicast(src_ptr, ml | dst_ptr, nbytes, c_idx, false);"
    ).replace(
        "noc_async_write_multicast(src_ptr, mr | dst_ptr, nbytes, nr, send_flag);\n            if (send_flag) {\n                noc_semaphore_set_multicast(const_one_addr, mr | flag_addr, nr, false);\n            }",
        "noc_async_write_multicast(src_ptr, mr | dst_ptr, nbytes, nr, false);"
    ).replace(
        "noc_async_write(src_ptr, ex_noc | dst_ptr, nbytes);\n            if (send_flag) {\n                noc_semaphore_set_remote(const_one_addr, ex_noc | flag_addr);\n            }",
        "noc_async_write(src_ptr, ex_noc | dst_ptr, nbytes);"
    ).replace(
        "noc_async_write_multicast(src_ptr, mall | dst_ptr, nbytes, 11, send_flag);\n        if (send_flag) {\n            noc_semaphore_set_multicast(const_one_addr, mall | flag_addr, 11, false);\n        }",
        "noc_async_write_multicast(src_ptr, mall | dst_ptr, nbytes, 11, false);"
    ).replace(
        "noc_async_read(self_noc | src_ptr, dst_ptr, nbytes);",
        """noc_async_read(self_noc | src_ptr, dst_ptr, nbytes);
    if (send_flag) {
        noc_async_write_barrier();
        if (c_idx < W_BAND) {
            if (c_idx > 0) noc_semaphore_set_multicast(const_one_addr, get_noc_multicast_addr(phys_x[c_idx - 1], ry, phys_x[0], ry, 0) | flag_addr, c_idx, false);
            if (c_idx + 1 < W_BAND) noc_semaphore_set_multicast(const_one_addr, get_noc_multicast_addr(phys_x[W_BAND - 1], ry, phys_x[c_idx + 1], ry, 0) | flag_addr, W_BAND - 1 - c_idx, false);
            if (W_BAND == 11) noc_semaphore_set_remote(const_one_addr, ex_noc | flag_addr);
        } else {
            noc_semaphore_set_multicast(const_one_addr, get_noc_multicast_addr(phys_x[10], ry, phys_x[0], ry, 0) | flag_addr, 11, false);
        }
    }"""
    )

    # Non-linked 2-sender writer
    w_2s_nolink = w_v2.replace(
        "noc_async_write_multicast(ptr, mcast_e | ptr, w1_blk_bytes, 7, true);",
        "noc_async_write_multicast(ptr, mcast_e | ptr, w1_blk_bytes, 7, false); noc_async_write_barrier();"
    ).replace(
        "noc_async_write_multicast(ptr, mcast_o | ptr, w1_blk_bytes, 7, true);",
        "noc_async_write_multicast(ptr, mcast_o | ptr, w1_blk_bytes, 7, false); noc_async_write_barrier();"
    ).replace(
        "noc_async_write_multicast(ptr, mcast_e | ptr, w2_blk_bytes, 7, true);",
        "noc_async_write_multicast(ptr, mcast_e | ptr, w2_blk_bytes, 7, false); noc_async_write_barrier();"
    ).replace(
        "noc_async_write_multicast(ptr, mcast_o | ptr, w2_blk_bytes, 7, true);",
        "noc_async_write_multicast(ptr, mcast_o | ptr, w2_blk_bytes, 7, false); noc_async_write_barrier();"
    )

    # Verify parity of r_nolink + W_1S_SRC first!
    c_defs_ex = [("FC12G_EXACT_PARTIALS", "1"), ("MM_GRES_SIG", "1")]
    c_defs_f32 = [("MM_GRES_SIG", "1")]
    ref = dit_mcast.fc12g_b2a_8x12(a_l1, w3_12, w_ba, gwin, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, exact_partials=True, sig_gate=True)
    ref_t = ttnn.to_torch(ref)

    print("=== fc12g_b2a NOC factorial (exact sig=True) ===", flush=True)
    for tag, rs, ws, cd in [
        ("v2_2s_link   (exact)", r_v2, w_v2, c_defs_ex),
        ("2s_rnolink   (exact)", r_nolink, w_v2, c_defs_ex),
        ("2s_bothnolink(exact)", r_nolink, w_2s_nolink, c_defs_ex),
        ("1s_rlink     (exact)", r_v2, W_1S_SRC, c_defs_ex),
        ("1s_rnolink   (exact)", r_nolink, W_1S_SRC, c_defs_ex),
        ("1s_rnolink   (f32)  ", r_nolink, W_1S_SRC, c_defs_f32),
        ("2s_bothnolink(f32)  ", r_nolink, w_2s_nolink, c_defs_f32),
    ]:
        o = run_custom(dev, a_l1, w3_12, w_ba, gwin, res_l1, ckc_h2, rs, ws, cd)
        eq = torch.equal(ttnn.to_torch(o), ref_t)
        ttnn.deallocate(o)
        tm = bench(dev, lambda rs=rs, ws=ws, cd=cd: run_custom(dev, a_l1, w3_12, w_ba, gwin, res_l1, ckc_h2, rs, ws, cd))
        print(f"  {tag}: {tm} eq={eq}", flush=True)

if __name__ == "__main__":
    main()
