#!/usr/bin/env python3
"""Pinpoint the exact microseconds in 8x12v2: self-read col11, skip in0, skip in1, skip epilogue, and 8x8 comparison."""
import sys, time, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import dit_mcast, tenstorrent as T
from tt_bio.mm_generic import ckc_args, tile_bytes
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
    return round(st.median(ts), 3)

# Build a parameterized 8x12v2 test with:
# - self_col11: col 11 reads its own in0 directly (ZERO extra unicast on in0_sender!)
# - in0_noc0: swap in0 to NOC_0 (sender at c=0 -> mcast 1..10) and in1 to NOC_1 (sender at r=7 -> mcast 0..6)
# - use_flushed: add noc_async_writes_flushed() vs not
# - unlinked: linked=false on multicast
IN0_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KB = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t G_STRIDE = get_compile_time_arg_val(4);
    constexpr uint32_t ROLE = get_compile_time_arg_val(5); // 0=recv, 1=sender, 2=self-reader
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto r_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t r_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t g_col_off = get_common_arg_val<uint32_t>(3);

    uint32_t a = 0;
    const uint32_t row0 = get_arg_val<uint32_t>(a++);
    const uint32_t n_start = get_arg_val<uint32_t>(a++);
    const uint32_t sx = get_arg_val<uint32_t>(a++);
    const uint32_t sy = get_arg_val<uint32_t>(a++);
    const uint32_t rx1 = get_arg_val<uint32_t>(a++);
    const uint32_t ry1 = get_arg_val<uint32_t>(a++);
    const uint32_t nd = get_arg_val<uint32_t>(a++);
    const uint32_t row1 = row0 + 1;

    const auto x = TensorAccessor(x_args, x_addr);
    const auto g = TensorAccessor(g_args, g_addr);
    const auto r = TensorAccessor(r_args, r_addr);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_gate = tt::CBIndex::c_2;
    constexpr uint32_t cb_resid = tt::CBIndex::c_3;
    const uint32_t tb_x = get_tile_size(cb_in0);
    const uint32_t tb_g = get_tile_size(cb_gate);
    const uint32_t tb_r = get_tile_size(cb_resid);
    constexpr uint32_t blk_tiles = 2 * KB;
    const uint32_t blk_bytes = blk_tiles * tb_x;

    volatile tt_l1_ptr uint32_t* sem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    const uint32_t valid_addr = get_semaphore(1);
    const uint64_t mcast_base = (ROLE == 1)
        ? (noc_index == 0 ? get_noc_multicast_addr(sx, sy, rx1, ry1, 0)
                          : get_noc_multicast_addr(rx1, ry1, sx, sy, 0))
        : 0;
    const uint64_t sready_noc = (ROLE == 0) ? get_noc_addr(sx, sy, get_semaphore(0)) : 0;
    if constexpr (ROLE == 1) *sem_valid = 1;

    for (uint32_t b = 0; b < NB; ++b) {
        cb_reserve_back(cb_in0, blk_tiles);
#ifndef SKIP_IN0
        if constexpr (ROLE == 1 || ROLE == 2) {
            const uint32_t k0 = b * KB;
            const uint32_t ptr = get_write_ptr(cb_in0);
            uint32_t p0 = ptr, p1 = ptr + KB * tb_x;
            uint32_t base0 = row0 * KT + k0, base1 = row1 * KT + k0;
            for (uint32_t k = 0; k < KB; ++k) {
                noc_async_read_page(base0 + k, x, p0); p0 += tb_x;
                noc_async_read_page(base1 + k, x, p1); p1 += tb_x;
            }
            noc_async_read_barrier();
            if constexpr (ROLE == 1) {
                noc_semaphore_wait(sem_ready, nd);
                noc_semaphore_set(sem_ready, 0);
                noc_async_write_multicast(ptr, mcast_base | ptr, blk_bytes, nd, true);
                noc_semaphore_set_multicast(valid_addr, mcast_base | valid_addr, nd, false);
            }
        } else {
            noc_semaphore_set(sem_valid, 0);
            noc_semaphore_inc(sready_noc, 1);
            noc_semaphore_wait(sem_valid, 1);
        }
#endif
        cb_push_back(cb_in0, blk_tiles);
        if (b + 1 == NB) {
            cb_reserve_back(cb_gate, 4);
            cb_reserve_back(cb_resid, 4);
#ifndef SKIP_EPI
            uint32_t gw = get_write_ptr(cb_gate);
            noc_async_read_page(row0 * G_STRIDE + g_col_off + n_start,     g, gw);
            noc_async_read_page(row0 * G_STRIDE + g_col_off + n_start + 1, g, gw + tb_g);
            noc_async_read_page(row1 * G_STRIDE + g_col_off + n_start,     g, gw + 2 * tb_g);
            noc_async_read_page(row1 * G_STRIDE + g_col_off + n_start + 1, g, gw + 3 * tb_g);
            uint32_t rw = get_write_ptr(cb_resid);
            noc_async_read_page(row0 * NT + n_start,     r, rw);
            noc_async_read_page(row0 * NT + n_start + 1, r, rw + tb_r);
            noc_async_read_page(row1 * NT + n_start,     r, rw + 2 * tb_r);
            noc_async_read_page(row1 * NT + n_start + 1, r, rw + 3 * tb_r);
            noc_async_read_barrier();
#endif
            cb_push_back(cb_gate, 4);
            cb_push_back(cb_resid, 4);
        }
    }
    if constexpr (ROLE == 1) noc_async_write_barrier();
}
"""

IN1_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KB = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t IS_SENDER = get_compile_time_arg_val(4);
    constexpr auto w_args = TensorAccessorArgs<5>();
    constexpr auto o_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(1);
    uint32_t a = 0;
    const uint32_t row0 = get_arg_val<uint32_t>(a++);
    const uint32_t n_start = get_arg_val<uint32_t>(a++);
    const uint32_t sx = get_arg_val<uint32_t>(a++);
    const uint32_t sy = get_arg_val<uint32_t>(a++);
    const uint32_t rx1 = get_arg_val<uint32_t>(a++);
    const uint32_t ry1 = get_arg_val<uint32_t>(a++);
    const uint32_t nd = get_arg_val<uint32_t>(a++);
    const uint32_t row1 = row0 + 1;

    const auto w = TensorAccessor(w_args, w_addr);
    const auto out = TensorAccessor(o_args, o_addr);
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_4;
    const uint32_t tb_w = get_tile_size(cb_in1);
    const uint32_t tb_o = get_tile_size(cb_out);
    constexpr uint32_t blk_tiles = 2 * KB;
    const uint32_t blk_bytes = blk_tiles * tb_w;

    volatile tt_l1_ptr uint32_t* sem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* sem_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    const uint32_t valid_addr = get_semaphore(3);
    const uint64_t mcast_base = IS_SENDER
        ? (noc_index == 0 ? get_noc_multicast_addr(sx, sy, rx1, ry1, 0)
                          : get_noc_multicast_addr(rx1, ry1, sx, sy, 0))
        : 0;
    const uint64_t sready_noc = IS_SENDER ? 0 : get_noc_addr(sx, sy, get_semaphore(2));
    if constexpr (IS_SENDER) *sem_valid = 1;

    for (uint32_t b = 0; b < NB; ++b) {
        cb_reserve_back(cb_in1, blk_tiles);
#ifndef SKIP_IN1
        if constexpr (IS_SENDER) {
            const uint32_t k0 = b * KB;
            const uint32_t ptr = get_write_ptr(cb_in1);
            uint32_t p = ptr;
            uint32_t tile_id = k0 * NT + n_start;
            for (uint32_t k = 0; k < KB; ++k) {
                noc_async_read_page(tile_id,     w, p);
                noc_async_read_page(tile_id + 1, w, p + tb_w);
                p += 2 * tb_w;
                tile_id += NT;
            }
            noc_async_read_barrier();
            noc_semaphore_wait(sem_ready, nd);
            noc_semaphore_set(sem_ready, 0);
            noc_async_write_multicast(ptr, mcast_base | ptr, blk_bytes, nd, true);
            noc_semaphore_set_multicast(valid_addr, mcast_base | valid_addr, nd, false);
        } else {
            noc_semaphore_set(sem_valid, 0);
            noc_semaphore_inc(sready_noc, 1);
            noc_semaphore_wait(sem_valid, 1);
        }
#endif
        cb_push_back(cb_in1, blk_tiles);
    }
    cb_wait_front(cb_out, 4);
#ifndef SKIP_EPI
    uint32_t ro = get_read_ptr(cb_out);
    noc_async_write_page(row0 * NT + n_start,     out, ro);
    noc_async_write_page(row0 * NT + n_start + 1, out, ro + tb_o);
    noc_async_write_page(row1 * NT + n_start,     out, ro + 2 * tb_o);
    noc_async_write_page(row1 * NT + n_start + 1, out, ro + 3 * tb_o);
    noc_async_write_barrier();
#endif
    cb_pop_front(cb_out, 4);
}
"""

def run_variant(dev, x, w, gate_t, resid, ckc, kb=8, defines=(), swap_noc=False):
    Kt, Nt, g_stride = int(x.padded_shape[-1]) // 32, 24, int(gate_t.padded_shape[-1]) // 32
    nb = Kt // kb
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, resid.memory_config())
    fid, approx, fp32, dst_full = ckc_args(ckc)

    def coord(r, c): return (c, r) if c < 11 else (r, 8)
    def phys(xy):
        p = dev.worker_core_from_logical_core(ttnn.CoreCoord(xy[0], xy[1]))
        return int(p.x), int(p.y)

    in0_noc = ttnn.NOC.NOC_0 if swap_noc else ttnn.NOC.NOC_1
    in1_noc = ttnn.NOC.NOC_1 if swap_noc else ttnn.NOC.NOC_0
    in0_s_col = 0 if swap_noc else 10
    in1_s_row = 7 if swap_noc else 0

    all_coords = [coord(r, c) for r in range(8) for c in range(12)]
    in0_s_coords = [coord(r, in0_s_col) for r in range(8)]
    in0_self_coords = [coord(r, 11) for r in range(8)]
    in0_r_coords = [coord(r, c) for r in range(8) for c in range(11) if c != in0_s_col]
    in1_s_coords = [coord(in1_s_row, c) for c in range(12)]
    in1_r_coords = [coord(r, c) for r in range(8) if r != in1_s_row for c in range(12)]

    all_crs = dit_mcast._crs(all_coords)
    cbs = [
        dit_mcast._cb(0, all_crs, x.dtype, tile_bytes(x.dtype), 2 * 2 * kb * tile_bytes(x.dtype)),
        dit_mcast._cb(1, all_crs, w.dtype, tile_bytes(w.dtype), 2 * 2 * kb * tile_bytes(w.dtype)),
        dit_mcast._cb(2, all_crs, gate_t.dtype, tile_bytes(gate_t.dtype), 4 * tile_bytes(gate_t.dtype)),
        dit_mcast._cb(3, all_crs, resid.dtype, tile_bytes(resid.dtype), 4 * tile_bytes(resid.dtype)),
        dit_mcast._cb(4, all_crs, out.dtype, tile_bytes(out.dtype), 4 * tile_bytes(out.dtype)),
        dit_mcast._cb(5, all_crs, ttnn.float32, 4096, 4096),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(4)]
    ta_x = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
    ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args())
    ta_w = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

    rt_in0_s, rt_in0_r, rt_in0_self, rt_in1_s, rt_in1_r = [], [], [], [], []
    for r in range(8):
        in0_sx, in0_sy = phys(coord(r, in0_s_col))
        recvs = [phys(coord(r, cc)) for cc in range(11) if cc != in0_s_col]
        rx0, ry0 = min(p[0] for p in recvs), min(p[1] for p in recvs)
        rx1, ry1 = max(p[0] for p in recvs), max(p[1] for p in recvs)
        row0 = r * 2
        for c in range(12):
            xy = coord(r, c); cc = ttnn.CoreCoord(xy[0], xy[1]); n_start = c * 2
            if c == in0_s_col:
                rt_in0_s.append((cc, [row0, n_start, rx0, ry0, rx1, ry1, len(recvs)]))
            elif c == 11:
                rt_in0_self.append((cc, [row0, n_start, 0, 0, 0, 0, 0]))
            else:
                rt_in0_r.append((cc, [row0, n_start, in0_sx, in0_sy, 0, 0, 0]))

            in1_sx, in1_sy = phys(coord(in1_s_row, c))
            c_recvs = [phys(coord(rr, c)) for rr in range(8) if rr != in1_s_row]
            cx0, cy0 = min(p[0] for p in c_recvs), min(p[1] for p in c_recvs)
            cx1, cy1 = max(p[0] for p in c_recvs), max(p[1] for p in c_recvs)
            if r == in1_s_row:
                rt_in1_s.append((cc, [row0, n_start, cx0, cy0, cx1, cy1, len(c_recvs)]))
            else:
                rt_in1_r.append((cc, [row0, n_start, in1_sx, in1_sy, 0, 0, 0]))

    in0_common = [x.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), 24]
    in1_common = [w.buffer_address(), out.buffer_address()]
    dlist = [(k, "1") for k in defines]
    ST = ttnn.KernelDescriptor.SourceType.SOURCE_CODE
    k_in0_s = ttnn.KernelDescriptor(kernel_source=IN0_SRC, source_type=ST, core_ranges=dit_mcast._crs(in0_s_coords),
        compile_time_args=[Kt, kb, nb, Nt, g_stride, 1] + ta_x + ta_g + ta_r, defines=dlist,
        common_runtime_args=in0_common, runtime_args=rt_in0_s,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=in0_noc))
    k_in0_r = ttnn.KernelDescriptor(kernel_source=IN0_SRC, source_type=ST, core_ranges=dit_mcast._crs(in0_r_coords),
        compile_time_args=[Kt, kb, nb, Nt, g_stride, 0] + ta_x + ta_g + ta_r, defines=dlist,
        common_runtime_args=in0_common, runtime_args=rt_in0_r,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=in0_noc))
    k_in0_self = ttnn.KernelDescriptor(kernel_source=IN0_SRC, source_type=ST, core_ranges=dit_mcast._crs(in0_self_coords),
        compile_time_args=[Kt, kb, nb, Nt, g_stride, 2] + ta_x + ta_g + ta_r, defines=dlist,
        common_runtime_args=in0_common, runtime_args=rt_in0_self,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=in0_noc))
    k_in1_s = ttnn.KernelDescriptor(kernel_source=IN1_SRC, source_type=ST, core_ranges=dit_mcast._crs(in1_s_coords),
        compile_time_args=[Kt, kb, nb, Nt, 1] + ta_w + ta_o, defines=dlist,
        common_runtime_args=in1_common, runtime_args=rt_in1_s,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=in1_noc))
    k_in1_r = ttnn.KernelDescriptor(kernel_source=IN1_SRC, source_type=ST, core_ranges=dit_mcast._crs(in1_r_coords),
        compile_time_args=[Kt, kb, nb, Nt, 0] + ta_w + ta_o, defines=dlist,
        common_runtime_args=in1_common, runtime_args=rt_in1_r,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=in1_noc))
    k_cmp = ttnn.KernelDescriptor(kernel_source=dit_mcast.K_CMP_8X12V2, core_ranges=all_crs,
        compile_time_args=[kb, nb, 1],
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full))
    prog = ttnn.ProgramDescriptor(kernels=[k_in0_s, k_in0_r, k_in0_self, k_in1_s, k_in1_r, k_cmp], cbs=cbs, semaphores=sems)
    return ttnn.generic_op([x, w, gate_t, resid, out], prog)

def main():
    dev = T.get_device()
    ckc_h2 = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    x_l1 = to_tt(torch.randn(1, 512, 1536, dtype=torch.bfloat16), dev, ttnn.L1_MEMORY_CONFIG)
    w_b8 = to_tt(torch.randn(1536, 768, dtype=torch.bfloat16), dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
    res_l1 = to_tt(torch.randn(1, 512, 768, dtype=torch.bfloat16), dev, ttnn.L1_MEMORY_CONFIG)
    gate_l1 = to_tt(torch.sigmoid(torch.randn(1, 512, 12288, dtype=torch.bfloat16)), dev, ttnn.L1_MEMORY_CONFIG)

    for tag, defs, sw in [
        ("self11_full", (), False),
        ("self11_swapnoc", (), True),
        ("skip_in0", ("SKIP_IN0",), False),
        ("skip_in1", ("SKIP_IN1",), False),
        ("skip_epi", ("SKIP_EPI",), False),
        ("skip_in0_in1", ("SKIP_IN0", "SKIP_IN1"), False),
    ]:
        print(f"b_to_a {tag}: {bench(dev, lambda defs=defs, sw=sw: run_variant(dev, x_l1, w_b8, gate_l1, res_l1, ckc_h2, 8, defs, sw))} us", flush=True)

if __name__ == "__main__":
    main()
