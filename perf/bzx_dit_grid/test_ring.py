#!/usr/bin/env python3
"""Test 1-hop zero-barrier Ring All-Gather for fc12g_b2a_8x12 + 16t vs 48t writer."""
import sys, time, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "perf"))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn, clocksample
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
    with clocksample.during(period=0.15) as clk:
        t0a = time.perf_counter()
        while len(ts) < 20 or (time.perf_counter() - t0a) < 0.35:
            t0 = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            ts.append((time.perf_counter() - t0) * 1e6 / n_ops)
    s = clk.summary()
    aiclk = next(iter(s.values())).get("med", 0) if s else 0
    ttnn.release_trace(dev, tid)
    return round(st.median(ts), 3), round(min(ts), 3), aiclk

R_RING = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT1 = get_compile_time_arg_val(0);
    constexpr uint32_t KB1 = get_compile_time_arg_val(1);
    constexpr uint32_t NB1 = get_compile_time_arg_val(2);
    constexpr uint32_t NT2 = get_compile_time_arg_val(3);
    constexpr uint32_t G_STRIDE = get_compile_time_arg_val(4);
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
    constexpr auto a_args = TensorAccessorArgs<27>();
    constexpr auto g_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto r_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t r_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t g_col_off = get_common_arg_val<uint32_t>(3);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t lx = 0, ly = 0;
    for (uint32_t i = 0; i < W_BAND; ++i) { if (phys_x[i] == mx) { lx = i; break; } }
    for (uint32_t i = 0; i < 9; ++i) { if (phys_y[i] == my) { ly = i; break; } }

    const uint32_t r_idx = (ly < 8) ? ly : lx;
    const uint32_t c_idx = (ly < 8) ? lx : 11;
    const uint32_t row0 = r_idx * 2, row1 = row0 + 1, n_start = c_idx * 2;

    const auto a_acc = TensorAccessor(a_args, a_addr);
    const auto g_acc = TensorAccessor(g_args, g_addr);
    const auto r_acc = TensorAccessor(r_args, r_addr);

    constexpr uint32_t cb_a       = tt::CBIndex::c_0;
    constexpr uint32_t cb_b_local = tt::CBIndex::c_3;
    constexpr uint32_t cb_b_mcast = tt::CBIndex::c_4;
    constexpr uint32_t cb_gate2   = tt::CBIndex::c_6;
    constexpr uint32_t cb_resid   = tt::CBIndex::c_7;
    constexpr uint32_t cb_flags   = tt::CBIndex::c_12;

    const uint32_t tb_a = get_tile_size(cb_a);
    const uint32_t tb_b = get_tile_size(cb_b_local);
    const uint32_t tb_g = get_tile_size(cb_gate2);
    const uint32_t tb_r = get_tile_size(cb_resid);

    volatile tt_l1_ptr uint32_t* s1_ready  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* s1_valid  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* const_one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    const uint32_t s1_valid_addr  = get_semaphore(1);
    const uint32_t const_one_addr = get_semaphore(4);
    *const_one = 1;

    // Reserve all 96 tiles of cb_b_mcast & zero 24 ring flags BEFORE Stage 1 b=0 barrier!
    cb_reserve_back(cb_b_mcast, 96);
    const uint32_t b_mcast_base = get_write_ptr(cb_b_mcast);
    const uint32_t flags_base   = get_write_ptr(cb_flags);
    volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags_base);
    for (uint32_t i = 0; i < 24; ++i) {
        flags[i * 4] = 0;
    }

    const uint32_t s1_role = (c_idx == W_BAND - 1) ? 1u : ((W_BAND == 11 && c_idx == 11) ? 2u : 0u);
    constexpr uint32_t S1_ND = W_BAND - 1;
    const uint32_t ry = phys_y[r_idx];
    const uint64_t s1_mcast = (s1_role == 1)
        ? get_noc_multicast_addr(phys_x[W_BAND - 2], ry, phys_x[0], ry, 0) : 0;
    const uint64_t s1_sready = (s1_role != 1)
        ? get_noc_addr(phys_x[W_BAND - 1], ry, get_semaphore(0)) : 0;
    const uint64_t ex_noc = (W_BAND == 11) ? get_noc_addr(phys_x[r_idx], phys_y[8], 0) : 0;
    const uint64_t self_noc = get_noc_addr(mx, my, 0);

    // Left neighbor on the 12-core horizontal ring (1 hop -x on NOC_1!)
    const uint32_t left_c = (c_idx == 0) ? 11u : (c_idx - 1u);
    const uint32_t left_x = (left_c < W_BAND) ? phys_x[left_c] : phys_x[r_idx];
    const uint32_t left_y = (left_c < W_BAND) ? ry : phys_y[8];
    const uint64_t left_noc = get_noc_addr(left_x, left_y, 0);

    constexpr uint32_t s1_blk_tiles = 2 * KB1;
    const uint32_t s1_blk_bytes = s1_blk_tiles * tb_a;

    if (s1_role == 2) {
        noc_semaphore_set(s1_valid, 0);
        noc_semaphore_inc(s1_sready, 1);
    }

    for (uint32_t b = 0; b < NB1; ++b) {
        cb_reserve_back(cb_a, s1_blk_tiles);
        if (s1_role != 0) {
            const uint32_t k0 = b * KB1;
            const uint32_t ptr = get_write_ptr(cb_a);
            uint32_t p0 = ptr, p1 = ptr + KB1 * tb_a;
            uint32_t base0 = row0 * KT1 + k0, base1 = row1 * KT1 + k0;
            for (uint32_t k = 0; k < KB1; ++k) {
                noc_async_read_page(base0 + k, a_acc, p0); p0 += tb_a;
                noc_async_read_page(base1 + k, a_acc, p1); p1 += tb_a;
            }
            noc_async_read_barrier();
            if (s1_role == 1) {
                const uint32_t need = (W_BAND == 11 && b == 0) ? 11u : S1_ND;
                noc_semaphore_wait(s1_ready, need);
                noc_semaphore_set(s1_ready, 0);
                noc_async_write_multicast(ptr, s1_mcast | ptr, s1_blk_bytes, S1_ND, true);
                noc_semaphore_set_multicast(const_one_addr, s1_mcast | s1_valid_addr, S1_ND, false);
                if (W_BAND == 11 && b == 0) {
                    noc_semaphore_set_remote(const_one_addr, ex_noc | s1_valid_addr);
                }
            } else if (b == 0) {
                noc_semaphore_wait(s1_valid, 1);
            }
        } else {
            noc_semaphore_set(s1_valid, 0);
            noc_semaphore_inc(s1_sready, 1);
            noc_semaphore_wait(s1_valid, 1);
        }
        cb_push_back(cb_a, s1_blk_tiles);
    }

    // Preload gate2 + resid while Stage 1 computes!
    cb_reserve_back(cb_gate2, 4);
    cb_reserve_back(cb_resid, 4);
    {
        uint32_t gw = get_write_ptr(cb_gate2);
        noc_async_read_page(row0 * G_STRIDE + g_col_off + n_start,     g_acc, gw);
        noc_async_read_page(row0 * G_STRIDE + g_col_off + n_start + 1, g_acc, gw + tb_g);
        noc_async_read_page(row1 * G_STRIDE + g_col_off + n_start,     g_acc, gw + 2 * tb_g);
        noc_async_read_page(row1 * G_STRIDE + g_col_off + n_start + 1, g_acc, gw + 3 * tb_g);
        uint32_t rw = get_write_ptr(cb_resid);
        noc_async_read_page(row0 * NT2 + n_start,     r_acc, rw);
        noc_async_read_page(row0 * NT2 + n_start + 1, r_acc, rw + tb_r);
        noc_async_read_page(row1 * NT2 + n_start,     r_acc, rw + 2 * tb_r);
        noc_async_read_page(row1 * NT2 + n_start + 1, r_acc, rw + 3 * tb_r);
        noc_async_read_barrier();
    }
    cb_push_back(cb_gate2, 4);
    cb_push_back(cb_resid, 4);

    // ---- STAGE 2A (overlapped with sc=1!): 1-hop Ring All-Gather of sc=0 (4 tiles = 8 KB) ----
    const uint32_t half_bytes = 4 * tb_b;
    cb_wait_front(cb_b_local, 4);
    const uint32_t b_src0 = get_read_ptr(cb_b_local);
    {
        const uint32_t my_off = c_idx * 8 * tb_b;
        noc_async_read(self_noc | b_src0, b_mcast_base + my_off, half_bytes);
        noc_async_write(b_src0, left_noc | (b_mcast_base + my_off), half_bytes);
        noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + c_idx * 16));
        flags[c_idx * 4] = 1;
        uint32_t slot = c_idx;
        for (uint32_t s = 1; s <= 11; ++s) {
            slot = (slot == 11) ? 0 : (slot + 1);
            while (flags[slot * 4] == 0) {}
            if (s < 11) {
                const uint32_t off = slot * 8 * tb_b;
                noc_async_write(b_mcast_base + off, left_noc | (b_mcast_base + off), half_bytes);
                noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + slot * 16));
            }
        }
    }

    // ---- STAGE 2B: 1-hop Ring All-Gather of sc=1 (4 tiles = 8 KB) ----
    cb_wait_front(cb_b_local, 8);
    const uint32_t b_src1 = b_src0 + half_bytes;
    {
        const uint32_t my_off = c_idx * 8 * tb_b + half_bytes;
        noc_async_read(self_noc | b_src1, b_mcast_base + my_off, half_bytes);
        noc_async_write(b_src1, left_noc | (b_mcast_base + my_off), half_bytes);
        noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + (12 + c_idx) * 16));
        flags[(12 + c_idx) * 4] = 1;
        uint32_t slot = c_idx;
        for (uint32_t s = 1; s <= 11; ++s) {
            slot = (slot == 11) ? 0 : (slot + 1);
            const uint32_t f_idx = 12 + slot;
            while (flags[f_idx * 4] == 0) {}
            if (s < 11) {
                const uint32_t off = slot * 8 * tb_b + half_bytes;
                noc_async_write(b_mcast_base + off, left_noc | (b_mcast_base + off), half_bytes);
                noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + f_idx * 16));
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_b_mcast, 96);
    noc_async_write_barrier();
    cb_pop_front(cb_b_local, 8);
}
"""

# Also test 16t pipelined blk=0 in 1-sender writer (blk=0 in 3x16t, blk=1..5 in 48t, w2 in 2x48t)
W_1S_PIPE0 = r"""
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
    ckc_lo = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)

    a_l1 = to_tt(torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.25, dev, ttnn.L1_MEMORY_CONFIG)
    w_gt = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
    w_sw = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
    w_ab = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
    w3_12 = to_tt(dit_mcast.interleave_w3_8x12(w_gt, w_sw, w_ab), dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
    w_ba = to_tt(torch.randn(1536, 768, dtype=torch.bfloat16) * 0.05, dev, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
    res_l1 = to_tt(torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.5, dev, ttnn.L1_MEMORY_CONFIG)
    graw_l1 = to_tt(torch.randn(1, 512, 12288, dtype=torch.bfloat16) * 0.7, dev, ttnn.L1_MEMORY_CONFIG)
    gwin = (graw_l1, 768, 768, None)

    ref = dit_mcast.fc12g_b2a_8x12(a_l1, w3_12, w_ba, gwin, res_l1, ckc_h2, memory_config=ttnn.L1_MEMORY_CONFIG, exact_partials=True, sig_gate=True)
    ref_t = ttnn.to_torch(ref)
    w_2s = Path(dit_mcast.K_FC12G_B2A_W).read_text()

    print("=== 1-hop Ring All-Gather (med, min, aiclk) ===", flush=True)
    for tag, ws, ckc, cd in [
        ("ring + 2s  (exact h2)", w_2s, ckc_h2, [("FC12G_EXACT_PARTIALS", "1"), ("MM_GRES_SIG", "1")]),
        ("ring + 1s  (exact h2)", W_1S_PIPE0, ckc_h2, [("FC12G_EXACT_PARTIALS", "1"), ("MM_GRES_SIG", "1")]),
        ("ring + 2s  (f32   h2)", w_2s, ckc_h2, [("MM_GRES_SIG", "1")]),
        ("ring + 1s  (f32   h2)", W_1S_PIPE0, ckc_h2, [("MM_GRES_SIG", "1")]),
        ("ring + 2s  (fpu   h2)", w_2s, ckc_h2, [("FC12G_MUL_FPU", "1"), ("MM_GRES_SIG", "1")]),
        ("ring + 1s  (fpu   h2)", W_1S_PIPE0, ckc_h2, [("FC12G_MUL_FPU", "1"), ("MM_GRES_SIG", "1")]),
        ("ring + 2s  (fpu   lo)", w_2s, ckc_lo, [("FC12G_MUL_FPU", "1"), ("MM_GRES_SIG", "1")]),
        ("ring + 1s  (fpu   lo)", W_1S_PIPE0, ckc_lo, [("FC12G_MUL_FPU", "1"), ("MM_GRES_SIG", "1")]),
    ]:
        o = run_custom(dev, a_l1, w3_12, w_ba, gwin, res_l1, ckc, R_RING, ws, cd)
        eq = torch.equal(ttnn.to_torch(o), ref_t)
        ttnn.deallocate(o)
        tm = bench(dev, lambda ws=ws, ckc=ckc, cd=cd: run_custom(dev, a_l1, w3_12, w_ba, gwin, res_l1, ckc, R_RING, ws, cd))
        print(f"  {tag}: {tm} eq={eq}", flush=True)

if __name__ == "__main__":
    main()
