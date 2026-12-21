// SPDX-License-Identifier: Apache-2.0
// RISCV_1 (NOC_1): Zero-RTA 10x12 (120-core) fused AdaLN + fc12g -> b_to_a reader.
// Distributed 12-core AdaLN per row-pair using a true 12-core c_idx==0 row barrier (sem 0/1),
// 1-hop pipelined left-ring exchanges with monotonic flag_gen (sem 4), and write-before-flag
// barriers before every noc_semaphore_set_remote.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    constexpr uint32_t KT1 = get_compile_time_arg_val(0); // 24
    constexpr uint32_t KB1 = get_compile_time_arg_val(1); // 8
    constexpr uint32_t NB1 = get_compile_time_arg_val(2); // 3
    constexpr uint32_t NT2 = get_compile_time_arg_val(3); // 24
    constexpr uint32_t G_STRIDE = get_compile_time_arg_val(4);
    constexpr uint32_t SC_STRIDE = get_compile_time_arg_val(5);
    constexpr uint32_t SC_ROWS = get_compile_time_arg_val(6);
    constexpr uint32_t SB_STRIDE = get_compile_time_arg_val(7);
    constexpr uint32_t SB_ROWS = get_compile_time_arg_val(8);
    constexpr uint32_t SCALER_BITS = get_compile_time_arg_val(9);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(10);
    constexpr uint32_t TOTAL_PAIRS = get_compile_time_arg_val(11);
    constexpr uint32_t phys_x[12] = {
        get_compile_time_arg_val(12), get_compile_time_arg_val(13), get_compile_time_arg_val(14),
        get_compile_time_arg_val(15), get_compile_time_arg_val(16), get_compile_time_arg_val(17),
        get_compile_time_arg_val(18), get_compile_time_arg_val(19), get_compile_time_arg_val(20),
        get_compile_time_arg_val(21), get_compile_time_arg_val(22), get_compile_time_arg_val(23),
    };
    constexpr uint32_t phys_y[10] = {
        get_compile_time_arg_val(24), get_compile_time_arg_val(25), get_compile_time_arg_val(26),
        get_compile_time_arg_val(27), get_compile_time_arg_val(28), get_compile_time_arg_val(29),
        get_compile_time_arg_val(30), get_compile_time_arg_val(31), get_compile_time_arg_val(32),
        get_compile_time_arg_val(33),
    };
    constexpr auto a_args  = TensorAccessorArgs<34>();
    constexpr auto sc_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto sb_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto g_args  = TensorAccessorArgs<sb_args.next_compile_time_args_offset()>();

    const uint32_t a_addr     = get_common_arg_val<uint32_t>(0);
    const uint32_t sc_addr    = get_common_arg_val<uint32_t>(1);
    const uint32_t sb_addr    = get_common_arg_val<uint32_t>(2);
    const uint32_t g_addr     = get_common_arg_val<uint32_t>(3);
    const uint32_t sc_col_off = get_common_arg_val<uint32_t>(4);
    const uint32_t sb_col_off = get_common_arg_val<uint32_t>(5);
    const uint32_t g_col_off  = get_common_arg_val<uint32_t>(6);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t c_idx = 0, r_idx = 0;
    for (uint32_t i = 0; i < 12; ++i) { if (phys_x[i] == mx) { c_idx = i; break; } }
    for (uint32_t i = 0; i < 10; ++i) { if (phys_y[i] == my) { r_idx = i; break; } }

    constexpr uint32_t base_p = TOTAL_PAIRS / 10;
    constexpr uint32_t rem_p = TOTAL_PAIRS % 10;
    const uint32_t my_pairs = base_p + (r_idx < rem_p ? 1u : 0u);
    if (my_pairs == 0) return;
    const uint32_t pair_start = r_idx * base_p + (r_idx < rem_p ? r_idx : rem_p);
    const uint32_t m_start = pair_start * 2, n_start = c_idx * 2;

    const auto a_acc  = TensorAccessor(a_args,  a_addr);
    const auto sc_acc = TensorAccessor(sc_args, sc_addr);
    const auto sb_acc = TensorAccessor(sb_args, sb_addr);
    const auto g_acc  = TensorAccessor(g_args,  g_addr);

    constexpr uint32_t cb_a        = tt::CBIndex::c_0;  // 48t bf16
    constexpr uint32_t cb_b_local  = tt::CBIndex::c_3;  // 8t bf16
    constexpr uint32_t cb_b_mcast  = tt::CBIndex::c_4;  // 96t bf16
    constexpr uint32_t cb_gate2    = tt::CBIndex::c_6;  // 4t bf16
    constexpr uint32_t cb_resid    = tt::CBIndex::c_7;  // 4t bf16 (input a slice, reused as resid)
    constexpr uint32_t cb_flags    = tt::CBIndex::c_10; // 4096 B (256 x 16B flags)
    constexpr uint32_t cb_sc       = tt::CBIndex::c_12; // 4t bf16
    constexpr uint32_t cb_sb       = tt::CBIndex::c_13; // 4t bf16
    constexpr uint32_t cb_scaler   = tt::CBIndex::c_14; // 1t bf16
    constexpr uint32_t cb_eps      = tt::CBIndex::c_15; // 1t fp32
    constexpr uint32_t cb_ln_p     = tt::CBIndex::c_16; // 2t fp32
    constexpr uint32_t cb_ln_parts = tt::CBIndex::c_17; // 24t fp32
    constexpr uint32_t cb_at_loc   = tt::CBIndex::c_20; // 4t bf16

    const uint32_t tb_a  = get_tile_size(cb_a);
    const uint32_t tb_b  = get_tile_size(cb_b_local);
    const uint32_t tb_g  = get_tile_size(cb_gate2);
    const uint32_t tb_r  = get_tile_size(cb_resid);
    const uint32_t tb_sc = get_tile_size(cb_sc);
    const uint32_t tb_sb = get_tile_size(cb_sb);
    const uint32_t tb_fp = get_tile_size(cb_ln_p);

    volatile tt_l1_ptr uint32_t* row_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* row_go    = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    const uint32_t row_ready_addr = get_semaphore(0);
    const uint32_t row_go_addr    = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* const_gen = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    const uint32_t const_gen_addr = get_semaphore(4);
    uint32_t ring_gen = 0;

    const uint32_t flags_base = get_write_ptr(cb_flags);
    volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags_base);
    for (uint32_t i = 0; i < 64; ++i) flags[i * 4] = 0;

    generate_reduce_scaler(cb_scaler, SCALER_BITS);
    {
        cb_reserve_back(cb_eps, 1);
        volatile tt_l1_ptr uint32_t* ep = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t i = 0; i < 1024; ++i) ep[i] = EPS_BITS;
        cb_push_back(cb_eps, 1);
    }

    const uint32_t ry = phys_y[r_idx];
    const uint64_t self_noc = get_noc_addr(mx, my, 0);
    const uint32_t left_c = (c_idx == 0) ? 11u : (c_idx - 1u);
    const uint64_t left_noc = get_noc_addr(phys_x[left_c], ry, 0);
    const uint64_t master_ready_noc = get_noc_addr(phys_x[0], ry, row_ready_addr);

    const uint32_t my_a_off0 = ((c_idx / 4) * 16 + (c_idx % 4) * 2) * tb_a;
    const uint32_t my_a_off1 = my_a_off0 + 8 * tb_a;

    auto ring_sync = [&]() {
        ++ring_gen;
        if (c_idx == 0) {
            noc_semaphore_wait_min(row_ready, ring_gen * 11u);
            for (uint32_t i = 1; i < 12; ++i) {
                noc_semaphore_inc(get_noc_addr(phys_x[i], ry, row_go_addr), 1);
            }
            noc_async_writes_flushed();
        } else {
            noc_semaphore_inc(master_ready_noc, 1);
            noc_semaphore_wait_min(row_go, ring_gen);
        }
    };

    auto ring_parts = [&](uint32_t f_base, uint32_t gen) {
        cb_reserve_back(cb_ln_parts, 24);
        ring_sync();
        const uint32_t parts_base = get_write_ptr(cb_ln_parts);
        cb_wait_front(cb_ln_p, 2);
        const uint32_t src = get_read_ptr(cb_ln_p);
        const uint32_t dst_off0 = c_idx * tb_fp;
        const uint32_t dst_off1 = (12 + c_idx) * tb_fp;
        const uint32_t f_off = f_base * 16;

        noc_async_read(self_noc | src, parts_base + dst_off0, 1024);
        noc_async_read(self_noc | (src + 2048), parts_base + dst_off0 + 2048, 1024);
        noc_async_read(self_noc | (src + tb_fp), parts_base + dst_off1, 1024);
        noc_async_read(self_noc | (src + tb_fp + 2048), parts_base + dst_off1 + 2048, 1024);
        noc_async_write(src, left_noc | (parts_base + dst_off0), 1024);
        noc_async_write(src + 2048, left_noc | (parts_base + dst_off0 + 2048), 1024);
        noc_async_write(src + tb_fp, left_noc | (parts_base + dst_off1), 1024);
        noc_async_write(src + tb_fp + 2048, left_noc | (parts_base + dst_off1 + 2048), 1024);
        noc_async_write_barrier();
        noc_semaphore_set_remote(const_gen_addr, left_noc | (flags_base + f_off + c_idx * 16));
        noc_async_read_barrier();
        noc_async_writes_flushed();
        cb_pop_front(cb_ln_p, 2);

        uint32_t slot = c_idx;
        for (uint32_t s = 1; s < 12; ++s) {
            slot = (slot == 11) ? 0 : (slot + 1);
            while (flags[(f_base + slot) * 4] < gen) {}
            if (s < 11) {
                const uint32_t o0 = slot * tb_fp;
                const uint32_t o1 = (12 + slot) * tb_fp;
                noc_async_write(parts_base + o0, left_noc | (parts_base + o0), 1024);
                noc_async_write(parts_base + o0 + 2048, left_noc | (parts_base + o0 + 2048), 1024);
                noc_async_write(parts_base + o1, left_noc | (parts_base + o1), 1024);
                noc_async_write(parts_base + o1 + 2048, left_noc | (parts_base + o1 + 2048), 1024);
                noc_async_write_barrier();
                noc_semaphore_set_remote(const_gen_addr, left_noc | (flags_base + f_off + slot * 16));
            }
        }
        noc_async_write_barrier();
        ring_sync();
        cb_push_back(cb_ln_parts, 24);
    };

    auto ring_b_half = [&](uint32_t b_src, uint32_t half_off, uint32_t half_bytes, uint32_t f_base, uint32_t b_mcast_base, uint32_t gen) {
        const uint32_t my_off = c_idx * 8 * tb_b + half_off;
        noc_async_read(self_noc | b_src, b_mcast_base + my_off, half_bytes);
        noc_async_write(b_src, left_noc | (b_mcast_base + my_off), half_bytes);
        noc_async_write_barrier();
        noc_semaphore_set_remote(const_gen_addr, left_noc | (flags_base + (f_base + c_idx) * 16));
        noc_async_read_barrier();
        noc_async_writes_flushed();

        uint32_t slot = c_idx;
        for (uint32_t s = 1; s < 12; ++s) {
            slot = (slot == 11) ? 0 : (slot + 1);
            while (flags[(f_base + slot) * 4] < gen) {}
            if (s < 11) {
                const uint32_t off = slot * 8 * tb_b + half_off;
                noc_async_write(b_mcast_base + off, left_noc | (b_mcast_base + off), half_bytes);
                noc_async_write_barrier();
                noc_semaphore_set_remote(const_gen_addr, left_noc | (flags_base + (f_base + slot) * 16));
            }
        }
    };

    for (uint32_t mc = 0; mc < my_pairs; ++mc) {
        const uint32_t row0 = m_start + mc * 2, row1 = row0 + 1;
        const uint32_t gen = mc + 1u;
        *const_gen = gen;

        cb_reserve_back(cb_resid, 4);
        cb_reserve_back(cb_sc, 4);
        cb_reserve_back(cb_sb, 4);
        {
            const uint32_t rw = get_write_ptr(cb_resid);
            noc_async_read_page(row0 * NT2 + n_start,     a_acc, rw);
            noc_async_read_page(row0 * NT2 + n_start + 1, a_acc, rw + tb_r);
            noc_async_read_page(row1 * NT2 + n_start,     a_acc, rw + 2 * tb_r);
            noc_async_read_page(row1 * NT2 + n_start + 1, a_acc, rw + 3 * tb_r);

            const uint32_t scr0 = row0 % SC_ROWS, scr1 = row1 % SC_ROWS;
            const uint32_t scw = get_write_ptr(cb_sc);
            noc_async_read_page(scr0 * SC_STRIDE + sc_col_off + n_start,     sc_acc, scw);
            noc_async_read_page(scr0 * SC_STRIDE + sc_col_off + n_start + 1, sc_acc, scw + tb_sc);
            noc_async_read_page(scr1 * SC_STRIDE + sc_col_off + n_start,     sc_acc, scw + 2 * tb_sc);
            noc_async_read_page(scr1 * SC_STRIDE + sc_col_off + n_start + 1, sc_acc, scw + 3 * tb_sc);

            const uint32_t sbr0 = row0 % SB_ROWS, sbr1 = row1 % SB_ROWS;
            const uint32_t sbw = get_write_ptr(cb_sb);
            noc_async_read_page(sbr0 * SB_STRIDE + sb_col_off + n_start,     sb_acc, sbw);
            noc_async_read_page(sbr0 * SB_STRIDE + sb_col_off + n_start + 1, sb_acc, sbw + tb_sb);
            noc_async_read_page(sbr1 * SB_STRIDE + sb_col_off + n_start,     sb_acc, sbw + 2 * tb_sb);
            noc_async_read_page(sbr1 * SB_STRIDE + sb_col_off + n_start + 1, sb_acc, sbw + 3 * tb_sb);
            noc_async_read_barrier();
        }
        cb_push_back(cb_resid, 4);
        cb_push_back(cb_sc, 4);
        cb_push_back(cb_sb, 4);

        ring_parts(0u, gen);
        ring_parts(12u, gen);

        cb_reserve_back(cb_gate2, 4);
        {
            uint32_t gw = get_write_ptr(cb_gate2);
            noc_async_read_page(row0 * G_STRIDE + g_col_off + n_start,     g_acc, gw);
            noc_async_read_page(row0 * G_STRIDE + g_col_off + n_start + 1, g_acc, gw + tb_g);
            noc_async_read_page(row1 * G_STRIDE + g_col_off + n_start,     g_acc, gw + 2 * tb_g);
            noc_async_read_page(row1 * G_STRIDE + g_col_off + n_start + 1, g_acc, gw + 3 * tb_g);
        }

        cb_reserve_back(cb_a, 48);
        ring_sync();
        const uint32_t a_base = get_write_ptr(cb_a);
        cb_wait_front(cb_at_loc, 4);
        {
            const uint32_t at_src = get_read_ptr(cb_at_loc);
            const uint32_t two_t = 2 * tb_a;
            const uint32_t f_ag = 24u;
            noc_async_read(self_noc | at_src, a_base + my_a_off0, two_t);
            noc_async_read(self_noc | (at_src + two_t), a_base + my_a_off1, two_t);
            noc_async_write(at_src, left_noc | (a_base + my_a_off0), two_t);
            noc_async_write(at_src + two_t, left_noc | (a_base + my_a_off1), two_t);
            noc_async_write_barrier();
            noc_semaphore_set_remote(const_gen_addr, left_noc | (flags_base + (f_ag + c_idx) * 16));
            noc_async_read_barrier();
            noc_async_writes_flushed();
            cb_pop_front(cb_at_loc, 4);

            uint32_t slot = c_idx;
            for (uint32_t s = 1; s < 12; ++s) {
                slot = (slot == 11) ? 0 : (slot + 1);
                while (flags[(f_ag + slot) * 4] < gen) {}
                if (s < 11) {
                    const uint32_t o0 = ((slot / 4) * 16 + (slot % 4) * 2) * tb_a;
                    const uint32_t o1 = o0 + 8 * tb_a;
                    noc_async_write(a_base + o0, left_noc | (a_base + o0), two_t);
                    noc_async_write(a_base + o1, left_noc | (a_base + o1), two_t);
                    noc_async_write_barrier();
                    noc_semaphore_set_remote(const_gen_addr, left_noc | (flags_base + (f_ag + slot) * 16));
                }
            }
            noc_async_write_barrier();
            ring_sync();
        }
        cb_push_back(cb_a, 48);
        cb_push_back(cb_gate2, 4);

        cb_reserve_back(cb_b_mcast, 96);
        ring_sync();
        const uint32_t b_mcast_base = get_write_ptr(cb_b_mcast);
        const uint32_t half_bytes = 4 * tb_b;

        cb_wait_front(cb_b_local, 4);
        const uint32_t b_src0 = get_read_ptr(cb_b_local);
        ring_b_half(b_src0, 0u, half_bytes, 36u, b_mcast_base, gen);

        cb_wait_front(cb_b_local, 8);
        ring_b_half(b_src0 + half_bytes, half_bytes, half_bytes, 48u, b_mcast_base, gen);

        noc_async_write_barrier();
        ring_sync();
        cb_push_back(cb_b_mcast, 96);
        cb_pop_front(cb_b_local, 8);
    }
    noc_async_write_barrier();
    (void)KT1; (void)KB1; (void)NB1;
}
