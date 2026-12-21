// SPDX-License-Identifier: Apache-2.0
// RISCV_1 (NOC_1): Zero-RTA 10x12 (120-core) fused AdaLN + qkvg reader.
// 12-core distributed 2-pass LN per row-pair (same exact ring_sync + writes_flushed
// handshake as fc12g_b2a_adaln_10x12), ring all-gather of a_t into cb_a[48], plus
// bfp8 QKV bias read into cb_bias[8] and ones tile generation in cb_ones[2].
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    constexpr uint32_t NT_Q = get_compile_time_arg_val(0); // 96
    constexpr uint32_t KT = get_compile_time_arg_val(1);   // 24
    constexpr uint32_t SC_STRIDE = get_compile_time_arg_val(2);
    constexpr uint32_t SC_ROWS = get_compile_time_arg_val(3);
    constexpr uint32_t SB_STRIDE = get_compile_time_arg_val(4);
    constexpr uint32_t SB_ROWS = get_compile_time_arg_val(5);
    constexpr uint32_t SCALER_BITS = get_compile_time_arg_val(6);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(7);
    constexpr uint32_t TOTAL_PAIRS = get_compile_time_arg_val(8);
    constexpr uint32_t phys_x[12] = {
        get_compile_time_arg_val(9),  get_compile_time_arg_val(10), get_compile_time_arg_val(11),
        get_compile_time_arg_val(12), get_compile_time_arg_val(13), get_compile_time_arg_val(14),
        get_compile_time_arg_val(15), get_compile_time_arg_val(16), get_compile_time_arg_val(17),
        get_compile_time_arg_val(18), get_compile_time_arg_val(19), get_compile_time_arg_val(20),
    };
    constexpr uint32_t phys_y[10] = {
        get_compile_time_arg_val(21), get_compile_time_arg_val(22), get_compile_time_arg_val(23),
        get_compile_time_arg_val(24), get_compile_time_arg_val(25), get_compile_time_arg_val(26),
        get_compile_time_arg_val(27), get_compile_time_arg_val(28), get_compile_time_arg_val(29),
        get_compile_time_arg_val(30),
    };
    constexpr auto a_args  = TensorAccessorArgs<31>();
    constexpr auto sc_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto sb_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto b_args  = TensorAccessorArgs<sb_args.next_compile_time_args_offset()>();

    const uint32_t a_addr     = get_common_arg_val<uint32_t>(0);
    const uint32_t sc_addr    = get_common_arg_val<uint32_t>(1);
    const uint32_t sb_addr    = get_common_arg_val<uint32_t>(2);
    const uint32_t b_addr     = get_common_arg_val<uint32_t>(3);
    const uint32_t sc_col_off = get_common_arg_val<uint32_t>(4);
    const uint32_t sb_col_off = get_common_arg_val<uint32_t>(5);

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
    const auto b_acc  = TensorAccessor(b_args,  b_addr);

    constexpr uint32_t cb_a        = tt::CBIndex::c_0;  // 48t bf16
    constexpr uint32_t cb_bias     = tt::CBIndex::c_2;  // 8t bfp8_b
    constexpr uint32_t cb_ones     = tt::CBIndex::c_5;  // 2t bf16
    constexpr uint32_t cb_a_loc    = tt::CBIndex::c_7;  // 4t bf16
    constexpr uint32_t cb_flags    = tt::CBIndex::c_10; // 2t bf16 (4096 B)
    constexpr uint32_t cb_sc       = tt::CBIndex::c_12; // 4t bf16
    constexpr uint32_t cb_sb       = tt::CBIndex::c_13; // 4t bf16
    constexpr uint32_t cb_scaler   = tt::CBIndex::c_14; // 1t bf16
    constexpr uint32_t cb_eps      = tt::CBIndex::c_15; // 1t fp32
    constexpr uint32_t cb_ln_p     = tt::CBIndex::c_16; // 2t fp32
    constexpr uint32_t cb_ln_parts = tt::CBIndex::c_17; // 24t fp32
    constexpr uint32_t cb_f32      = tt::CBIndex::c_9;  // 4t fp32 (not used by reader)
    constexpr uint32_t cb_at_loc   = tt::CBIndex::c_20; // 4t bf16
    (void)cb_f32; (void)NT_Q;

    const uint32_t tb_a  = get_tile_size(cb_a);
    const uint32_t tb_b  = get_tile_size(cb_bias);
    const uint32_t tb_sc = get_tile_size(cb_sc);
    const uint32_t tb_sb = get_tile_size(cb_sb);
    const uint32_t tb_fp = get_tile_size(cb_ln_p);

    volatile tt_l1_ptr uint32_t* const_one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    const uint32_t const_one_addr = get_semaphore(4);
    *const_one = 1;
    volatile tt_l1_ptr uint32_t* ring_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    const uint32_t ring_ready_addr = get_semaphore(0);
    // sem 0 and sem 1 are initialized to 0 by SemaphoreDescriptor(initial_value=0) (no racy local zeroing).
    uint32_t ring_gen = 0;

    const uint32_t flags_base = get_write_ptr(cb_flags);
    volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags_base);
    for (uint32_t i = 0; i < 128; ++i) flags[i * 4] = 0;

    // Generate scaler (1/768), eps, ones (for qkv bias matmul), and load 8 bias tiles for c_idx.
    generate_reduce_scaler(cb_scaler, SCALER_BITS);
    {
        cb_reserve_back(cb_eps, 1);
        volatile tt_l1_ptr uint32_t* ep = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t i = 0; i < 1024; ++i) ep[i] = EPS_BITS;
        cb_push_back(cb_eps, 1);
    }
    {
        cb_reserve_back(cb_ones, 2);
        const uint32_t ob = get_write_ptr(cb_ones);
        volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob);
        // Col-0 ones (matches reader_qkvg_104.cpp): broadcasts bias row 0 across all 32 rows.
        for (uint32_t i = 0; i < 1024; ++i) op[i] = 0;
        for (uint32_t t = 0; t < 2; ++t) {
            uint32_t b32 = t * 512;
            for (uint32_t r = 0; r < 16; ++r) {
                op[b32 + r * 8] = 0x00003f80u;
                op[b32 + 256 + r * 8] = 0x00003f80u;
            }
        }
        cb_push_back(cb_ones, 2);
    }
    {
        cb_reserve_back(cb_bias, 8);
        const uint32_t bw = get_write_ptr(cb_bias);
        const uint32_t b_off = c_idx * 8;
        for (uint32_t i = 0; i < 8; ++i) {
            noc_async_read_page(b_off + i, b_acc, bw + i * tb_b);
        }
        noc_async_read_barrier();
        cb_push_back(cb_bias, 8);
    }

    const uint32_t ry = phys_y[r_idx];
    const uint64_t self_noc = get_noc_addr(mx, my, 0);
    const uint32_t left_c = (c_idx == 0) ? 11u : (c_idx - 1u);
    const uint64_t left_noc = get_noc_addr(phys_x[left_c], ry, 0);

    const uint32_t my_a_off0 = ((c_idx / 4) * 16 + (c_idx % 4) * 2) * tb_a;
    const uint32_t my_a_off1 = my_a_off0 + 8 * tb_a;

    // True 12-core row barrier (previous 1-hop neighbor inc allowed fast cols 8..11 to lap cols 0..7!).
    // Uses sem 0 (gather at c_idx==0) and sem 1 (go signal sent to all other cores in the row).
    volatile tt_l1_ptr uint32_t* row_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    const uint32_t row_go_addr = get_semaphore(1);
    const uint64_t master_ready_noc = get_noc_addr(phys_x[0], ry, ring_ready_addr);
    auto ring_sync = [&]() {
        ++ring_gen;
        if (c_idx == 0) {
            // Count self implicitly: wait for 11 remote cores * ring_gen.
            noc_semaphore_wait_min(ring_ready, ring_gen * 11u);
            for (uint32_t i = 1; i < 12; ++i) {
                noc_semaphore_inc(get_noc_addr(phys_x[i], ry, row_go_addr), 1);
            }
            noc_async_writes_flushed();
        } else {
            noc_semaphore_inc(master_ready_noc, 1);
            noc_semaphore_wait_min(row_go, ring_gen);
        }
    };

    auto ring_parts = [&](uint32_t flag_base_idx) {
        cb_reserve_back(cb_ln_parts, 24);
        ring_sync();
        const uint32_t parts_base = get_write_ptr(cb_ln_parts);
        cb_wait_front(cb_ln_p, 2);
        const uint32_t src = get_read_ptr(cb_ln_p);
        const uint32_t dst_off0 = c_idx * tb_fp;
        const uint32_t dst_off1 = (12 + c_idx) * tb_fp;
        const uint32_t f_off = flag_base_idx * 16;

        noc_async_read(self_noc | src, parts_base + dst_off0, 1024);
        noc_async_read(self_noc | (src + 2048), parts_base + dst_off0 + 2048, 1024);
        noc_async_read(self_noc | (src + tb_fp), parts_base + dst_off1, 1024);
        noc_async_read(self_noc | (src + tb_fp + 2048), parts_base + dst_off1 + 2048, 1024);
        noc_async_write(src, left_noc | (parts_base + dst_off0), 1024);
        noc_async_write(src + 2048, left_noc | (parts_base + dst_off0 + 2048), 1024);
        noc_async_write(src + tb_fp, left_noc | (parts_base + dst_off1), 1024);
        noc_async_write(src + tb_fp + 2048, left_noc | (parts_base + dst_off1 + 2048), 1024);
        noc_async_write_barrier(); noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + f_off + c_idx * 16));
        noc_async_read_barrier();
        noc_async_writes_flushed();
        cb_pop_front(cb_ln_p, 2);
        flags[(flag_base_idx + c_idx) * 4] = 1;

        uint32_t slot = c_idx;
        for (uint32_t s = 1; s <= 11; ++s) {
            slot = (slot == 11) ? 0 : (slot + 1);
            while (flags[(flag_base_idx + slot) * 4] == 0) {}
            if (s < 11) {
                const uint32_t o0 = slot * tb_fp;
                const uint32_t o1 = (12 + slot) * tb_fp;
                noc_async_write(parts_base + o0, left_noc | (parts_base + o0), 1024);
                noc_async_write(parts_base + o0 + 2048, left_noc | (parts_base + o0 + 2048), 1024);
                noc_async_write(parts_base + o1, left_noc | (parts_base + o1), 1024);
                noc_async_write(parts_base + o1 + 2048, left_noc | (parts_base + o1 + 2048), 1024);
                noc_async_write_barrier(); noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + f_off + slot * 16));
            }
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < 12; ++i) flags[(flag_base_idx + i) * 4] = 0;
        ring_sync();
        cb_push_back(cb_ln_parts, 24);
    };

    for (uint32_t mc = 0; mc < my_pairs; ++mc) {
        const uint32_t row0 = m_start + mc * 2, row1 = row0 + 1;
        const uint32_t bank = (mc & 1) * 64;
        const uint32_t f_p1 = bank + 0;
        const uint32_t f_p2 = bank + 12;
        const uint32_t f_ag = bank + 24;

        cb_reserve_back(cb_a_loc, 4);
        cb_reserve_back(cb_sc, 4);
        cb_reserve_back(cb_sb, 4);
        {
            const uint32_t rw = get_write_ptr(cb_a_loc);
            noc_async_read_page(row0 * KT + n_start,     a_acc, rw);
            noc_async_read_page(row0 * KT + n_start + 1, a_acc, rw + tb_a);
            noc_async_read_page(row1 * KT + n_start,     a_acc, rw + 2 * tb_a);
            noc_async_read_page(row1 * KT + n_start + 1, a_acc, rw + 3 * tb_a);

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
        cb_push_back(cb_a_loc, 4);
        cb_push_back(cb_sc, 4);
        cb_push_back(cb_sb, 4);

        ring_parts(f_p1);
        ring_parts(f_p2);

        cb_reserve_back(cb_a, 48);
        ring_sync();
        const uint32_t a_base = get_write_ptr(cb_a);
        cb_wait_front(cb_at_loc, 4);
        {
            const uint32_t at_src = get_read_ptr(cb_at_loc);
            const uint32_t two_t = 2 * tb_a;
            noc_async_read(self_noc | at_src, a_base + my_a_off0, two_t);
            noc_async_read(self_noc | (at_src + two_t), a_base + my_a_off1, two_t);
            noc_async_write(at_src, left_noc | (a_base + my_a_off0), two_t);
            noc_async_write(at_src + two_t, left_noc | (a_base + my_a_off1), two_t);
            noc_async_write_barrier(); noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + (f_ag + c_idx) * 16));
            noc_async_read_barrier();
            noc_async_writes_flushed();
            cb_pop_front(cb_at_loc, 4);
            flags[(f_ag + c_idx) * 4] = 1;

            uint32_t slot = c_idx;
            for (uint32_t s = 1; s <= 11; ++s) {
                slot = (slot == 11) ? 0 : (slot + 1);
                while (flags[(f_ag + slot) * 4] == 0) {}
                if (s < 11) {
                    const uint32_t o0 = ((slot / 4) * 16 + (slot % 4) * 2) * tb_a;
                    const uint32_t o1 = o0 + 8 * tb_a;
                    noc_async_write(a_base + o0, left_noc | (a_base + o0), two_t);
                    noc_async_write(a_base + o1, left_noc | (a_base + o1), two_t);
                    noc_async_write_barrier(); noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + (f_ag + slot) * 16));
                }
            }
            noc_async_write_barrier();
            for (uint32_t i = 0; i < 12; ++i) flags[(f_ag + i) * 4] = 0;
            ring_sync();
        }
        cb_push_back(cb_a, 48);
    }
    noc_async_write_barrier();
}
