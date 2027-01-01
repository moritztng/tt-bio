// SPDX-License-Identifier: Apache-2.0
// RISCV_1 (NOC_1): Zero-RTA 8x8 (64-core) Wormhole fused fc12g -> b_to_a L1-resident reader & 1-hop Ring All-Gather.
// Stage 1: streams a[2r..2r+1, 0..23] ONCE (3x16t) into cb_a (48t resident).
//          Preloads gate2 (6t) + resid (6t) during Stage 1.
// Ring: 8-core horizontal ring on NOC_1, 3 sub-cols x 4t = 12t per core -> 96t cb_b_mcast.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT1 = get_compile_time_arg_val(0); // 24
    constexpr uint32_t KB1 = get_compile_time_arg_val(1); // 8
    constexpr uint32_t NB1 = get_compile_time_arg_val(2); // 3
    constexpr uint32_t NT2 = get_compile_time_arg_val(3); // 24
    constexpr uint32_t G_STRIDE = get_compile_time_arg_val(4);
    constexpr uint32_t phys_x[8] = {
        get_compile_time_arg_val(5),  get_compile_time_arg_val(6),
        get_compile_time_arg_val(7),  get_compile_time_arg_val(8),
        get_compile_time_arg_val(9),  get_compile_time_arg_val(10),
        get_compile_time_arg_val(11), get_compile_time_arg_val(12),
    };
    constexpr uint32_t phys_y[8] = {
        get_compile_time_arg_val(13), get_compile_time_arg_val(14),
        get_compile_time_arg_val(15), get_compile_time_arg_val(16),
        get_compile_time_arg_val(17), get_compile_time_arg_val(18),
        get_compile_time_arg_val(19), get_compile_time_arg_val(20),
    };
    constexpr auto a_args = TensorAccessorArgs<21>();
    constexpr auto g_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto r_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t r_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t g_col_off = get_common_arg_val<uint32_t>(3);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t c_idx = 0, r_idx = 0;
    for (uint32_t i = 0; i < 8; ++i) { if (phys_x[i] == mx) { c_idx = i; break; } }
    for (uint32_t i = 0; i < 8; ++i) { if (phys_y[i] == my) { r_idx = i; break; } }

#ifndef FC12G_M_CHUNKS
#define FC12G_M_CHUNKS 1
#endif
    const uint32_t row0_base = r_idx * 2, n_start = c_idx * 3;

    const auto a_acc = TensorAccessor(a_args, a_addr);
    const auto g_acc = TensorAccessor(g_args, g_addr);
    const auto r_acc = TensorAccessor(r_args, r_addr);

    constexpr uint32_t cb_a       = tt::CBIndex::c_0;
    constexpr uint32_t cb_b_local = tt::CBIndex::c_3;
    constexpr uint32_t cb_b_mcast = tt::CBIndex::c_4;
    constexpr uint32_t cb_gate2   = tt::CBIndex::c_6;
    constexpr uint32_t cb_resid   = tt::CBIndex::c_7;
    constexpr uint32_t cb_flags   = tt::CBIndex::c_10;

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

    const uint32_t flags_base = get_write_ptr(cb_flags);
    volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags_base);

    const bool is_sender = (c_idx == 7);
    constexpr uint32_t S1_ND = 7;
    const uint32_t ry = phys_y[r_idx];
    const uint64_t s1_mcast = is_sender
        ? get_noc_multicast_addr(phys_x[6], ry, phys_x[0], ry, 0) : 0;
    const uint64_t s1_sready = !is_sender
        ? get_noc_addr(phys_x[7], ry, get_semaphore(0)) : 0;
    const uint64_t self_noc = get_noc_addr(mx, my, 0);

    // Left neighbor on 8-core horizontal ring (1 hop -x on NOC_1)
    const uint32_t left_c = (c_idx == 0) ? 7u : (c_idx - 1u);
    const uint64_t left_noc = get_noc_addr(phys_x[left_c], ry, 0);

    constexpr uint32_t s1_blk_tiles = 2 * KB1;
    const uint32_t s1_blk_bytes = s1_blk_tiles * tb_a;
    const uint32_t sc_bytes = 4 * tb_b;

    for (uint32_t mc = 0; mc < FC12G_M_CHUNKS; ++mc) {
        const uint32_t row0 = mc * 16 + row0_base, row1 = row0 + 1;

        // Reserve all 96 tiles of cb_b_mcast & zero 24 ring flags (3 sub-cols x 8 cores)
        cb_reserve_back(cb_b_mcast, 96);
        const uint32_t b_mcast_base = get_write_ptr(cb_b_mcast);
        for (uint32_t i = 0; i < 24; ++i) {
            flags[i * 4] = 0;
        }

        // ---- STAGE 1: Load & multicast a[row0..row1, 0..23] in 3x16t chunks ----
        for (uint32_t b = 0; b < NB1; ++b) {
            cb_reserve_back(cb_a, s1_blk_tiles);
            if (is_sender) {
                const uint32_t k0 = b * KB1;
                const uint32_t ptr = get_write_ptr(cb_a);
                uint32_t p0 = ptr, p1 = ptr + KB1 * tb_a;
                uint32_t base0 = row0 * KT1 + k0, base1 = row1 * KT1 + k0;
                for (uint32_t k = 0; k < KB1; ++k) {
#ifdef M_VALID_TILES
                    if (row0 < M_VALID_TILES) noc_async_read_page(base0 + k, a_acc, p0);
                    if (row1 < M_VALID_TILES) noc_async_read_page(base1 + k, a_acc, p1);
#else
                    noc_async_read_page(base0 + k, a_acc, p0);
                    noc_async_read_page(base1 + k, a_acc, p1);
#endif
                    p0 += tb_a;
                    p1 += tb_a;
                }
                noc_async_read_barrier();
                noc_semaphore_wait(s1_ready, S1_ND);
                noc_semaphore_set(s1_ready, 0);
                noc_async_write_multicast(ptr, s1_mcast | ptr, s1_blk_bytes, S1_ND, true);
                noc_semaphore_set_multicast(const_one_addr, s1_mcast | s1_valid_addr, S1_ND, false);
            } else {
                noc_semaphore_set(s1_valid, 0);
                noc_semaphore_inc(s1_sready, 1);
                noc_semaphore_wait(s1_valid, 1);
            }
            cb_push_back(cb_a, s1_blk_tiles);
        }

        // ---- OVERLAP DURING Stage 1: preload gate2 (6t) & resid (6t) ----
        cb_reserve_back(cb_gate2, 6);
        cb_reserve_back(cb_resid, 6);
        {
            uint32_t gw = get_write_ptr(cb_gate2);
            uint32_t rw = get_write_ptr(cb_resid);
#ifdef M_VALID_TILES
            if (row0 < M_VALID_TILES) {
                for (uint32_t j = 0; j < 3; ++j)
                    noc_async_read_page(row0 * G_STRIDE + g_col_off + n_start + j, g_acc, gw + j * tb_g);
                for (uint32_t j = 0; j < 3; ++j)
                    noc_async_read_page(row0 * NT2 + n_start + j, r_acc, rw + j * tb_r);
            }
            if (row1 < M_VALID_TILES) {
                for (uint32_t j = 0; j < 3; ++j)
                    noc_async_read_page(row1 * G_STRIDE + g_col_off + n_start + j, g_acc, gw + (3 + j) * tb_g);
                for (uint32_t j = 0; j < 3; ++j)
                    noc_async_read_page(row1 * NT2 + n_start + j, r_acc, rw + (3 + j) * tb_r);
            }
#else
            for (uint32_t j = 0; j < 3; ++j)
                noc_async_read_page(row0 * G_STRIDE + g_col_off + n_start + j, g_acc, gw + j * tb_g);
            for (uint32_t j = 0; j < 3; ++j)
                noc_async_read_page(row1 * G_STRIDE + g_col_off + n_start + j, g_acc, gw + (3 + j) * tb_g);
            for (uint32_t j = 0; j < 3; ++j)
                noc_async_read_page(row0 * NT2 + n_start + j, r_acc, rw + j * tb_r);
            for (uint32_t j = 0; j < 3; ++j)
                noc_async_read_page(row1 * NT2 + n_start + j, r_acc, rw + (3 + j) * tb_r);
#endif
            noc_async_read_barrier();
        }
        cb_push_back(cb_gate2, 6);
        cb_push_back(cb_resid, 6);

        // ---- STAGE 2A/2B: 1-hop Ring All-Gather of sc=0, sc=1 (overlapped with sc=1, sc=2 compute) ----
        uint32_t b_local_base = 0;
        for (uint32_t sc = 0; sc < 2; ++sc) {
            cb_wait_front(cb_b_local, (sc + 1) * 4);
            if (sc == 0) b_local_base = get_read_ptr(cb_b_local);
            const uint32_t b_src = b_local_base + sc * sc_bytes;
            const uint32_t my_off = (c_idx * 12 + sc * 4) * tb_b;
            const uint32_t f_base = sc * 8;
            noc_async_read(self_noc | b_src, b_mcast_base + my_off, sc_bytes);
            noc_async_write(b_src, left_noc | (b_mcast_base + my_off), sc_bytes);
            noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + (f_base + c_idx) * 16));
            flags[(f_base + c_idx) * 4] = 1;
            uint32_t slot = c_idx;
            for (uint32_t s = 1; s <= 7; ++s) {
                slot = (slot == 7) ? 0 : (slot + 1);
                while (flags[(f_base + slot) * 4] == 0) {}
                if (s < 7) {
                    const uint32_t off = (slot * 12 + sc * 4) * tb_b;
                    noc_async_write(b_mcast_base + off, left_noc | (b_mcast_base + off), sc_bytes);
                    noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + (f_base + slot) * 16));
                }
            }
        }

        // ---- STAGE 2C: 1-hop Ring All-Gather of sc=2 with incremental push (12t/core slot) ----
        cb_wait_front(cb_b_local, 12);
        const uint32_t b_src2 = b_local_base + 2 * sc_bytes;
        uint32_t pushed = 0;
        {
            const uint32_t my_off = (c_idx * 12 + 8) * tb_b;
            const uint32_t f_base = 16;
            noc_async_read(self_noc | b_src2, b_mcast_base + my_off, sc_bytes);
            noc_async_write(b_src2, left_noc | (b_mcast_base + my_off), sc_bytes);
            noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + (f_base + c_idx) * 16));
            noc_async_read_barrier();
            flags[(f_base + c_idx) * 4] = 1;
            while (pushed < 8 && flags[(f_base + pushed) * 4] != 0) {
                cb_push_back(cb_b_mcast, 12);
                ++pushed;
            }
            uint32_t slot = c_idx;
            for (uint32_t s = 1; s <= 7; ++s) {
                slot = (slot == 7) ? 0 : (slot + 1);
                const uint32_t f_idx = f_base + slot;
                while (flags[f_idx * 4] == 0) {}
                if (s < 7) {
                    const uint32_t off = (slot * 12 + 8) * tb_b;
                    noc_async_write(b_mcast_base + off, left_noc | (b_mcast_base + off), sc_bytes);
                    noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + f_idx * 16));
                }
                while (pushed < 8 && flags[(f_base + pushed) * 4] != 0) {
                    cb_push_back(cb_b_mcast, 12);
                    ++pushed;
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_b_local, 12);
    }
}
