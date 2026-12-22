// SPDX-License-Identifier: Apache-2.0
// RISCV_1 (NOC_1): Zero-RTA 8x8 (64-core) Wormhole/Blackhole fused fc12g -> b_to_a reader & 1-hop Ring All-Gather.
// Pure rectangular 8x8 grid (row sender lx==7, left ring neighbor (lx-1)%8 on NOC_1).
// Stage 1: streams a[2*ly..2*ly+1, 0..23] ONCE (3x16t) into cb_a (48t resident).
// Overlap: preloads gate2 (6t) + resid (6t) and runs 1-hop Ring All-Gather of sc=0 (6t) during sc=1 compute.
// Stage 2: 1-hop Ring All-Gather of sc=1 (6t) on NOC_1 with incremental cb_push_back(cb_b_mcast, 12).
// Layout per ring slot s=0..7 in cb_b_mcast (96t): row0[sc0:0..2, sc1:3..5], row1[sc0:6..8, sc1:9..11].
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
    uint32_t lx = 0, ly = 0;
    for (uint32_t i = 0; i < 8; ++i) { if (phys_x[i] == mx) { lx = i; break; } }
    for (uint32_t i = 0; i < 8; ++i) { if (phys_y[i] == my) { ly = i; break; } }

    const uint32_t row0 = ly * 2, row1 = row0 + 1;
    const uint32_t n_start = lx * 3;
    const bool is_sender = (lx == 7);
    constexpr uint32_t ND = 7;

    const auto a_acc = TensorAccessor(a_args, a_addr);
    const auto g_acc = TensorAccessor(g_args, g_addr);
    const auto r_acc = TensorAccessor(r_args, r_addr);

    constexpr uint32_t cb_a       = tt::CBIndex::c_0;
    constexpr uint32_t cb_b_local = tt::CBIndex::c_3;  // 12t: sc0[r0:0..2, r1:3..5], sc1[r0:6..8, r1:9..11]
    constexpr uint32_t cb_b_mcast = tt::CBIndex::c_4;  // 96t: 8 slots x 12t
    constexpr uint32_t cb_gate2   = tt::CBIndex::c_6;  // 6t
    constexpr uint32_t cb_resid   = tt::CBIndex::c_7;  // 6t
    constexpr uint32_t cb_flags   = tt::CBIndex::c_10; // 16 flags at 16B stride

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

    const uint32_t ry = phys_y[ly];
    const uint64_t s1_mcast = is_sender
        ? get_noc_multicast_addr(phys_x[6], ry, phys_x[0], ry, 0) : 0;
    const uint64_t s1_sready = is_sender
        ? 0 : get_noc_addr(phys_x[7], ry, get_semaphore(0));
    const uint64_t self_noc = get_noc_addr(mx, my, 0);

    const uint32_t left_c = (lx == 0) ? 7u : (lx - 1u);
    const uint64_t left_noc = get_noc_addr(phys_x[left_c], ry, 0);

    // Reserve all 96 tiles of cb_b_mcast & zero 16 ring flags before Stage 1 b=0 barrier.
    cb_reserve_back(cb_b_mcast, 96);
    const uint32_t b_mcast_base = get_write_ptr(cb_b_mcast);
    for (uint32_t i = 0; i < 16; ++i) {
        flags[i * 4] = 0;
    }

    // ---- STAGE 1: Load & multicast a[row0..row1, 0..23] in 3x16t chunks ----
    constexpr uint32_t s1_blk_tiles = 2 * KB1;
    const uint32_t s1_blk_bytes = s1_blk_tiles * tb_a;
    for (uint32_t b = 0; b < NB1; ++b) {
        cb_reserve_back(cb_a, s1_blk_tiles);
        if (is_sender) {
            const uint32_t k0 = b * KB1;
            const uint32_t ptr = get_write_ptr(cb_a);
            uint32_t p0 = ptr, p1 = ptr + KB1 * tb_a;
            uint32_t base0 = row0 * KT1 + k0, base1 = row1 * KT1 + k0;
            for (uint32_t k = 0; k < KB1; ++k) {
                noc_async_read_page(base0 + k, a_acc, p0); p0 += tb_a;
                noc_async_read_page(base1 + k, a_acc, p1); p1 += tb_a;
            }
            noc_async_read_barrier();
            noc_semaphore_wait(s1_ready, ND);
            noc_semaphore_set(s1_ready, 0);
            noc_async_write_multicast(ptr, s1_mcast | ptr, s1_blk_bytes, ND, true);
            noc_semaphore_set_multicast(const_one_addr, s1_mcast | s1_valid_addr, ND, false);
        } else {
            noc_semaphore_set(s1_valid, 0);
            noc_semaphore_inc(s1_sready, 1);
            noc_semaphore_wait(s1_valid, 1);
        }
        cb_push_back(cb_a, s1_blk_tiles);
    }

    // ---- OVERLAP: preload gate2 (6t) & resid (6t) ----
    cb_reserve_back(cb_gate2, 6);
    cb_reserve_back(cb_resid, 6);
    {
        uint32_t gw = get_write_ptr(cb_gate2);
        uint32_t g0 = row0 * G_STRIDE + g_col_off + n_start;
        uint32_t g1 = row1 * G_STRIDE + g_col_off + n_start;
        uint32_t rw = get_write_ptr(cb_resid);
        uint32_t r0 = row0 * NT2 + n_start;
        uint32_t r1 = row1 * NT2 + n_start;
        for (uint32_t c = 0; c < 3; ++c) {
            noc_async_read_page(g0 + c, g_acc, gw + c * tb_g);
            noc_async_read_page(g1 + c, g_acc, gw + (3 + c) * tb_g);
            noc_async_read_page(r0 + c, r_acc, rw + c * tb_r);
            noc_async_read_page(r1 + c, r_acc, rw + (3 + c) * tb_r);
        }
        noc_async_read_barrier();
    }
    cb_push_back(cb_gate2, 6);
    cb_push_back(cb_resid, 6);

    // ---- Helper offsets for 3-tile half-row (6 KB) transfers ----
    const uint32_t q_bytes = 3 * tb_b;

    // ---- STAGE 2A (overlapped with sc=1!): 1-hop Ring All-Gather of sc=0 (row0=3t, row1=3t) ----
    // In slot lx, sc=0 lives at r0: offset 0..2, r1: offset 6..8.
    cb_wait_front(cb_b_local, 6);
    const uint32_t b_src0 = get_read_ptr(cb_b_local);
    {
        const uint32_t r0_off = (lx * 12 + 0) * tb_b;
        const uint32_t r1_off = (lx * 12 + 6) * tb_b;
        noc_async_read(self_noc | b_src0, b_mcast_base + r0_off, q_bytes);
        noc_async_read(self_noc | (b_src0 + q_bytes), b_mcast_base + r1_off, q_bytes);
        noc_async_write(b_src0, left_noc | (b_mcast_base + r0_off), q_bytes);
        noc_async_write(b_src0 + q_bytes, left_noc | (b_mcast_base + r1_off), q_bytes);
        noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + lx * 16));
        flags[lx * 4] = 1;
        uint32_t slot = lx;
        for (uint32_t s = 1; s <= 7; ++s) {
            slot = (slot == 7) ? 0 : (slot + 1);
            while (flags[slot * 4] == 0) {}
            if (s < 7) {
                const uint32_t o0 = (slot * 12 + 0) * tb_b;
                const uint32_t o1 = (slot * 12 + 6) * tb_b;
                noc_async_write(b_mcast_base + o0, left_noc | (b_mcast_base + o0), q_bytes);
                noc_async_write(b_mcast_base + o1, left_noc | (b_mcast_base + o1), q_bytes);
                noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + slot * 16));
            }
        }
    }

    // ---- STAGE 2B: 1-hop Ring All-Gather of sc=1 (row0=3t, row1=3t) with incremental push ----
    // In slot lx, sc=1 lives at r0: offset 3..5, r1: offset 9..11.
    cb_wait_front(cb_b_local, 12);
    const uint32_t b_src1 = b_src0 + 2 * q_bytes;
    uint32_t pushed = 0;
    {
        const uint32_t r0_off = (lx * 12 + 3) * tb_b;
        const uint32_t r1_off = (lx * 12 + 9) * tb_b;
        noc_async_read(self_noc | b_src1, b_mcast_base + r0_off, q_bytes);
        noc_async_read(self_noc | (b_src1 + q_bytes), b_mcast_base + r1_off, q_bytes);
        noc_async_write(b_src1, left_noc | (b_mcast_base + r0_off), q_bytes);
        noc_async_write(b_src1 + q_bytes, left_noc | (b_mcast_base + r1_off), q_bytes);
        noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + (8 + lx) * 16));
        noc_async_read_barrier();
        flags[(8 + lx) * 4] = 1;
        while (pushed < 8 && flags[(8 + pushed) * 4] != 0) {
            cb_push_back(cb_b_mcast, 12);
            ++pushed;
        }
        uint32_t slot = lx;
        for (uint32_t s = 1; s <= 7; ++s) {
            slot = (slot == 7) ? 0 : (slot + 1);
            const uint32_t f_idx = 8 + slot;
            while (flags[f_idx * 4] == 0) {}
            if (s < 7) {
                const uint32_t o0 = (slot * 12 + 3) * tb_b;
                const uint32_t o1 = (slot * 12 + 9) * tb_b;
                noc_async_write(b_mcast_base + o0, left_noc | (b_mcast_base + o0), q_bytes);
                noc_async_write(b_mcast_base + o1, left_noc | (b_mcast_base + o1), q_bytes);
                noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + f_idx * 16));
            }
            while (pushed < 8 && flags[(8 + pushed) * 4] != 0) {
                cb_push_back(cb_b_mcast, 12);
                ++pushed;
            }
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_b_local, 12);
}
