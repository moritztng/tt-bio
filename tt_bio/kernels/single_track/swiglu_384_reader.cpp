// SPDX-License-Identifier: Apache-2.0
// RISCV_1 (NOC_1): Zero-RTA 8x12 (96-core) fused LN + SwiGLU 1-hop ring all-gather + resid reader.
// Shape: s [1, 512, 384] (Mt=16, Kt=12) -> hidden 1536 (Ht=48) -> [1, 512, 384] (Nt=12).
// c=0 norms row0, c=1 norms row1 -> multicast cb_a (24t) across row.
// Stage 1 produces sc=0 (4t) and sc=1 (4t) in cb_b_local; 1-hop ring gathers into cb_b_mcast (96t).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);     // 12
    constexpr uint32_t NT = get_compile_time_arg_val(1);     // 12
    constexpr uint32_t W_BAND = get_compile_time_arg_val(2); // 11 or 12
    constexpr uint32_t SCALER_BITS = get_compile_time_arg_val(3);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(4);
    constexpr uint32_t phys_x[12] = {
        get_compile_time_arg_val(5+0),  get_compile_time_arg_val(5+1),  get_compile_time_arg_val(5+2),
        get_compile_time_arg_val(5+3),  get_compile_time_arg_val(5+4),  get_compile_time_arg_val(5+5),
        get_compile_time_arg_val(5+6),  get_compile_time_arg_val(5+7),  get_compile_time_arg_val(5+8),
        get_compile_time_arg_val(5+9),  get_compile_time_arg_val(5+10), get_compile_time_arg_val(5+11),
    };
    constexpr uint32_t phys_y[9] = {
        get_compile_time_arg_val(17+0), get_compile_time_arg_val(17+1), get_compile_time_arg_val(17+2),
        get_compile_time_arg_val(17+3), get_compile_time_arg_val(17+4), get_compile_time_arg_val(17+5),
        get_compile_time_arg_val(17+6), get_compile_time_arg_val(17+7), get_compile_time_arg_val(17+8),
    };
    constexpr auto s_args  = TensorAccessorArgs<26>();
    constexpr auto lw_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto lb_args = TensorAccessorArgs<lw_args.next_compile_time_args_offset()>();
#ifdef HAS_RESID
    constexpr auto r_args  = TensorAccessorArgs<lb_args.next_compile_time_args_offset()>();
#endif

    const uint32_t s_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t lw_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t lb_addr = get_common_arg_val<uint32_t>(2);
#ifdef HAS_RESID
    const uint32_t r_addr  = get_common_arg_val<uint32_t>(3);
#endif

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t lx = 0, ly = 0;
    for (uint32_t i = 0; i < W_BAND; ++i) { if (phys_x[i] == mx) { lx = i; break; } }
    for (uint32_t i = 0; i < 9; ++i)      { if (phys_y[i] == my) { ly = i; break; } }

    const uint32_t r_idx = (ly < 8) ? ly : lx;
    const uint32_t c_idx = (ly < 8) ? lx : 11;
    const uint32_t row0 = r_idx * 2, row1 = row0 + 1;
    const bool is_ln0 = (c_idx == 0);
    const bool is_ln1 = (c_idx == 1);
    const uint32_t ry = phys_y[r_idx];

    constexpr uint32_t cb_a       = tt::CBIndex::c_0;  // 24t bf16
    constexpr uint32_t cb_b_local = tt::CBIndex::c_3;  // 8t bf16
    constexpr uint32_t cb_b_mcast = tt::CBIndex::c_4;  // 96t bf16
    constexpr uint32_t cb_resid   = tt::CBIndex::c_6;  // 2t bf16
    constexpr uint32_t cb_flags   = tt::CBIndex::c_8;  // 1t (24 flags at 16B stride)
    constexpr uint32_t cb_x       = tt::CBIndex::c_9;  // 12t bf16
    constexpr uint32_t cb_gamma   = tt::CBIndex::c_10; // 12t bf16
    constexpr uint32_t cb_beta    = tt::CBIndex::c_11; // 12t bf16
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_12; // 1t fp32
    constexpr uint32_t cb_eps     = tt::CBIndex::c_13; // 1t fp32
    constexpr uint32_t cb_a_loc   = tt::CBIndex::c_19; // 12t bf16

    const uint32_t tb_a = get_tile_size(cb_a);
    const uint32_t tb_b = get_tile_size(cb_b_local);
    const uint32_t row_bytes = KT * tb_a;
    const uint32_t half_bytes = 4 * tb_b;

    volatile tt_l1_ptr uint32_t* r0_ready  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* r0_valid  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* r1_ready  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    volatile tt_l1_ptr uint32_t* r1_valid  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
    volatile tt_l1_ptr uint32_t* const_one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    const uint32_t r0_valid_addr  = get_semaphore(1);
    const uint32_t r1_valid_addr  = get_semaphore(6);
    const uint32_t const_one_addr = get_semaphore(4);
    *const_one = 1;

    const uint32_t flags_base = get_write_ptr(cb_flags);
    volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags_base);

    const uint64_t self_noc = get_noc_addr(mx, my, 0);
    const uint64_t c0_ready_noc = get_noc_addr(phys_x[0], ry, get_semaphore(0));
    const uint64_t c1_ready_noc = get_noc_addr(phys_x[1], ry, get_semaphore(5));
    const uint64_t c0_noc = get_noc_addr(phys_x[0], ry, 0);
    const uint64_t ex_noc = (W_BAND == 11) ? get_noc_addr(phys_x[r_idx], phys_y[8], 0) : 0;

    const uint32_t left_c = (c_idx == 0) ? 11u : (c_idx - 1u);
    const uint32_t left_x = (left_c < W_BAND) ? phys_x[left_c] : phys_x[r_idx];
    const uint32_t left_y = (left_c < W_BAND) ? ry : phys_y[8];
    const uint64_t left_noc = get_noc_addr(left_x, left_y, 0);

    const uint64_t mc_r0 = is_ln0
        ? get_noc_multicast_addr(phys_x[W_BAND - 1], ry, phys_x[1], ry, 0) : 0;
    const uint64_t mc_r1 = is_ln1
        ? get_noc_multicast_addr(phys_x[W_BAND - 1], ry, phys_x[2], ry, 0) : 0;
    constexpr uint32_t ND_R0 = W_BAND - 1;
    constexpr uint32_t ND_R1 = W_BAND - 2;

    // Reserve cb_a, cb_b_mcast, and zero ring flags BEFORE the LN barrier (guarantees neighbor flags are 0!)
    cb_reserve_back(cb_a, 2 * KT);
    cb_reserve_back(cb_b_mcast, 96);
    const uint32_t a_base = get_write_ptr(cb_a);
    const uint32_t b_mcast_base = get_write_ptr(cb_b_mcast);
    for (uint32_t i = 0; i < 24; ++i) flags[i * 4] = 0;

#ifdef HAS_RESID
    const auto r_acc = TensorAccessor(r_args, r_addr);
    cb_reserve_back(cb_resid, 2);
    uint32_t pr = get_write_ptr(cb_resid);
    const uint32_t tb_r = get_tile_size(cb_resid);
    noc_async_read_page(row0 * NT + c_idx, r_acc, pr);
    noc_async_read_page(row1 * NT + c_idx, r_acc, pr + tb_r);
#endif

    if (is_ln0 || is_ln1) {
        const auto s_acc  = TensorAccessor(s_args, s_addr);
        const auto lw_acc = TensorAccessor(lw_args, lw_addr);
        const auto lb_acc = TensorAccessor(lb_args, lb_addr);
        const uint32_t my_row = is_ln0 ? row0 : row1;
        cb_reserve_back(cb_x, KT);
        cb_reserve_back(cb_gamma, KT);
        cb_reserve_back(cb_beta, KT);
        uint32_t px = get_write_ptr(cb_x);
        uint32_t pg = get_write_ptr(cb_gamma);
        uint32_t pb = get_write_ptr(cb_beta);
        const uint32_t tb_x = get_tile_size(cb_x);
        const uint32_t tb_g = get_tile_size(cb_gamma);
        const uint32_t tb_bt = get_tile_size(cb_beta);
        for (uint32_t k = 0; k < KT; ++k) {
            noc_async_read_page(my_row * KT + k, s_acc, px); px += tb_x;
            noc_async_read_page(k, lw_acc, pg); pg += tb_g;
            noc_async_read_page(k, lb_acc, pb); pb += tb_bt;
        }
        generate_reduce_scaler(cb_scaler, SCALER_BITS);
        cb_reserve_back(cb_eps, 1);
        volatile tt_l1_ptr uint32_t* ep = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t i = 0; i < 1024; ++i) ep[i] = EPS_BITS;
        cb_push_back(cb_eps, 1);

        if (is_ln0) { noc_semaphore_set(r1_valid, 0); noc_semaphore_inc(c1_ready_noc, 1); }
        else        { noc_semaphore_set(r0_valid, 0); noc_semaphore_inc(c0_ready_noc, 1); }
        noc_async_read_barrier();
        cb_push_back(cb_x, KT);
        cb_push_back(cb_gamma, KT);
        cb_push_back(cb_beta, KT);
#ifdef HAS_RESID
        cb_push_back(cb_resid, 2);
#endif
        cb_wait_front(cb_a_loc, KT);
        const uint32_t loc_ptr = get_read_ptr(cb_a_loc);
        if (is_ln0) {
            noc_async_read(self_noc | loc_ptr, a_base, row_bytes);
            noc_semaphore_wait(r0_ready, 11);
            noc_semaphore_set(r0_ready, 0);
            noc_async_write_multicast(loc_ptr, mc_r0 | a_base, row_bytes, ND_R0, true);
            noc_semaphore_set_multicast(const_one_addr, mc_r0 | r0_valid_addr, ND_R0, false);
            if constexpr (W_BAND == 11) {
                noc_async_write(loc_ptr, ex_noc | a_base, row_bytes);
                noc_semaphore_set_remote(const_one_addr, ex_noc | r0_valid_addr);
            }
            noc_semaphore_wait(r1_valid, 1);
        } else {
            const uint32_t r1_off = a_base + row_bytes;
            noc_async_read(self_noc | loc_ptr, r1_off, row_bytes);
            noc_semaphore_wait(r1_ready, 11);
            noc_semaphore_set(r1_ready, 0);
            noc_async_write_multicast(loc_ptr, mc_r1 | r1_off, row_bytes, ND_R1, true);
            noc_semaphore_set_multicast(const_one_addr, mc_r1 | r1_valid_addr, ND_R1, false);
            noc_async_write(loc_ptr, c0_noc | r1_off, row_bytes);
            noc_semaphore_set_remote(const_one_addr, c0_noc | r1_valid_addr);
            if constexpr (W_BAND == 11) {
                noc_async_write(loc_ptr, ex_noc | r1_off, row_bytes);
                noc_semaphore_set_remote(const_one_addr, ex_noc | r1_valid_addr);
            }
            noc_semaphore_wait(r0_valid, 1);
        }
        noc_async_read_barrier();
        noc_async_write_barrier();
        cb_pop_front(cb_a_loc, KT);
    } else {
        noc_semaphore_set(r0_valid, 0);
        noc_semaphore_set(r1_valid, 0);
        noc_semaphore_inc(c0_ready_noc, 1);
        noc_semaphore_inc(c1_ready_noc, 1);
#ifdef HAS_RESID
        noc_async_read_barrier();
        cb_push_back(cb_resid, 2);
#endif
        noc_semaphore_wait(r0_valid, 1);
        noc_semaphore_wait(r1_valid, 1);
    }
    cb_push_back(cb_a, 2 * KT);

    // ---- STAGE 2A (overlapped with sc=1!): 1-hop Ring All-Gather of sc=0 (4 tiles = 8 KB) ----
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

    // ---- STAGE 2B: 1-hop Ring All-Gather of sc=1 (4 tiles = 8 KB) with incremental push ----
    cb_wait_front(cb_b_local, 8);
    const uint32_t b_src1 = b_src0 + half_bytes;
    uint32_t pushed = 0;
    {
        const uint32_t my_off = c_idx * 8 * tb_b + half_bytes;
        noc_async_read(self_noc | b_src1, b_mcast_base + my_off, half_bytes);
        noc_async_write(b_src1, left_noc | (b_mcast_base + my_off), half_bytes);
        noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + (12 + c_idx) * 16));
        noc_async_read_barrier();
        flags[(12 + c_idx) * 4] = 1;
        while (pushed < 12 && flags[(12 + pushed) * 4] != 0) {
            cb_push_back(cb_b_mcast, 8);
            ++pushed;
        }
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
            while (pushed < 12 && flags[(12 + pushed) * 4] != 0) {
                cb_push_back(cb_b_mcast, 8);
                ++pushed;
            }
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_b_local, 8);
}
