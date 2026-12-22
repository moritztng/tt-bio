// SPDX-License-Identifier: Apache-2.0
// RISCV_1 (NOC_1): Zero-RTA 8x12 (96-core) fused LN + qkv + gate for [1, 512, 384].
// c_idx == 0 reads & norms row0 (12 tiles) then multicasts to c=1..11;
// c_idx == 1 reads & norms row1 (12 tiles) then multicasts to c=2..11 and unicasts to c=0.
// c_idx == 0..3 compute G (4 N-tiles each); c_idx == 4..11 compute QKV (6 N-tiles + 6 bias tiles each).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);        // 12
    constexpr uint32_t NT_Q = get_compile_time_arg_val(1);      // 48
    constexpr uint32_t W_BAND = get_compile_time_arg_val(2);    // 11 or 12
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
    constexpr auto s_args = TensorAccessorArgs<26>();
    constexpr auto lw_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto lb_args = TensorAccessorArgs<lw_args.next_compile_time_args_offset()>();
    constexpr auto bq_args = TensorAccessorArgs<lb_args.next_compile_time_args_offset()>();

    const uint32_t s_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t lw_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t lb_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t bq_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t lx = 0, ly = 0;
    for (uint32_t i = 0; i < W_BAND; ++i) { if (phys_x[i] == mx) { lx = i; break; } }
    for (uint32_t i = 0; i < 9; ++i)      { if (phys_y[i] == my) { ly = i; break; } }

    const uint32_t r_idx = (ly < 8) ? ly : lx;
    const uint32_t c_idx = (ly < 8) ? lx : 11;
    const uint32_t row0 = r_idx * 2;
    const uint32_t row1 = row0 + 1;
    const bool is_ln0 = (c_idx == 0);
    const bool is_ln1 = (c_idx == 1);
    const bool is_q = (c_idx >= 4);

    constexpr uint32_t cb_a      = tt::CBIndex::c_0;
    constexpr uint32_t cb_bias   = tt::CBIndex::c_2;
    constexpr uint32_t cb_ones   = tt::CBIndex::c_4;
    constexpr uint32_t cb_x      = tt::CBIndex::c_5;
    constexpr uint32_t cb_gamma  = tt::CBIndex::c_6;
    constexpr uint32_t cb_beta   = tt::CBIndex::c_7;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_8;
    constexpr uint32_t cb_eps    = tt::CBIndex::c_9;
    constexpr uint32_t cb_a_loc  = tt::CBIndex::c_14;

    const uint32_t tb_a = get_tile_size(cb_a);
    const uint32_t tb_b = get_tile_size(cb_bias);
    const uint32_t row_bytes = KT * tb_a;

    volatile tt_l1_ptr uint32_t* r0_ready  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* r0_valid  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* r1_ready  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    volatile tt_l1_ptr uint32_t* r1_valid  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
    volatile tt_l1_ptr uint32_t* const_one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    const uint32_t r0_valid_addr  = get_semaphore(1);
    const uint32_t r1_valid_addr  = get_semaphore(6);
    const uint32_t const_one_addr = get_semaphore(4);
    *const_one = 1;

    const uint32_t ry = phys_y[r_idx];
    const uint64_t self_noc = get_noc_addr(mx, my, 0);
    const uint64_t c0_ready_noc = get_noc_addr(phys_x[0], ry, get_semaphore(0));
    const uint64_t c1_ready_noc = get_noc_addr(phys_x[1], ry, get_semaphore(5));
    const uint64_t c0_noc = get_noc_addr(phys_x[0], ry, 0);
    const uint64_t ex_noc = (W_BAND == 11) ? get_noc_addr(phys_x[r_idx], phys_y[8], 0) : 0;

    // On Blackhole NOC_1, multicast start_x >= end_x
    const uint64_t mc_r0 = is_ln0
        ? get_noc_multicast_addr(phys_x[W_BAND - 1], ry, phys_x[1], ry, 0) : 0;
    const uint64_t mc_r1 = is_ln1
        ? get_noc_multicast_addr(phys_x[W_BAND - 1], ry, phys_x[2], ry, 0) : 0;
    constexpr uint32_t ND_R0 = W_BAND - 1;
    constexpr uint32_t ND_R1 = W_BAND - 2;

    // Reserve cb_a (24 tiles = row0[0..11] + row1[12..23]) BEFORE signalling readiness
    cb_reserve_back(cb_a, 2 * KT);
    const uint32_t a_base = get_write_ptr(cb_a);

    if (is_ln0 || is_ln1) {
        const auto s_acc = TensorAccessor(s_args, s_addr);
        const auto lw_acc = TensorAccessor(lw_args, lw_addr);
        const auto lb_acc = TensorAccessor(lb_args, lb_addr);
        const uint32_t my_row = is_ln0 ? row0 : row1;
        // Start DRAM reads first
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
        // Fill scaler & eps fp32 tiles while DRAM reads are in flight
        generate_reduce_scaler(cb_scaler, SCALER_BITS);
        cb_reserve_back(cb_eps, 1);
        volatile tt_l1_ptr uint32_t* ep = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t i = 0; i < 1024; ++i) ep[i] = EPS_BITS;
        cb_push_back(cb_eps, 1);

        // Signal readiness for the OTHER row BEFORE blocking on LN
        if (is_ln0) {
            noc_semaphore_set(r1_valid, 0);
            noc_semaphore_inc(c1_ready_noc, 1);
        } else {
            noc_semaphore_set(r0_valid, 0);
            noc_semaphore_inc(c0_ready_noc, 1);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, KT);
        cb_push_back(cb_gamma, KT);
        cb_push_back(cb_beta, KT);

        // Wait for our LN row to be packed into cb_a_loc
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
        cb_push_back(cb_a, 2 * KT);
    } else {
        // Non-LN core: signal both c=0 and c=1 immediately, then load bias/ones (QKV cols) in parallel!
        noc_semaphore_set(r0_valid, 0);
        noc_semaphore_set(r1_valid, 0);
        noc_semaphore_inc(c0_ready_noc, 1);
        noc_semaphore_inc(c1_ready_noc, 1);
        if (is_q) {
            const uint32_t q_start = (c_idx - 4) * 6;
            const auto bq_acc = TensorAccessor(bq_args, bq_addr);
            cb_reserve_back(cb_bias, 6);
            uint32_t bp = get_write_ptr(cb_bias);
            for (uint32_t j = 0; j < 6; ++j) {
                noc_async_read_page(q_start + j, bq_acc, bp);
                bp += tb_b;
            }
            cb_reserve_back(cb_ones, 2);
            volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
            for (uint32_t i = 0; i < 1024; ++i) op[i] = 0;
            for (uint32_t t = 0; t < 2; ++t) {
                uint32_t b32 = t * 512;
                for (uint32_t r = 0; r < 16; ++r) {
                    op[b32 + r * 8] = 0x00003f80u;
                    op[b32 + 256 + r * 8] = 0x00003f80u;
                }
            }
            cb_push_back(cb_ones, 2);
            noc_async_read_barrier();
            cb_push_back(cb_bias, 6);
        }
        noc_semaphore_wait(r0_valid, 1);
        noc_semaphore_wait(r1_valid, 1);
        cb_push_back(cb_a, 2 * KT);
    }
    (void)NT_Q;
}
