// SPDX-License-Identifier: Apache-2.0
// RISCV_0 (NOC_0): Zero-RTA 8x8 (64-core) Wormhole/Blackhole pipelined DRAM weight streamer + 2x3 output writer.
// Stage 1: w1 blk=0 pipelined in 3x24t chunks (fast compute start), blk=1..5 bulk 72t chunks into db=2 cb_w1.
// Stage 2: w_ba in 8x18t chunks (resident 144t in cb_w2), prefetched during Stage 1, then writes 2x3 output.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT1 = get_compile_time_arg_val(0); // 24
    constexpr uint32_t KB1 = get_compile_time_arg_val(1); // 8
    constexpr uint32_t NB1 = get_compile_time_arg_val(2); // 3
    constexpr uint32_t NT1_TOT = get_compile_time_arg_val(3); // 144
    constexpr uint32_t NT2 = get_compile_time_arg_val(4); // 24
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
    constexpr auto w1_args = TensorAccessorArgs<21>();
    constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    constexpr auto o_args  = TensorAccessorArgs<w2_args.next_compile_time_args_offset()>();

    const uint32_t w1_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w2_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t o_addr  = get_common_arg_val<uint32_t>(2);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t lx = 0, ly = 0;
    for (uint32_t i = 0; i < 8; ++i) { if (phys_x[i] == mx) { lx = i; break; } }
    for (uint32_t i = 0; i < 8; ++i) { if (phys_y[i] == my) { ly = i; break; } }

    const uint32_t row0 = ly * 2, row1 = row0 + 1;
    const uint32_t n2_start = lx * 3;
    const bool is_sender = (ly == 0);
    constexpr uint32_t ND = 7;

    const auto w1_acc = TensorAccessor(w1_args, w1_addr);
    const auto w2_acc = TensorAccessor(w2_args, w2_addr);
    const auto o_acc  = TensorAccessor(o_args,  o_addr);

    constexpr uint32_t cb_w1  = tt::CBIndex::c_1;  // 2 x 72t = 144t
    constexpr uint32_t cb_w2  = tt::CBIndex::c_5;  // 144t (8 x 18t resident)
    constexpr uint32_t cb_out = tt::CBIndex::c_8;  // 6t

    const uint32_t tb_w1 = get_tile_size(cb_w1);
    const uint32_t tb_w2 = get_tile_size(cb_w2);
    const uint32_t tb_o  = get_tile_size(cb_out);

    volatile tt_l1_ptr uint32_t* w_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* w_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    const uint32_t w_valid_addr = get_semaphore(3);

    const uint32_t cx = phys_x[lx];
    const uint64_t mcast_base = is_sender
        ? get_noc_multicast_addr(cx, phys_y[1], cx, phys_y[7], 0) : 0;
    const uint64_t sready_noc = is_sender
        ? 0 : get_noc_addr(cx, phys_y[0], get_semaphore(2));

    if (is_sender) *w_valid = 1;

    // ---- STAGE 1, blk = 0: pipelined 3 x 24t chunks (KB1=8, CW=3) ----
    constexpr uint32_t w1_sub_tiles = 3 * KB1; // 24
    const uint32_t w1_sub_bytes = w1_sub_tiles * tb_w1;
    constexpr uint32_t W1_CORE_STRIDE = 18; // 2 sub-cols x 3 branches x 3 tiles
    for (uint32_t kb = 0; kb < NB1; ++kb) {
        cb_reserve_back(cb_w1, w1_sub_tiles);
        if (is_sender) {
            const uint32_t ptr = get_write_ptr(cb_w1);
            uint32_t p = ptr, tile_id = (kb * KB1) * NT1_TOT + lx * W1_CORE_STRIDE;
            for (uint32_t k = 0; k < KB1; ++k) {
                noc_async_read_page(tile_id,     w1_acc, p);
                noc_async_read_page(tile_id + 1, w1_acc, p + tb_w1);
                noc_async_read_page(tile_id + 2, w1_acc, p + 2 * tb_w1);
                p += 3 * tb_w1; tile_id += NT1_TOT;
            }
            noc_async_read_barrier();
            noc_semaphore_wait(w_ready, ND);
            noc_semaphore_set(w_ready, 0);
            noc_async_write_multicast(ptr, mcast_base | ptr, w1_sub_bytes, ND, true);
            noc_semaphore_set_multicast(w_valid_addr, mcast_base | w_valid_addr, ND, false);
        } else {
            noc_semaphore_set(w_valid, 0);
            noc_semaphore_inc(sready_noc, 1);
            noc_semaphore_wait(w_valid, 1);
        }
        cb_push_back(cb_w1, w1_sub_tiles);
    }

    // ---- STAGE 1, blk = 1..5: bulk 72t chunks into db=2 cb_w1 ----
    const uint32_t w1_blk_bytes = 72 * tb_w1;
    for (uint32_t blk = 1; blk < 6; ++blk) {
        cb_reserve_back(cb_w1, 72);
        if (is_sender) {
            const uint32_t ptr = get_write_ptr(cb_w1);
            uint32_t p = ptr, tile_id = lx * W1_CORE_STRIDE + blk * 3;
            for (uint32_t k = 0; k < KT1; ++k) {
                noc_async_read_page(tile_id,     w1_acc, p);
                noc_async_read_page(tile_id + 1, w1_acc, p + tb_w1);
                noc_async_read_page(tile_id + 2, w1_acc, p + 2 * tb_w1);
                p += 3 * tb_w1; tile_id += NT1_TOT;
            }
            noc_async_read_barrier();
            noc_semaphore_wait(w_ready, ND);
            noc_semaphore_set(w_ready, 0);
            noc_async_write_multicast(ptr, mcast_base | ptr, w1_blk_bytes, ND, true);
            noc_semaphore_set_multicast(w_valid_addr, mcast_base | w_valid_addr, ND, false);
        } else {
            noc_semaphore_set(w_valid, 0);
            noc_semaphore_inc(sready_noc, 1);
            noc_semaphore_wait(w_valid, 1);
        }
        cb_push_back(cb_w1, 72);
    }

    // ---- STAGE 2: prefetch w_ba in 2 x 72t chunks (144t total, 8 ring slots x 18t) ----
    const uint32_t w2_half_bytes = 72 * tb_w2;
    for (uint32_t half = 0; half < 2; ++half) {
        cb_reserve_back(cb_w2, 72);
        if (is_sender) {
            const uint32_t ptr = get_write_ptr(cb_w2);
            uint32_t p = ptr, tile_id = (half * 24) * NT2 + n2_start;
            for (uint32_t k = 0; k < 24; ++k) {
                noc_async_read_page(tile_id,     w2_acc, p);
                noc_async_read_page(tile_id + 1, w2_acc, p + tb_w2);
                noc_async_read_page(tile_id + 2, w2_acc, p + 2 * tb_w2);
                p += 3 * tb_w2; tile_id += NT2;
            }
            noc_async_read_barrier();
            noc_semaphore_wait(w_ready, ND);
            noc_semaphore_set(w_ready, 0);
            noc_async_write_multicast(ptr, mcast_base | ptr, w2_half_bytes, ND, true);
            noc_semaphore_set_multicast(w_valid_addr, mcast_base | w_valid_addr, ND, false);
        } else {
            noc_semaphore_set(w_valid, 0);
            noc_semaphore_inc(sready_noc, 1);
            noc_semaphore_wait(w_valid, 1);
        }
        cb_push_back(cb_w2, 72);
    }

    // ---- Wait for 2x3 output and write to DRAM ----
    cb_wait_front(cb_out, 6);
    const uint32_t ro = get_read_ptr(cb_out);
    uint32_t o0 = row0 * NT2 + n2_start;
    uint32_t o1 = row1 * NT2 + n2_start;
    for (uint32_t c = 0; c < 3; ++c) {
        noc_async_write_page(o0 + c, o_acc, ro + c * tb_o);
        noc_async_write_page(o1 + c, o_acc, ro + (3 + c) * tb_o);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, 6);
}
