// SPDX-License-Identifier: Apache-2.0
// RISCV_0 (NOC_0): Zero-RTA 8x8 (64-core) Wormhole pipelined DRAM weight streamer + 2x3 output writer.
// Stage 1: blk=0 pipelined in 3x16t chunks, blk=1..5 bulk 48t chunks (3 sub-cols x 2 branches).
// Stage 2: w_ba in 2x72t bulk chunks (24 K-tiles x 3 N-tiles per half), then writes 2x3 output.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT1 = get_compile_time_arg_val(0); // 24
    constexpr uint32_t KB1 = get_compile_time_arg_val(1); // 8
    constexpr uint32_t NB1 = get_compile_time_arg_val(2); // 3
    constexpr uint32_t NT1_TOT = get_compile_time_arg_val(3); // 96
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
    uint32_t c_idx = 0, r_idx = 0;
    for (uint32_t i = 0; i < 8; ++i) { if (phys_x[i] == mx) { c_idx = i; break; } }
    for (uint32_t i = 0; i < 8; ++i) { if (phys_y[i] == my) { r_idx = i; break; } }

#ifndef FC12G_M_CHUNKS
#define FC12G_M_CHUNKS 1
#endif
    const uint32_t row0_base = r_idx * 2, n2_start = c_idx * 3;
    const bool is_sender = (r_idx == 0);
    constexpr uint32_t ND = 7;

    const auto w1_acc = TensorAccessor(w1_args, w1_addr);
    const auto w2_acc = TensorAccessor(w2_args, w2_addr);
    const auto o_acc  = TensorAccessor(o_args,  o_addr);

    constexpr uint32_t cb_w1  = tt::CBIndex::c_1;
    constexpr uint32_t cb_w2  = tt::CBIndex::c_5;
    constexpr uint32_t cb_out = tt::CBIndex::c_8;

    const uint32_t tb_w1 = get_tile_size(cb_w1);
    const uint32_t tb_w2 = get_tile_size(cb_w2);
    const uint32_t tb_o  = get_tile_size(cb_out);

    volatile tt_l1_ptr uint32_t* w_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* w_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    const uint32_t w_valid_addr = get_semaphore(3);

    const uint64_t mcast_base = is_sender
        ? get_noc_multicast_addr(phys_x[c_idx], phys_y[1], phys_x[c_idx], phys_y[7], 0)
        : 0;
    const uint64_t sready_noc = !is_sender
        ? get_noc_addr(phys_x[c_idx], phys_y[0], get_semaphore(2))
        : 0;

    if (is_sender) *w_valid = 1;

    constexpr uint32_t W1_CORE_STRIDE = 12; // 3 sub-cols x 2 branches x 2 N-tiles
    constexpr uint32_t W1_NBLKS = 6;        // 3 sub-cols x 2 branches

    // ---- STAGE 1, blk = 0: pipelined 3 x 16t chunks ----
    constexpr uint32_t w1_sub_tiles = 2 * KB1;
    const uint32_t w1_sub_bytes = w1_sub_tiles * tb_w1;
    for (uint32_t kb = 0; kb < NB1; ++kb) {
        cb_reserve_back(cb_w1, w1_sub_tiles);
        if (is_sender) {
            const uint32_t ptr = get_write_ptr(cb_w1);
            uint32_t p = ptr, tile_id = (kb * KB1) * NT1_TOT + c_idx * W1_CORE_STRIDE;
            for (uint32_t k = 0; k < KB1; ++k) {
                noc_async_read_page(tile_id,     w1_acc, p);
                noc_async_read_page(tile_id + 1, w1_acc, p + tb_w1);
                p += 2 * tb_w1; tile_id += NT1_TOT;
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

    // ---- STAGE 1, blk = 1..5: bulk 48t chunks ----
    const uint32_t w1_blk_bytes = 48 * tb_w1;
    for (uint32_t blk = 1; blk < W1_NBLKS; ++blk) {
        cb_reserve_back(cb_w1, 48);
        if (is_sender) {
            const uint32_t ptr = get_write_ptr(cb_w1);
            uint32_t p = ptr, tile_id = c_idx * W1_CORE_STRIDE + blk * 2;
            for (uint32_t k = 0; k < KT1; ++k) {
                noc_async_read_page(tile_id,     w1_acc, p);
                noc_async_read_page(tile_id + 1, w1_acc, p + tb_w1);
                p += 2 * tb_w1; tile_id += NT1_TOT;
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
        cb_push_back(cb_w1, 48);
    }

    // ---- STAGE 2: ALL 144 tiles of w_ba in 2 x 72t bulk chunks (24 K-tiles x 3 N-tiles) ----
    const uint32_t w2_blk_bytes = 72 * tb_w2;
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
            noc_async_write_multicast(ptr, mcast_base | ptr, w2_blk_bytes, ND, true);
            noc_semaphore_set_multicast(w_valid_addr, mcast_base | w_valid_addr, ND, false);
        } else {
            noc_semaphore_set(w_valid, 0);
            noc_semaphore_inc(sready_noc, 1);
            noc_semaphore_wait(w_valid, 1);
        }
        cb_push_back(cb_w2, 72);
    }

    // ---- Output write (2x3 tiles per chunk) ----
    for (uint32_t mc = 0; mc < FC12G_M_CHUNKS; ++mc) {
        const uint32_t row0 = mc * 16 + row0_base, row1 = row0 + 1;
        cb_wait_front(cb_out, 6);
        const uint32_t ro = get_read_ptr(cb_out);
#ifdef M_VALID_TILES
        if (row0 < M_VALID_TILES) {
            for (uint32_t j = 0; j < 3; ++j)
                noc_async_write_page(row0 * NT2 + n2_start + j, o_acc, ro + j * tb_o);
        }
        if (row1 < M_VALID_TILES) {
            for (uint32_t j = 0; j < 3; ++j)
                noc_async_write_page(row1 * NT2 + n2_start + j, o_acc, ro + (3 + j) * tb_o);
        }
#else
        for (uint32_t j = 0; j < 3; ++j)
            noc_async_write_page(row0 * NT2 + n2_start + j, o_acc, ro + j * tb_o);
        for (uint32_t j = 0; j < 3; ++j)
            noc_async_write_page(row1 * NT2 + n2_start + j, o_acc, ro + (3 + j) * tb_o);
#endif
        noc_async_write_barrier();
        cb_pop_front(cb_out, 6);
    }
}
