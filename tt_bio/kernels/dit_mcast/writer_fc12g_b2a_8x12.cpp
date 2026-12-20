// SPDX-License-Identifier: Apache-2.0
// RISCV_0 (NOC_0): Zero-RTA 8x12 (96-core) pipelined DRAM weight streamer + 2x2 output writer.
// Stage 1: blk=0 pipelined in 3x16t chunks (fast compute start), blk=1..5 bulk 48t chunks into db=2 cb_w1.
// Stage 2: w_ba in 2x48t bulk chunks into cb_w2 (96t), prefetched during Stage 1, then writes 2x2 output.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT1 = get_compile_time_arg_val(0); // 24
    constexpr uint32_t KB1 = get_compile_time_arg_val(1); // 8
    constexpr uint32_t NB1 = get_compile_time_arg_val(2); // 3
    constexpr uint32_t NT1_TOT = get_compile_time_arg_val(3); // 144
    constexpr uint32_t NT2 = get_compile_time_arg_val(4); // 24
    constexpr uint32_t W_BAND = get_compile_time_arg_val(5); // 11 or 12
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
#ifndef FC12G_M_CHUNKS
#define FC12G_M_CHUNKS 1
#endif
    const uint32_t row0_base = r_idx * 2, n2_start = c_idx * 2;
    const bool is_sender = (r_idx == 0);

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
        ? ((c_idx < W_BAND)
            ? get_noc_multicast_addr(phys_x[c_idx], phys_y[1], phys_x[c_idx], phys_y[7], 0)
            : get_noc_multicast_addr(phys_x[1], phys_y[8], phys_x[7], phys_y[8], 0))
        : 0;
    const uint64_t sready_noc = !is_sender
        ? ((c_idx < W_BAND)
            ? get_noc_addr(phys_x[c_idx], phys_y[0], get_semaphore(2))
            : get_noc_addr(phys_x[0], phys_y[8], get_semaphore(2)))
        : 0;

    if (is_sender) *w_valid = 1;

    // ---- STAGE 1, blk = 0: pipelined 3 x 16t chunks so compute starts immediately ----
    constexpr uint32_t w1_sub_tiles = 2 * KB1;
    const uint32_t w1_sub_bytes = w1_sub_tiles * tb_w1;
    for (uint32_t kb = 0; kb < NB1; ++kb) {
        cb_reserve_back(cb_w1, w1_sub_tiles);
        if (is_sender) {
            const uint32_t ptr = get_write_ptr(cb_w1);
#ifdef FC12G_TWO_PROD
            constexpr uint32_t W1_CORE_STRIDE = 8;
#else
            constexpr uint32_t W1_CORE_STRIDE = 12;
#endif
            uint32_t p = ptr, tile_id = (kb * KB1) * NT1_TOT + c_idx * W1_CORE_STRIDE;
            for (uint32_t k = 0; k < KB1; ++k) {
                noc_async_read_page(tile_id,     w1_acc, p);
                noc_async_read_page(tile_id + 1, w1_acc, p + tb_w1);
                p += 2 * tb_w1; tile_id += NT1_TOT;
            }
            noc_async_read_barrier();
            noc_semaphore_wait(w_ready, 7);
            noc_semaphore_set(w_ready, 0);
            noc_async_write_multicast(ptr, mcast_base | ptr, w1_sub_bytes, 7, true);
            noc_semaphore_set_multicast(w_valid_addr, mcast_base | w_valid_addr, 7, false);
        } else {
            noc_semaphore_set(w_valid, 0);
            noc_semaphore_inc(sready_noc, 1);
            noc_semaphore_wait(w_valid, 1);
        }
        cb_push_back(cb_w1, w1_sub_tiles);
    }

    // ---- STAGE 1, blk = 1..5: bulk 48t chunks into db=2 cb_w1 ----
    const uint32_t w1_blk_bytes = 48 * tb_w1;
#ifdef FC12G_TWO_PROD
    constexpr uint32_t W1_NBLKS = 4;
    constexpr uint32_t W1_CORE_STRIDE2 = 8;
#else
    constexpr uint32_t W1_NBLKS = 6;
    constexpr uint32_t W1_CORE_STRIDE2 = 12;
#endif
    for (uint32_t blk = 1; blk < W1_NBLKS; ++blk) {
        cb_reserve_back(cb_w1, 48);
        if (is_sender) {
            const uint32_t ptr = get_write_ptr(cb_w1);
            uint32_t p = ptr, tile_id = c_idx * W1_CORE_STRIDE2 + blk * 2;
            for (uint32_t k = 0; k < KT1; ++k) {
                noc_async_read_page(tile_id,     w1_acc, p);
                noc_async_read_page(tile_id + 1, w1_acc, p + tb_w1);
                p += 2 * tb_w1; tile_id += NT1_TOT;
            }
            noc_async_read_barrier();
            noc_semaphore_wait(w_ready, 7);
            noc_semaphore_set(w_ready, 0);
            noc_async_write_multicast(ptr, mcast_base | ptr, w1_blk_bytes, 7, true);
            noc_semaphore_set_multicast(w_valid_addr, mcast_base | w_valid_addr, 7, false);
        } else {
            noc_semaphore_set(w_valid, 0);
            noc_semaphore_inc(sready_noc, 1);
            noc_semaphore_wait(w_valid, 1);
        }
        cb_push_back(cb_w1, 48);
    }

    // ---- STAGE 2: ALL 96 tiles of w_ba in 2 x 48t bulk chunks ----
    const uint32_t w2_blk_bytes = 48 * tb_w2;
    for (uint32_t half = 0; half < 2; ++half) {
        cb_reserve_back(cb_w2, 48);
        if (is_sender) {
            const uint32_t ptr = get_write_ptr(cb_w2);
            uint32_t p = ptr, tile_id = (half * 24) * NT2 + n2_start;
            for (uint32_t k = 0; k < 24; ++k) {
                noc_async_read_page(tile_id,     w2_acc, p);
                noc_async_read_page(tile_id + 1, w2_acc, p + tb_w2);
                p += 2 * tb_w2; tile_id += NT2;
            }
            noc_async_read_barrier();
            noc_semaphore_wait(w_ready, 7);
            noc_semaphore_set(w_ready, 0);
            noc_async_write_multicast(ptr, mcast_base | ptr, w2_blk_bytes, 7, true);
            noc_semaphore_set_multicast(w_valid_addr, mcast_base | w_valid_addr, 7, false);
        } else {
            noc_semaphore_set(w_valid, 0);
            noc_semaphore_inc(sready_noc, 1);
            noc_semaphore_wait(w_valid, 1);
        }
        cb_push_back(cb_w2, 48);
    }

    // ---- Output write (2x2 tiles per chunk) ----
    for (uint32_t mc = 0; mc < FC12G_M_CHUNKS; ++mc) {
        const uint32_t row0 = mc * 16 + row0_base, row1 = row0 + 1;
        cb_wait_front(cb_out, 4);
        const uint32_t ro = get_read_ptr(cb_out);
        noc_async_write_page(row0 * NT2 + n2_start,     o_acc, ro);
        noc_async_write_page(row0 * NT2 + n2_start + 1, o_acc, ro + tb_o);
        noc_async_write_page(row1 * NT2 + n2_start,     o_acc, ro + 2 * tb_o);
        noc_async_write_page(row1 * NT2 + n2_start + 1, o_acc, ro + 3 * tb_o);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 4);
    }
}
