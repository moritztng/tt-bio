// SPDX-License-Identifier: Apache-2.0
// RISCV_0 (NOC_0): Zero-RTA fused qkv+gate_proj (8 x C_GRID) weight streamer + dual-output writer.
// Pipelined ns=0 in 3x16t chunks, bulk 48t chunks for ns>=1; writes qkv_out (nt < 96) or g_out (nt >= 96).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);       // 24
    constexpr uint32_t KB_IN0 = get_compile_time_arg_val(1);   // 8
    constexpr uint32_t NB_IN0 = get_compile_time_arg_val(2);   // 3
    constexpr uint32_t NT_Q = get_compile_time_arg_val(3);     // 96
    constexpr uint32_t NT_G = get_compile_time_arg_val(4);     // 32
    constexpr uint32_t N_STRIDE = get_compile_time_arg_val(5); // 10 or 8
    constexpr uint32_t W_BAND = get_compile_time_arg_val(6);   // 11 or 13
    constexpr uint32_t C_GRID = get_compile_time_arg_val(7);   // 13 or 16
    constexpr uint32_t NT_TOT = get_compile_time_arg_val(8);   // 128
    constexpr uint32_t phys_x[13] = {
        get_compile_time_arg_val(9),  get_compile_time_arg_val(10), get_compile_time_arg_val(11),
        get_compile_time_arg_val(12), get_compile_time_arg_val(13), get_compile_time_arg_val(14),
        get_compile_time_arg_val(15), get_compile_time_arg_val(16), get_compile_time_arg_val(17),
        get_compile_time_arg_val(18), get_compile_time_arg_val(19), get_compile_time_arg_val(20),
        get_compile_time_arg_val(21),
    };
    constexpr uint32_t phys_y[10] = {
        get_compile_time_arg_val(22), get_compile_time_arg_val(23), get_compile_time_arg_val(24),
        get_compile_time_arg_val(25), get_compile_time_arg_val(26), get_compile_time_arg_val(27),
        get_compile_time_arg_val(28), get_compile_time_arg_val(29), get_compile_time_arg_val(30),
        get_compile_time_arg_val(31),
    };
    constexpr auto wq_args = TensorAccessorArgs<32>();
    constexpr auto wg_args = TensorAccessorArgs<wq_args.next_compile_time_args_offset()>();
    constexpr auto oq_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();
    constexpr auto og_args = TensorAccessorArgs<oq_args.next_compile_time_args_offset()>();

    const uint32_t wq_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wg_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t oq_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t og_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t lx = 0, ly = 0;
    for (uint32_t i = 0; i < W_BAND; ++i) { if (phys_x[i] == mx) { lx = i; break; } }
    for (uint32_t i = 0; i < 10; ++i)     { if (phys_y[i] == my) { ly = i; break; } }

    uint32_t r_idx, c_idx;
    if (ly < 8) {
        r_idx = ly;
        c_idx = lx;
    } else if (lx < 8) {
        r_idx = lx;
        c_idx = W_BAND + (ly - 8);
    } else {
        r_idx = (ly == 8) ? (lx - 8) : (5 + (lx - 8));
        c_idx = 15;
    }

    const uint32_t row0 = r_idx * 2, row1 = row0 + 1;
    const uint32_t n_start = c_idx * N_STRIDE;
    const uint32_t n_end = (n_start + N_STRIDE < NT_TOT) ? (n_start + N_STRIDE) : NT_TOT;
    const uint32_t n_sub = (n_end - n_start) / 2;
    const bool is_sender = (r_idx == 0);

    const auto wq_acc = TensorAccessor(wq_args, wq_addr);
    const auto wg_acc = TensorAccessor(wg_args, wg_addr);
    const auto oq_acc = TensorAccessor(oq_args, oq_addr);
    const auto og_acc = TensorAccessor(og_args, og_addr);

    constexpr uint32_t cb_w = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_4;
    const uint32_t tb_w = get_tile_size(cb_w);
    const uint32_t tb_o = get_tile_size(cb_out);

    volatile tt_l1_ptr uint32_t* w_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* w_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    const uint32_t w_valid_addr = get_semaphore(3);
    const uint32_t const_one_addr = get_semaphore(4);

    // Column multicast setup (NOC_0)
    const bool split_mcast = (c_idx == 15);
    uint64_t mcast0 = 0, mcast1 = 0, sready_noc = 0;
    if (is_sender) {
        *w_valid = 1;
        if (c_idx < W_BAND) {
            mcast0 = get_noc_multicast_addr(phys_x[c_idx], phys_y[1], phys_x[c_idx], phys_y[7], 0);
        } else if (c_idx < W_BAND + 2) {
            const uint32_t fy = phys_y[8 + (c_idx - W_BAND)];
            mcast0 = get_noc_multicast_addr(phys_x[1], fy, phys_x[7], fy, 0);
        } else {
            // c_idx == 15 (W_BAND == 13): sender (8,8) -> (9..12,8) (4) + (8..10,9) (3)
            mcast0 = get_noc_multicast_addr(phys_x[9], phys_y[8], phys_x[12], phys_y[8], 0);
            mcast1 = get_noc_multicast_addr(phys_x[8], phys_y[9], phys_x[10], phys_y[9], 0);
        }
    } else {
        if (c_idx < W_BAND) {
            sready_noc = get_noc_addr(phys_x[c_idx], phys_y[0], get_semaphore(2));
        } else if (c_idx < W_BAND + 2) {
            sready_noc = get_noc_addr(phys_x[0], phys_y[8 + (c_idx - W_BAND)], get_semaphore(2));
        } else {
            sready_noc = get_noc_addr(phys_x[8], phys_y[8], get_semaphore(2));
        }
    }

    auto send_w = [&](uint32_t ptr, uint32_t bytes) {
        noc_semaphore_wait(w_ready, 7);
        noc_semaphore_set(w_ready, 0);
        if (!split_mcast) {
            noc_async_write_multicast(ptr, mcast0 | ptr, bytes, 7, true);
            noc_semaphore_set_multicast(w_valid_addr, mcast0 | w_valid_addr, 7, false);
        } else {
            noc_async_write_multicast(ptr, mcast0 | ptr, bytes, 4, true);
            noc_semaphore_set_multicast(w_valid_addr, mcast0 | w_valid_addr, 4, false);
            noc_async_write_multicast(ptr, mcast1 | ptr, bytes, 3, true);
            noc_semaphore_set_multicast(w_valid_addr, mcast1 | w_valid_addr, 3, false);
        }
    };

    // Sub-strip 0: pipelined in 3 x 16t chunks so compute starts immediately
    {
        const uint32_t nt0 = n_start;
        const bool is_g = (nt0 >= NT_Q);
        const uint32_t w_stride = is_g ? NT_G : NT_Q;
        const uint32_t w_col = is_g ? (nt0 - NT_Q) : nt0;
        constexpr uint32_t sub_tiles = 2 * KB_IN0;
        const uint32_t sub_bytes = sub_tiles * tb_w;
        for (uint32_t kb = 0; kb < NB_IN0; ++kb) {
            cb_reserve_back(cb_w, sub_tiles);
            if (is_sender) {
                const uint32_t ptr = get_write_ptr(cb_w);
                uint32_t p = ptr, tile_id = (kb * KB_IN0) * w_stride + w_col;
                for (uint32_t k = 0; k < KB_IN0; ++k) {
                    if (is_g) {
                        noc_async_read_page(tile_id,     wg_acc, p);
                        noc_async_read_page(tile_id + 1, wg_acc, p + tb_w);
                    } else {
                        noc_async_read_page(tile_id,     wq_acc, p);
                        noc_async_read_page(tile_id + 1, wq_acc, p + tb_w);
                    }
                    p += 2 * tb_w;
                    tile_id += w_stride;
                }
                noc_async_read_barrier();
                send_w(ptr, sub_bytes);
            } else {
                noc_semaphore_set(w_valid, 0);
                noc_semaphore_inc(sready_noc, 1);
                noc_semaphore_wait(w_valid, 1);
            }
            cb_push_back(cb_w, sub_tiles);
        }
    }

    // Sub-strips 1 .. n_sub-1: bulk 48t chunks into double-buffered cb_w
    const uint32_t blk_bytes = 48 * tb_w;
    for (uint32_t ns = 1; ns < n_sub; ++ns) {
        const uint32_t nt0 = n_start + ns * 2;
        const bool is_g = (nt0 >= NT_Q);
        const uint32_t w_stride = is_g ? NT_G : NT_Q;
        const uint32_t w_col = is_g ? (nt0 - NT_Q) : nt0;
        cb_reserve_back(cb_w, 48);
        if (is_sender) {
            const uint32_t ptr = get_write_ptr(cb_w);
            uint32_t p = ptr, tile_id = w_col;
            for (uint32_t k = 0; k < KT; ++k) {
                if (is_g) {
                    noc_async_read_page(tile_id,     wg_acc, p);
                    noc_async_read_page(tile_id + 1, wg_acc, p + tb_w);
                } else {
                    noc_async_read_page(tile_id,     wq_acc, p);
                    noc_async_read_page(tile_id + 1, wq_acc, p + tb_w);
                }
                p += 2 * tb_w;
                tile_id += w_stride;
            }
            noc_async_read_barrier();
            send_w(ptr, blk_bytes);
        } else {
            noc_semaphore_set(w_valid, 0);
            noc_semaphore_inc(sready_noc, 1);
            noc_semaphore_wait(w_valid, 1);
        }
        cb_push_back(cb_w, 48);
    }

    // Write outputs (cb_out sized to n_sub * 4 so zero barriers until kernel end!)
    for (uint32_t ns = 0; ns < n_sub; ++ns) {
        const uint32_t nt0 = n_start + ns * 2;
        const bool is_g = (nt0 >= NT_Q);
        const uint32_t o_stride = is_g ? NT_G : NT_Q;
        const uint32_t o_col = is_g ? (nt0 - NT_Q) : nt0;
        cb_wait_front(cb_out, 4);
        const uint32_t ro = get_read_ptr(cb_out);
        if (is_g) {
            noc_async_write_page(row0 * o_stride + o_col,     og_acc, ro);
            noc_async_write_page(row0 * o_stride + o_col + 1, og_acc, ro + tb_o);
            noc_async_write_page(row1 * o_stride + o_col,     og_acc, ro + 2 * tb_o);
            noc_async_write_page(row1 * o_stride + o_col + 1, og_acc, ro + 3 * tb_o);
        } else {
            noc_async_write_page(row0 * o_stride + o_col,     oq_acc, ro);
            noc_async_write_page(row0 * o_stride + o_col + 1, oq_acc, ro + tb_o);
            noc_async_write_page(row1 * o_stride + o_col,     oq_acc, ro + 2 * tb_o);
            noc_async_write_page(row1 * o_stride + o_col + 1, oq_acc, ro + 3 * tb_o);
        }
        cb_pop_front(cb_out, 4);
    }
    noc_async_write_barrier();
    // Make sure unused var warning cannot happen if needed
    (void)const_one_addr;
}
