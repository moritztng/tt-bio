// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Split-K 2D-multicast dW = A^T @ B writer for operand B ([K, N], DRAM interleaved) + output C
// ([M, N], fp32 DRAM interleaved) with one-shot cross-split L1 reduction into split 0.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t pm = get_compile_time_arg_val(1);
    constexpr uint32_t pn = get_compile_time_arg_val(2);
    constexpr uint32_t K_blk = get_compile_time_arg_val(3);
    constexpr uint32_t in1_tile_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t out_tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t n_splits = get_compile_time_arg_val(6);
    constexpr uint32_t sub_h = get_compile_time_arg_val(7);
    constexpr uint32_t sub_w = get_compile_time_arg_val(8);
    constexpr uint32_t Mt = get_compile_time_arg_val(9);
    constexpr uint32_t transpose_out = get_compile_time_arg_val(10);
    constexpr auto in1_args = TensorAccessorArgs<11>();
    constexpr auto out_args = TensorAccessorArgs<in1_args.next_compile_time_args_offset()>();

    const uint32_t b_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t c_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t m_start = get_arg_val<uint32_t>(0);
    const uint32_t n_start = get_arg_val<uint32_t>(1);
    const uint32_t k_blk_start = get_arg_val<uint32_t>(2);
    const uint32_t num_k_blks = get_arg_val<uint32_t>(3);
    const uint32_t is_sender = get_arg_val<uint32_t>(4);
    const uint32_t n_rx = get_arg_val<uint32_t>(5);
    const uint32_t mcast_x0 = get_arg_val<uint32_t>(6);
    const uint32_t mcast_y0 = get_arg_val<uint32_t>(7);
    const uint32_t mcast_x1 = get_arg_val<uint32_t>(8);
    const uint32_t mcast_y1 = get_arg_val<uint32_t>(9);
    const uint32_t sender_noc_x = get_arg_val<uint32_t>(10);
    const uint32_t sender_noc_y = get_arg_val<uint32_t>(11);
    const uint32_t split_idx = get_arg_val<uint32_t>(12);
    const uint32_t red_noc_x = get_arg_val<uint32_t>(13);
    const uint32_t red_noc_y = get_arg_val<uint32_t>(14);

    constexpr uint32_t cb_in1 = 2;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t cb_reduce = 25;

    constexpr uint32_t blk_tiles = K_blk * pn;
    constexpr uint32_t blk_bytes = blk_tiles * in1_tile_bytes;
    constexpr uint32_t out_tiles = pm * pn;
    constexpr uint32_t out_bytes = out_tiles * out_tile_bytes;

    const uint32_t ready_sem_addr = get_semaphore(2);
    const uint32_t valid_sem_addr = get_semaphore(3);
    const uint32_t reduce_sem_addr = get_semaphore(4);
    volatile tt_l1_ptr uint32_t* ready_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem_addr);
    volatile tt_l1_ptr uint32_t* valid_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_sem_addr);
    volatile tt_l1_ptr uint32_t* reduce_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(reduce_sem_addr);

    if (is_sender) {
        const auto b_acc = TensorAccessor(in1_args, b_addr, in1_tile_bytes);
        const uint64_t mcast_base = (noc_index == 0)
            ? get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, 0)
            : get_noc_multicast_addr(mcast_x1, mcast_y1, mcast_x0, mcast_y0, 0);
        *valid_sem = 1;
        uint32_t k_tile = k_blk_start * K_blk;
        for (uint32_t kb = 0; kb < num_k_blks; ++kb) {
            cb_reserve_back(cb_in1, blk_tiles);
            uint32_t l1_addr = get_write_ptr(cb_in1);
            uint32_t dst = l1_addr;
            for (uint32_t j = 0; j < K_blk; ++j) {
                uint32_t row_base = (k_tile + j) * Nt + n_start;
                for (uint32_t n = 0; n < pn; ++n) {
                    noc_async_read_tile(row_base + n, b_acc, dst + n * in1_tile_bytes);
                }
                dst += pn * in1_tile_bytes;
            }
            noc_async_read_barrier();
            if (n_rx > 0) {
                noc_semaphore_wait(ready_sem, n_rx);
                noc_semaphore_set(ready_sem, 0);
                noc_async_write_multicast(l1_addr, mcast_base | l1_addr, blk_bytes, n_rx, true);
                noc_async_writes_flushed();
                noc_semaphore_set_multicast(valid_sem_addr, mcast_base | valid_sem_addr, n_rx);
                noc_async_writes_flushed();
            }
            cb_push_back(cb_in1, blk_tiles);
            k_tile += K_blk;
        }
        if (n_rx > 0) {
            noc_async_write_barrier();
        }
    } else {
        const uint64_t sender_ready_noc = get_noc_addr(sender_noc_x, sender_noc_y, ready_sem_addr);
        for (uint32_t kb = 0; kb < num_k_blks; ++kb) {
            cb_reserve_back(cb_in1, blk_tiles);
            noc_semaphore_inc(sender_ready_noc, 1);
            noc_semaphore_wait(valid_sem, 1);
            noc_semaphore_set(valid_sem, 0);
            cb_push_back(cb_in1, blk_tiles);
        }
    }

    // Phase 2: Wait ONLY on cb_out (pushed ONCE by compute after final K-block / reduction).
    // Compute packs tiles in (sm, sn, sh, sw) sub-block order; scatter to row-major DRAM.
    if constexpr (n_splits == 1) {
        cb_wait_front(cb_out, out_tiles);
        const auto c_acc = TensorAccessor(out_args, c_addr, out_tile_bytes);
        uint32_t src = get_read_ptr(cb_out);
        uint32_t t = 0;
        for (uint32_t sm = 0; sm < pm; sm += sub_h) {
            for (uint32_t sn = 0; sn < pn; sn += sub_w) {
                for (uint32_t sh = 0; sh < sub_h; ++sh) {
                    const uint32_t m_idx = m_start + sm + sh;
                    for (uint32_t sw = 0; sw < sub_w; ++sw) {
                        const uint32_t n_idx = n_start + sn + sw;
                        const uint32_t tile_id = (transpose_out != 0) ? (n_idx * Mt + m_idx) : (m_idx * Nt + n_idx);
                        noc_async_write_tile(tile_id, c_acc, src + t * out_tile_bytes);
                        ++t;
                    }
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, out_tiles);
    } else if (split_idx > 0) {
        cb_wait_front(cb_out, out_tiles);
        uint32_t src = get_read_ptr(cb_out);
        uint32_t dst_l1 = get_write_ptr(cb_reduce) + (split_idx - 1) * out_bytes;
        noc_async_write(src, get_noc_addr(red_noc_x, red_noc_y, dst_l1), out_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(red_noc_x, red_noc_y, reduce_sem_addr), 1);
        noc_async_atomic_barrier();
        cb_pop_front(cb_out, out_tiles);
    } else {
        cb_reserve_back(cb_reduce, (n_splits - 1) * out_tiles);
        noc_semaphore_wait(reduce_sem, n_splits - 1);
        noc_semaphore_set(reduce_sem, 0);
        cb_push_back(cb_reduce, (n_splits - 1) * out_tiles);

        cb_wait_front(cb_out, out_tiles);
        const auto c_acc = TensorAccessor(out_args, c_addr, out_tile_bytes);
        uint32_t src = get_read_ptr(cb_out);
        uint32_t t = 0;
        for (uint32_t sm = 0; sm < pm; sm += sub_h) {
            for (uint32_t sn = 0; sn < pn; sn += sub_w) {
                for (uint32_t sh = 0; sh < sub_h; ++sh) {
                    const uint32_t m_idx = m_start + sm + sh;
                    for (uint32_t sw = 0; sw < sub_w; ++sw) {
                        const uint32_t n_idx = n_start + sn + sw;
                        const uint32_t tile_id = (transpose_out != 0) ? (n_idx * Mt + m_idx) : (m_idx * Nt + n_idx);
                        noc_async_write_tile(tile_id, c_acc, src + t * out_tile_bytes);
                        ++t;
                    }
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, out_tiles);
    }
    noc_async_atomic_barrier();
}
