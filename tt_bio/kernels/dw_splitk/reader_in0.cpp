// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Split-K 2D-multicast dW = A^T @ B reader for operand A ([K, M], DRAM interleaved).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t pm = get_compile_time_arg_val(1);
    constexpr uint32_t K_blk = get_compile_time_arg_val(2);
    constexpr uint32_t in0_tile_bytes = get_compile_time_arg_val(3);
    constexpr auto in0_args = TensorAccessorArgs<4>();

    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t m_start = get_arg_val<uint32_t>(0);
    const uint32_t k_blk_start = get_arg_val<uint32_t>(1);
    const uint32_t num_k_blks = get_arg_val<uint32_t>(2);
    const uint32_t is_sender = get_arg_val<uint32_t>(3);
    const uint32_t n_rx = get_arg_val<uint32_t>(4);
    const uint32_t mcast_x0 = get_arg_val<uint32_t>(5);
    const uint32_t mcast_y0 = get_arg_val<uint32_t>(6);
    const uint32_t mcast_x1 = get_arg_val<uint32_t>(7);
    const uint32_t mcast_y1 = get_arg_val<uint32_t>(8);
    const uint32_t sender_noc_x = get_arg_val<uint32_t>(9);
    const uint32_t sender_noc_y = get_arg_val<uint32_t>(10);

    constexpr uint32_t cb_in0_raw = 0;
    constexpr uint32_t blk_tiles = pm * K_blk;
    constexpr uint32_t blk_bytes = blk_tiles * in0_tile_bytes;

    const uint32_t ready_sem_addr = get_semaphore(0);
    const uint32_t valid_sem_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* ready_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem_addr);
    volatile tt_l1_ptr uint32_t* valid_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_sem_addr);

    if (is_sender) {
        const auto a_acc = TensorAccessor(in0_args, a_addr, in0_tile_bytes);
        const uint64_t mcast_base = (noc_index == 0)
            ? get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, 0)
            : get_noc_multicast_addr(mcast_x1, mcast_y1, mcast_x0, mcast_y0, 0);
        *valid_sem = 1;
        uint32_t k_tile = k_blk_start * K_blk;
        for (uint32_t kb = 0; kb < num_k_blks; ++kb) {
            cb_reserve_back(cb_in0_raw, blk_tiles);
            uint32_t l1_addr = get_write_ptr(cb_in0_raw);
            uint32_t dst = l1_addr;
            for (uint32_t m = 0; m < pm; ++m) {
                uint32_t tile_id = k_tile * Mt + (m_start + m);
                for (uint32_t j = 0; j < K_blk; ++j) {
                    noc_async_read_tile(tile_id, a_acc, dst);
                    tile_id += Mt;
                    dst += in0_tile_bytes;
                }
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
            cb_push_back(cb_in0_raw, blk_tiles);
            k_tile += K_blk;
        }
        if (n_rx > 0) {
            noc_async_write_barrier();
        }
    } else {
        const uint64_t sender_ready_noc = get_noc_addr(sender_noc_x, sender_noc_y, ready_sem_addr);
        for (uint32_t kb = 0; kb < num_k_blks; ++kb) {
            cb_reserve_back(cb_in0_raw, blk_tiles);
            noc_semaphore_inc(sender_ready_noc, 1);
            noc_semaphore_wait(valid_sem, 1);
            noc_semaphore_set(valid_sem, 0);
            cb_push_back(cb_in0_raw, blk_tiles);
        }
        noc_async_atomic_barrier();
    }
}
