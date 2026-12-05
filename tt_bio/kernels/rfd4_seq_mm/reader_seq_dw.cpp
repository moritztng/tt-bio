// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Blackhole 12x10 2D-multicast K-streamed double-buffered seq_dw reader (BRISC, NOC0).
// Streams N_CHUNKS = KT / KB chunks of the horizontal-multicast operand:
//   SWAP_MN == 0: reads X chunk [pm, KB] -> horizontal mcast across row y -> cb_x_raw (c_0).
//   SWAP_MN == 1: reads G chunk [KB, pn] -> horizontal mcast across row y -> cb_g (c_1).
// Double-buffered CB (2 * SLOT_TILES when N_CHUNKS > 1) overlaps DRAM read + mcast of chunk c+1
// with TRISC transpose + matmul of chunk c.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t SWAP_MN = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t KB = get_compile_time_arg_val(2);
    constexpr uint32_t WIDTH_T = get_compile_time_arg_val(3);     // Mt if SWAP_MN==0 else Nt
    constexpr uint32_t SLOT_TILES = get_compile_time_arg_val(4);  // pm_max*KB if SWAP_MN==0 else pn_max*KB
    constexpr uint32_t SEM_READY = get_compile_time_arg_val(5);   // 0
    constexpr uint32_t SEM_VALID = get_compile_time_arg_val(6);   // 1
    constexpr uint32_t NUM_DESTS = get_compile_time_arg_val(7);   // GX - 1
    constexpr auto src_args = TensorAccessorArgs<8>();

    constexpr uint32_t N_CHUNKS = KT / KB;

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t is_sender = get_arg_val<uint32_t>(0);
    const uint32_t dim_start = get_arg_val<uint32_t>(1);
    const uint32_t dim_len = get_arg_val<uint32_t>(2);
    const uint32_t noc_x0 = get_arg_val<uint32_t>(3);
    const uint32_t noc_y0 = get_arg_val<uint32_t>(4);
    const uint32_t noc_x1 = get_arg_val<uint32_t>(5);
    const uint32_t noc_y1 = get_arg_val<uint32_t>(6);

    constexpr uint32_t cb_id = (SWAP_MN == 0) ? 0 : 1;
    const uint32_t tile_bytes = get_tile_size(cb_id);

    const uint32_t sem_ready_addr = get_semaphore(SEM_READY);
    const uint32_t sem_valid_addr = get_semaphore(SEM_VALID);
    volatile tt_l1_ptr uint32_t* ready_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ready_addr);
    volatile tt_l1_ptr uint32_t* valid_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_valid_addr);

    if (is_sender) {
        const auto s_src = TensorAccessor(src_args, src_addr, tile_bytes);
        const uint64_t mcast_base =
            (NUM_DESTS > 0) ? ((noc_index == 0) ? get_noc_multicast_addr(noc_x0, noc_y0, noc_x1, noc_y1, 0)
                                                : get_noc_multicast_addr(noc_x1, noc_y1, noc_x0, noc_y0, 0))
                            : 0;
        *valid_ptr = 1;
        const uint32_t xfer_bytes = dim_len * KB * tile_bytes;
        const uint32_t kk_shift = dim_start % KB;

        for (uint32_t c = 0; c < N_CHUNKS; ++c) {
            cb_reserve_back(cb_id, SLOT_TILES);
            const uint32_t l1_base = get_write_ptr(cb_id);
            const uint32_t k0 = c * KB;
            if constexpr (SWAP_MN == 0) {
                // X chunk: [pm, KB] in [m * KB + kk] order; iterate kk outer / m inner
                // so consecutive reads step across columns (+1 tile = distinct GDDR6 banks).
                for (uint32_t ki = 0; ki < KB; ++ki) {
                    const uint32_t kk = (ki + kk_shift < KB) ? (ki + kk_shift) : (ki + kk_shift - KB);
                    const uint32_t row_off = (k0 + kk) * WIDTH_T + dim_start;
                    uint32_t dst = l1_base + kk * tile_bytes;
                    const uint32_t dst_stride = KB * tile_bytes;
                    for (uint32_t m = 0; m < dim_len; ++m, dst += dst_stride) {
                        noc_async_read_tile(row_off + m, s_src, dst);
                    }
                }
            } else {
                // G chunk: [KB, pn] in [kk * pn + n] order, bank-staggered across senders.
                const uint32_t row_bytes = dim_len * tile_bytes;
                for (uint32_t ki = 0; ki < KB; ++ki) {
                    const uint32_t kk = (ki + kk_shift < KB) ? (ki + kk_shift) : (ki + kk_shift - KB);
                    const uint32_t row_off = (k0 + kk) * WIDTH_T + dim_start;
                    uint32_t dst = l1_base + kk * row_bytes;
                    for (uint32_t n = 0; n < dim_len; ++n, dst += tile_bytes) {
                        noc_async_read_tile(row_off + n, s_src, dst);
                    }
                }
            }
            noc_async_read_barrier();
            if constexpr (NUM_DESTS > 0) {
                noc_semaphore_wait(ready_ptr, NUM_DESTS);
                noc_semaphore_set(ready_ptr, 0);
                noc_async_write_multicast(l1_base, mcast_base | l1_base, xfer_bytes, NUM_DESTS, true);
                noc_semaphore_set_multicast(sem_valid_addr, mcast_base | sem_valid_addr, NUM_DESTS);
                noc_async_writes_flushed();
            }
            cb_push_back(cb_id, SLOT_TILES);
        }
        if constexpr (NUM_DESTS > 0) {
            noc_async_write_barrier();
        }
    } else {
        const uint64_t sender_ready_noc = get_noc_addr(noc_x0, noc_y0, sem_ready_addr);
        for (uint32_t c = 0; c < N_CHUNKS; ++c) {
            cb_reserve_back(cb_id, SLOT_TILES);
            noc_semaphore_set(valid_ptr, 0);
            noc_semaphore_inc(sender_ready_noc, 1);
            noc_semaphore_wait(valid_ptr, 1);
            cb_push_back(cb_id, SLOT_TILES);
        }
    }
}
