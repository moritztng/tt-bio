// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Blackhole 12x10 2D-multicast K-streamed double-buffered seq_dw writer + vertical mcast reader (NCRISC, NOC1).
// Phase 1: streams N_CHUNKS = KT / KB chunks of the vertical-multicast operand on NOC1:
//   SWAP_MN == 0: reads G chunk [KB, pn] -> vertical mcast down col x -> cb_g (c_1).
//   SWAP_MN == 1: reads X chunk [pm, KB] -> vertical mcast down col x -> cb_x_raw (c_0).
// Phase 1b (optional HAS_DB == 1 on db-owner cores): fills 1-tile row-0 ones into cb_ones (c_3).
// Phase 2: writes finalized fp32 dW [pm, pn] from cb_out (c_16) to DRAM [Mt, Nt].
// Phase 3 (optional HAS_DB == 1 on db-owner cores): writes finalized fp32 db [pn] from cb_db (c_17) to DRAM [1, Nt].
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t SWAP_MN = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t KB = get_compile_time_arg_val(2);
    constexpr uint32_t MT = get_compile_time_arg_val(3);
    constexpr uint32_t NT = get_compile_time_arg_val(4);
    constexpr uint32_t SLOT_TILES = get_compile_time_arg_val(5);      // pn_max*KB if SWAP_MN==0 else pm_max*KB
    constexpr uint32_t OUT_SLOT_TILES = get_compile_time_arg_val(6);  // pm_max * pn_max
    constexpr uint32_t DB_SLOT_TILES = get_compile_time_arg_val(7);   // pn_max
    constexpr uint32_t SEM_READY = get_compile_time_arg_val(8);       // 2
    constexpr uint32_t SEM_VALID = get_compile_time_arg_val(9);       // 3
    constexpr uint32_t NUM_DESTS = get_compile_time_arg_val(10);      // GY - 1
    constexpr uint32_t HAS_DB = get_compile_time_arg_val(11);

    constexpr auto src_args = TensorAccessorArgs<12>();
    constexpr auto dw_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto db_args = TensorAccessorArgs<dw_args.next_compile_time_args_offset()>();

    constexpr uint32_t N_CHUNKS = KT / KB;

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dw_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t db_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t is_sender = get_arg_val<uint32_t>(0);
    const uint32_t m_start = get_arg_val<uint32_t>(1);
    const uint32_t pm = get_arg_val<uint32_t>(2);
    const uint32_t n_start = get_arg_val<uint32_t>(3);
    const uint32_t pn = get_arg_val<uint32_t>(4);
    const uint32_t is_db_owner = get_arg_val<uint32_t>(5);
    const uint32_t noc_x0 = get_arg_val<uint32_t>(6);
    const uint32_t noc_y0 = get_arg_val<uint32_t>(7);
    const uint32_t noc_x1 = get_arg_val<uint32_t>(8);
    const uint32_t noc_y1 = get_arg_val<uint32_t>(9);

    constexpr uint32_t cb_src = (SWAP_MN == 0) ? 1 : 0;
    constexpr uint32_t cb_ones = 3;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t cb_db = 17;

    const uint32_t src_tile_bytes = get_tile_size(cb_src);
    const uint32_t out_tile_bytes = get_tile_size(cb_out);

    const uint32_t sem_ready_addr = get_semaphore(SEM_READY);
    const uint32_t sem_valid_addr = get_semaphore(SEM_VALID);
    volatile tt_l1_ptr uint32_t* ready_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ready_addr);
    volatile tt_l1_ptr uint32_t* valid_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_valid_addr);

    if constexpr (HAS_DB != 0) {
        if (is_db_owner) {
            cb_reserve_back(cb_ones, 1);
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
            for (uint32_t i = 0; i < 512; ++i) {
                p[i] = 0;
            }
            for (uint32_t i = 0; i < 8; ++i) {
                p[i] = 0x3F803F80u;
                p[128 + i] = 0x3F803F80u;
            }
            cb_push_back(cb_ones, 1);
        }
    }

    // Phase 1: stream N_CHUNKS of G (SWAP_MN==0) or X (SWAP_MN==1) vertically on NOC1.
    if (is_sender) {
        const auto s_src = TensorAccessor(src_args, src_addr, src_tile_bytes);
        const uint64_t mcast_base =
            (NUM_DESTS > 0) ? ((noc_index == 0) ? get_noc_multicast_addr(noc_x0, noc_y0, noc_x1, noc_y1, 0)
                                                : get_noc_multicast_addr(noc_x1, noc_y1, noc_x0, noc_y0, 0))
                            : 0;
        *valid_ptr = 1;
        const uint32_t xfer_bytes = ((SWAP_MN == 0) ? pn : pm) * KB * src_tile_bytes;
        const uint32_t kk_shift = ((SWAP_MN == 0) ? n_start : m_start) % KB;

        for (uint32_t c = 0; c < N_CHUNKS; ++c) {
            cb_reserve_back(cb_src, SLOT_TILES);
            const uint32_t l1_base = get_write_ptr(cb_src);
            const uint32_t k0 = c * KB;
            if constexpr (SWAP_MN == 0) {
                // G chunk: [KB, pn] in [kk * pn + n] order, bank-staggered across senders.
                const uint32_t row_bytes = pn * src_tile_bytes;
                for (uint32_t ki = 0; ki < KB; ++ki) {
                    const uint32_t kk = (ki + kk_shift < KB) ? (ki + kk_shift) : (ki + kk_shift - KB);
                    const uint32_t row_off = (k0 + kk) * NT + n_start;
                    uint32_t dst = l1_base + kk * row_bytes;
                    for (uint32_t n = 0; n < pn; ++n, dst += src_tile_bytes) {
                        noc_async_read_tile(row_off + n, s_src, dst);
                    }
                }
            } else {
                // X chunk: [pm, KB] in [m * KB + kk] order; kk outer / m inner spreads across GDDR6 banks.
                const uint32_t dst_stride = KB * src_tile_bytes;
                for (uint32_t ki = 0; ki < KB; ++ki) {
                    const uint32_t kk = (ki + kk_shift < KB) ? (ki + kk_shift) : (ki + kk_shift - KB);
                    const uint32_t row_off = (k0 + kk) * MT + m_start;
                    uint32_t dst = l1_base + kk * src_tile_bytes;
                    for (uint32_t m = 0; m < pm; ++m, dst += dst_stride) {
                        noc_async_read_tile(row_off + m, s_src, dst);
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
            cb_push_back(cb_src, SLOT_TILES);
        }
    } else {
        const uint64_t sender_ready_noc = get_noc_addr(noc_x0, noc_y0, sem_ready_addr);
        for (uint32_t c = 0; c < N_CHUNKS; ++c) {
            cb_reserve_back(cb_src, SLOT_TILES);
            noc_semaphore_set(valid_ptr, 0);
            noc_semaphore_inc(sender_ready_noc, 1);
            noc_semaphore_wait(valid_ptr, 1);
            cb_push_back(cb_src, SLOT_TILES);
        }
    }

    // Phase 2: write finalized fp32 dW [pm, pn] to DRAM with GDDR6 bank stagger across cores.
    const auto s_dw = TensorAccessor(dw_args, dw_addr, out_tile_bytes);
    cb_wait_front(cb_out, OUT_SLOT_TILES);
    const uint32_t out_base = get_read_ptr(cb_out);
    const uint32_t m_shift = (m_start + n_start) % pm;
    const uint32_t n_shift = (m_start + n_start) % pn;
    for (uint32_t mi = 0; mi < pm; ++mi) {
        const uint32_t m = (mi + m_shift < pm) ? (mi + m_shift) : (mi + m_shift - pm);
        const uint32_t row_off = (m_start + m) * NT + n_start;
        const uint32_t src_row = out_base + m * pn * out_tile_bytes;
        for (uint32_t ni = 0; ni < pn; ++ni) {
            const uint32_t n = (ni + n_shift < pn) ? (ni + n_shift) : (ni + n_shift - pn);
            noc_async_write_tile(row_off + n, s_dw, src_row + n * out_tile_bytes);
        }
    }
    noc_async_writes_flushed();
    cb_pop_front(cb_out, OUT_SLOT_TILES);

    // Phase 3: write finalized fp32 db [pn] on db-owner cores.
    if constexpr (HAS_DB != 0) {
        if (is_db_owner) {
            const uint32_t db_tile_bytes = get_tile_size(cb_db);
            const auto s_db = TensorAccessor(db_args, db_addr, db_tile_bytes);
            cb_wait_front(cb_db, DB_SLOT_TILES);
            uint32_t db_src = get_read_ptr(cb_db);
            for (uint32_t n = 0; n < pn; ++n) {
                noc_async_write_tile(n_start + n, s_db, db_src);
                db_src += db_tile_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_db, DB_SLOT_TILES);
        }
    }

    noc_async_write_barrier();
}
