// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_outer_hadamard backward writer (in-kernel all-to-all L1 reduction + direct TILE output):
//   1. For il = 0..31: pops cb_dpj_row (KT_SUB fp32 tiles) and scatters row 0 directly into
//      row il of TILE-layout cb_dpj_tile (KT_SUB fp32 tiles). Pushes cb_dpj_tile after il == 31.
//   2. Waits cb_dpi_out (SUB_TILES fp32 tiles). For each peer p in 0..NT-1:
//        - If p == ib: copies slice ib locally into cb_recv[ib * KT_SUB ..].
//        - If p != ib: NoC writes slice p (KT_SUB fp32 tiles) to peer p's cb_recv[ib * KT_SUB ..],
//          flushes writes, and increments peer p's semaphore.
//      Waits sem == NT - 1, resets sem = 0 (MeshTrace-safe!), invalidates L1 cache, pushes cb_recv.
//   3. Waits cb_dpj_out and cb_dpi_final (KT_SUB bf16 tiles each) and writes directly to DRAM
//      (either packed dxij [B, N, 2*C] or separate dpi, dpj [B, N, C]).
// Common args:
//   PACKED=1: [dxij_addr]
//   PACKED=0: [dpi_addr, dpj_addr]
// Per-core args: [b, ib, ct_start, peer0_x, peer0_y, ..., peer{NT-1}_x, peer{NT-1}_y].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t KT_SUB = get_compile_time_arg_val(2);
    constexpr uint32_t SEM_ID = get_compile_time_arg_val(3);

#if PACKED
    constexpr auto dxij_args = TensorAccessorArgs<4>();
    const auto sdxij = TensorAccessor(dxij_args, get_common_arg_val<uint32_t>(0));
#else
    constexpr auto dpi_args = TensorAccessorArgs<4>();
    constexpr auto dpj_args = TensorAccessorArgs<dpi_args.next_compile_time_args_offset()>();
    const auto sdpi = TensorAccessor(dpi_args, get_common_arg_val<uint32_t>(0));
    const auto sdpj = TensorAccessor(dpj_args, get_common_arg_val<uint32_t>(1));
#endif

    const uint32_t b = get_arg_val<uint32_t>(0);
    const uint32_t ib = get_arg_val<uint32_t>(1);
    const uint32_t ct_start = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_dpi_out = 16;
    constexpr uint32_t cb_dpj_row = 17;
    constexpr uint32_t cb_dpj_tile = 18;
    constexpr uint32_t cb_recv = 19;
    constexpr uint32_t cb_dpj_out = 20;
    constexpr uint32_t cb_dpi_final = 21;

    constexpr uint32_t SUB_TILES = NT * KT_SUB;
    const uint32_t fp32_ts = get_tile_size(cb_dpi_out);
    const uint32_t bf16_ts = get_tile_size(cb_dpj_out);
    const uint32_t sem_addr = get_semaphore(SEM_ID);

    // Reserve cb_recv and cb_dpj_tile up front (identical L1 base across all peers!).
    cb_reserve_back(cb_recv, SUB_TILES);
    const uint32_t recv_base = get_write_ptr(cb_recv);

    cb_reserve_back(cb_dpj_tile, KT_SUB);
    const uint32_t dpj_tile_base = get_write_ptr(cb_dpj_tile);

    // Phase 1: Assemble 32 rows of dpj directly into fp32 TILE layout (4 faces of 16x16 fp32).
    for (uint32_t il = 0; il < 32; ++il) {
        cb_wait_front(cb_dpj_row, KT_SUB);
        invalidate_l1_cache();
        const uint32_t row_src_base = get_read_ptr(cb_dpj_row);
        const uint32_t dst_f0_off = (il >> 4) * 512 + (il & 15) * 16;  // in uint32 words
        for (uint32_t ck = 0; ck < KT_SUB; ++ck) {
            volatile tt_l1_ptr uint32_t* s =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_src_base + ck * fp32_ts);
            volatile tt_l1_ptr uint32_t* d =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dpj_tile_base + ck * fp32_ts);
            for (uint32_t q = 0; q < 16; ++q) {
                d[dst_f0_off + q] = s[q];
                d[dst_f0_off + 256 + q] = s[256 + q];
            }
        }
        cb_pop_front(cb_dpj_row, KT_SUB);
    }
    cb_push_back(cb_dpj_tile, KT_SUB);

    // Phase 2: All-to-all L1 exchange of dpi partials across NT peers (0..NT-1).
    cb_wait_front(cb_dpi_out, SUB_TILES);
    const uint32_t dpi_out_base = get_read_ptr(cb_dpi_out);
    const uint32_t slice_bytes = KT_SUB * fp32_ts;

    // Copy own slice (p == ib) locally into recv_base + ib * slice_bytes.
    {
        const uint32_t self_x = get_arg_val<uint32_t>(3 + ib * 2);
        const uint32_t self_y = get_arg_val<uint32_t>(3 + ib * 2 + 1);
        const uint64_t self_dst = get_noc_addr(self_x, self_y, recv_base + ib * slice_bytes);
        noc_async_write(dpi_out_base + ib * slice_bytes, self_dst, slice_bytes);
    }

    // Send slice p to peer p's slot ib (p != ib).
    for (uint32_t p = 0; p < NT; ++p) {
        if (p == ib) continue;
        const uint32_t px = get_arg_val<uint32_t>(3 + p * 2);
        const uint32_t py = get_arg_val<uint32_t>(3 + p * 2 + 1);
        const uint64_t dst_noc = get_noc_addr(px, py, recv_base + ib * slice_bytes);
        noc_async_write(dpi_out_base + p * slice_bytes, dst_noc, slice_bytes);
    }
    noc_async_write_barrier();

    // Signal all peers p != ib after all writes have landed.
    for (uint32_t p = 0; p < NT; ++p) {
        if (p == ib) continue;
        const uint32_t px = get_arg_val<uint32_t>(3 + p * 2);
        const uint32_t py = get_arg_val<uint32_t>(3 + p * 2 + 1);
        const uint64_t sem_noc = get_noc_addr(px, py, sem_addr);
        noc_semaphore_inc(sem_noc, 1);
    }
    if constexpr (NT > 1) {
        noc_async_atomic_barrier();
        volatile tt_l1_ptr uint32_t* sem_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        noc_semaphore_wait(sem_ptr, NT - 1);
        noc_semaphore_set(sem_ptr, 0);
    }
    invalidate_l1_cache();
    cb_pop_front(cb_dpi_out, SUB_TILES);
    cb_push_back(cb_recv, SUB_TILES);

    // Phase 3: Write finalized dpj_out and dpi_final directly to DRAM.
    cb_wait_front(cb_dpj_out, KT_SUB);
    cb_wait_front(cb_dpi_final, KT_SUB);
    uint32_t r_dpj = get_read_ptr(cb_dpj_out);
    uint32_t r_dpi = get_read_ptr(cb_dpi_final);
#if PACKED
    const uint32_t dpi_base = (b * NT + ib) * (2 * KT) + ct_start;
    const uint32_t dpj_base = dpi_base + KT;
    for (uint32_t ck = 0; ck < KT_SUB; ++ck, r_dpi += bf16_ts, r_dpj += bf16_ts) {
        noc_async_write_page(dpi_base + ck, sdxij, r_dpi);
        noc_async_write_page(dpj_base + ck, sdxij, r_dpj);
    }
#else
    const uint32_t row_base = (b * NT + ib) * KT + ct_start;
    for (uint32_t ck = 0; ck < KT_SUB; ++ck, r_dpi += bf16_ts, r_dpj += bf16_ts) {
        noc_async_write_page(row_base + ck, sdpi, r_dpi);
        noc_async_write_page(row_base + ck, sdpj, r_dpj);
    }
#endif
    noc_async_write_barrier();
    cb_pop_front(cb_dpj_out, KT_SUB);
    cb_pop_front(cb_dpi_final, KT_SUB);
}
