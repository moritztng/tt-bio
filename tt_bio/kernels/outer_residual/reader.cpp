// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// outer_residual reader. The program walks z [B, n, n, C] in (b, jt, i, ct) order: work item w is z's tile
// (b, i, jt, ct), so a core's range is one or two (b, jt) runs of N * KT tiles. Each run's KT pi tiles (b, jt, ct)
// are read once into c_1 (two runs deep) before the first granule that needs them. Per work item the reader fetches
// the fp32 z tile into c_0 and only row 0 of the pj4 tile (b, i, ct), the 32 values the row broadcast reads, into
// c_2: the first 64 B of faces 0 and 1. Rows 1..31 of that slot are stale and never read. Common runtime args: z32,
// pi, pj4 addresses. Per-core: first work item, count.
#include "api/dataflow/dataflow_api.h"

// Bench knob outer_residual.DM (0 in every model path): 1 skip z reads, 2 skip pj4 reads, 4 skip writes (writer),
// 8 skip the OR_PJT row copy, 16 skip the OR_STATS page build (writer), 64 read and write z's pages in sequence
// (work item w is page w: the wrong tiles meet, the same bytes move, only the walk over DRAM differs).
#ifndef OR_DM
#define OR_DM 0
#endif
// OR_PJT (outer_residual.PJ_TILES): pj comes as [B, n, C] tiles, as pi. The reader keeps the KT tiles of the current 32 rows
// i in c_3, read once per 32 rows, and copies row i into each slot's row 0 by core stores instead of two 64 B DRAM reads
// a work item. The slot's row 0 holds the same values either way.
#ifndef OR_PJT
#define OR_PJT 0
#endif
// OR_FAST_PJ (outer_residual.FAST_PJ): use 32-byte __builtin_memcpy instead of volatile uint32_t loop for the
// local L1 row copy inside OR_PJT.
#ifndef OR_FAST_PJ
#define OR_FAST_PJ 0
#endif
// OR_STATS (outer_residual `stats_eps`): compute also forms each output row tile's LayerNorm statistics; the reader
// fills its 1/K reduce scaler (c_5) and eps tile (c_6) once, as trimul_in_t1's reader does.
#ifndef OR_STATS
#define OR_STATS 0
#endif
#if OR_STATS
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#endif

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(2);
    constexpr uint32_t GRAN = get_compile_time_arg_val(3);
    constexpr auto z_args = TensorAccessorArgs<4>();
    constexpr auto i_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    constexpr auto j_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    const auto sz = TensorAccessor(z_args, get_common_arg_val<uint32_t>(0));
    const auto si = TensorAccessor(i_args, get_common_arg_val<uint32_t>(1));
    const auto sj = TensorAccessor(j_args, get_common_arg_val<uint32_t>(2));
#if OR_STATS
    constexpr uint32_t SCALER = get_compile_time_arg_val(j_args.next_compile_time_args_offset());   // packed bf16 pair, 1/K
    constexpr uint32_t EPS = get_compile_time_arg_val(j_args.next_compile_time_args_offset() + 1);  // fp32 bits
    generate_reduce_scaler(5, SCALER);
    {
        cb_reserve_back(6, 1);
        volatile tt_l1_ptr uint32_t* e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
        for (uint32_t q = 0; q < 1024; ++q) e[q] = EPS;
        cb_push_back(6, 1);
    }
#endif
    const uint32_t p0 = get_arg_val<uint32_t>(0);
    const uint32_t np = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_z = 0, cb_i = 1, cb_j = 2;
    constexpr uint32_t RUN = N * KT;   // work items of one (b, jt)
    constexpr uint32_t FACE = 512, ROW0 = 64;   // a bf16 face; faces 0 and 1 begin with row 0's two halves
    const uint32_t zs = get_tile_size(cb_z), bs = get_tile_size(cb_i);
    uint32_t have = 0xFFFFFFFF;
#if OR_PJT
    constexpr uint32_t cb_pt = 3, PROW = 32;   // one bf16 face row
    cb_reserve_back(cb_pt, KT);                // the reader's own scratch: never pushed
    const uint32_t pt = get_write_ptr(cb_pt);
    uint32_t pblk = 0xFFFFFFFF;
#endif
    for (uint32_t p = p0; p < p0 + np; p += GRAN) {
        const uint32_t n = p0 + np - p < GRAN ? p0 + np - p : GRAN;
        // pi of every run this granule enters, before the granule is reserved: compute pops a run only while it
        // works through granules already pushed, so this wait always clears
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t bj = (p + k) / RUN;
            if (bj != have) {
                cb_reserve_back(cb_i, KT);
                uint32_t wi = get_write_ptr(cb_i);
                for (uint32_t ct = 0; ct < KT; ++ct, wi += bs) {
                    noc_async_read_page(bj * KT + ct, si, wi);
                }
                noc_async_read_barrier();
                cb_push_back(cb_i, KT);
                have = bj;
            }
        }
        cb_reserve_back(cb_z, GRAN);
        cb_reserve_back(cb_j, GRAN);
        uint32_t wz = get_write_ptr(cb_z), wj = get_write_ptr(cb_j);
        for (uint32_t k = 0; k < n; ++k, wz += zs, wj += bs) {
            const uint32_t w = p + k;
            const uint32_t ct = w % KT;
            const uint32_t i = (w / KT) % N;
            const uint32_t bj = w / RUN;
            const uint32_t bi = (bj / NT) * N + i;   // b * N + i
            if constexpr (!(OR_DM & 1)) noc_async_read_page(OR_DM & 64 ? w : (bi * NT + bj % NT) * KT + ct, sz, wz);
#if OR_PJT
            // row i of pj's tile (b, i / 32, ct) from the block read below, into the slot's row 0 by core stores
            if (bi / 32 != pblk) {
                pblk = bi / 32;   // nothing in flight reads the block: earlier slots were filled by core stores
                if constexpr (!(OR_DM & 2)) {
                    uint32_t wp = pt;
                    for (uint32_t c = 0; c < KT; ++c, wp += bs) noc_async_read_page(pblk * KT + c, sj, wp);
                }
                noc_async_read_barrier();
            }
            if constexpr (!(OR_DM & 8)) {
                const uint32_t r = bi % 32;
                const uint32_t src = pt + ct * bs + (r >> 4) * 2 * FACE + (r & 15) * PROW;
#if OR_FAST_PJ
                __builtin_memcpy(reinterpret_cast<void*>(wj), reinterpret_cast<const void*>(src), PROW);
                __builtin_memcpy(reinterpret_cast<void*>(wj + FACE), reinterpret_cast<const void*>(src + FACE), PROW);
#else
                volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
                volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wj);
                for (uint32_t q = 0; q < PROW / 4; ++q) {
                    d0[q] = s0[q];
                    d0[FACE / 4 + q] = s0[FACE / 4 + q];
                }
#endif
            }
#else
            if constexpr (!(OR_DM & 2)) {
                noc_async_read(sj.get_noc_addr(bi * KT + ct, 0), wj, ROW0);
                noc_async_read(sj.get_noc_addr(bi * KT + ct, FACE), wj + FACE, ROW0);
            }
#endif
        }
        noc_async_read_barrier();
        cb_push_back(cb_z, GRAN);
        cb_push_back(cb_j, GRAN);
    }
}
