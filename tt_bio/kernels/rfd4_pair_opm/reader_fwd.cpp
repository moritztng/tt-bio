// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_opm forward reader:
// Walks z [B, N, N, C] in sequential DRAM page order by (b, i) rows (each row = NT * KT contiguous tiles).
// For each batch b touched by this core, loads pi[b, 0..NT-1, 0..KT-1] (NT * KT bf16 tiles) once into cb_pi.
// For each 32-row block of pj, loads KT tiles into scratch cb_pjt, then copies row (i % 32) into row 0 of
// cb_pj[0..KT-1] once per row i (amortized across all NT tiles of j).
// Common runtime args: [z_addr, pi_addr, pj_addr].
// Per-core runtime args: [row0, nrows] where bi = b * N + i.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(2);
    constexpr uint32_t GRAN = get_compile_time_arg_val(3);
    constexpr auto z_args = TensorAccessorArgs<4>();
    constexpr auto pi_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    constexpr auto pj_args = TensorAccessorArgs<pi_args.next_compile_time_args_offset()>();

    const auto sz = TensorAccessor(z_args, get_common_arg_val<uint32_t>(0));
    const auto spi = TensorAccessor(pi_args, get_common_arg_val<uint32_t>(1));
    const auto spj = TensorAccessor(pj_args, get_common_arg_val<uint32_t>(2));

    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_z = 0;
    constexpr uint32_t cb_pi = 1;
    constexpr uint32_t cb_pj = 2;
    constexpr uint32_t cb_pjt = 3;

    constexpr uint32_t ROW_TILES = NT * KT;
    constexpr uint32_t FACE = 512;   // 16 x 16 bf16
    constexpr uint32_t PROW = 32;    // 16 bf16 = 32 bytes

    const uint32_t zs = get_tile_size(cb_z);
    const uint32_t bs = get_tile_size(cb_pi);

    cb_reserve_back(cb_pjt, KT);
    const uint32_t pt = get_write_ptr(cb_pjt);
    uint32_t pblk = 0xFFFFFFFF;
    uint32_t cur_b = 0xFFFFFFFF;

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t bi = row0 + r;
        const uint32_t b = bi / N;
        if (b != cur_b) {
            cb_reserve_back(cb_pi, ROW_TILES);
            uint32_t wi = get_write_ptr(cb_pi);
            const uint32_t pi_base = b * ROW_TILES;
            for (uint32_t t = 0; t < ROW_TILES; ++t, wi += bs) {
                noc_async_read_page(pi_base + t, spi, wi);
            }
            noc_async_read_barrier();
            cb_push_back(cb_pi, ROW_TILES);
            cur_b = b;
        }

        const uint32_t blk = bi / 32;
        if (blk != pblk) {
            uint32_t wp = pt;
            const uint32_t pj_base = blk * KT;
            for (uint32_t ct = 0; ct < KT; ++ct, wp += bs) {
                noc_async_read_page(pj_base + ct, spj, wp);
            }
            noc_async_read_barrier();
            pblk = blk;
        }

        cb_reserve_back(cb_pj, KT);
        const uint32_t r_in_tile = bi % 32;
        const uint32_t row_off = (r_in_tile >> 4) * 2 * FACE + (r_in_tile & 15) * PROW;
        uint32_t wj = get_write_ptr(cb_pj);
        for (uint32_t ct = 0; ct < KT; ++ct, wj += bs) {
            const uint32_t src = pt + ct * bs + row_off;
            volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
            volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wj);
#if OPM_ADD
            // Broadcast row i into all 32 rows of the tile so compute can do exact SFPU fp32 add.
            for (uint32_t q = 0; q < PROW / 4; ++q) {
                const uint32_t v0 = s0[q];
                const uint32_t v1 = s0[FACE / 4 + q];
                for (uint32_t rr = 0; rr < 16; ++rr) {
                    const uint32_t off = rr * (PROW / 4) + q;
                    d0[off] = v0;
                    d0[FACE / 4 + off] = v1;
                    d0[2 * FACE / 4 + off] = v0;
                    d0[3 * FACE / 4 + off] = v1;
                }
            }
#else
            for (uint32_t q = 0; q < PROW / 4; ++q) {
                d0[q] = s0[q];
                d0[FACE / 4 + q] = s0[FACE / 4 + q];
            }
#endif
        }
        cb_push_back(cb_pj, KT);

        const uint32_t z_base = bi * ROW_TILES;
        for (uint32_t t0 = 0; t0 < ROW_TILES; t0 += GRAN) {
            cb_reserve_back(cb_z, GRAN);
            uint32_t wz = get_write_ptr(cb_z);
            for (uint32_t k = 0; k < GRAN; ++k, wz += zs) {
                noc_async_read_page(z_base + t0 + k, sz, wz);
            }
            noc_async_read_barrier();
            cb_push_back(cb_z, GRAN);
        }
    }
}
