// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_opm forward reader:
// Splits work across (bi, chunk) = B * N * (ROW_TILES / GRAN) with GRAN=16 (64 KB in-flight per
// barrier) and exact 8/8 GDDR6 channel staggering via bank_shift = (cid & 7) % GRAN.
// Caches pi[b] once per batch and extracts pj[bi] once per bi row.
// Common runtime args: [z_addr, pi_addr, pj_addr].
// Per-core runtime args: [chunk0, nchunks, bank_shift].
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

    const uint32_t chunk0 = get_arg_val<uint32_t>(0);
    const uint32_t nchunks_core = get_arg_val<uint32_t>(1);
    const uint32_t bank_shift = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_z = 0;
    constexpr uint32_t cb_pi = 1;
    constexpr uint32_t cb_pj = 2;
    constexpr uint32_t cb_pjt = 3;

    constexpr uint32_t ROW_TILES = NT * KT;
    constexpr uint32_t NCHUNKS = ROW_TILES / GRAN;
    constexpr uint32_t FACE = 512;   // 16 x 16 bf16
    constexpr uint32_t PROW = 32;    // 16 bf16 = 32 bytes = 8 uint32

    const uint32_t zs = get_tile_size(cb_z);
    const uint32_t bs = get_tile_size(cb_pi);

    cb_reserve_back(cb_pjt, KT);
    const uint32_t pt = get_write_ptr(cb_pjt);
    uint32_t pblk = 0xFFFFFFFF;
    uint32_t cur_b = 0xFFFFFFFF;
    uint32_t cur_bi = 0xFFFFFFFF;

    for (uint32_t s = 0; s < nchunks_core; ++s) {
        const uint32_t cidx = chunk0 + s;
        const uint32_t bi = cidx / NCHUNKS;
        const uint32_t ch = cidx - bi * NCHUNKS;
        const uint32_t b = bi / N;
        const uint32_t blk = bi >> 5;
        const bool need_pi = (b != cur_b);
        const bool need_bi = (bi != cur_bi);
        const bool need_pj_blk = (blk != pblk);

        if (need_pi) {
            cb_reserve_back(cb_pi, ROW_TILES);
            const uint32_t wi_base = get_write_ptr(cb_pi);
            const uint32_t pi_base = b * ROW_TILES;
            uint32_t t = bank_shift % ROW_TILES;
            for (uint32_t k = 0; k < ROW_TILES; ++k) {
                noc_async_read_page(pi_base + t, spi, wi_base + t * bs);
                if (++t == ROW_TILES) {
                    t = 0;
                }
            }
            cur_b = b;
        }
        if (need_pj_blk) {
            const uint32_t pj_base = blk * KT;
            uint32_t ct = bank_shift % KT;
            for (uint32_t k = 0; k < KT; ++k) {
                noc_async_read_page(pj_base + ct, spj, pt + ct * bs);
                if (++ct == KT) {
                    ct = 0;
                }
            }
            pblk = blk;
        }
        if (need_pi || need_pj_blk) {
            noc_async_read_barrier();
            if (need_pi) {
                cb_push_back(cb_pi, ROW_TILES);
            }
        }

        if (need_bi) {
            cb_reserve_back(cb_pj, KT);
            const uint32_t r_in_tile = bi & 31;
            const uint32_t row_off = (r_in_tile >> 4) * (2 * FACE) + (r_in_tile & 15) * PROW;
            uint32_t wj = get_write_ptr(cb_pj);
            for (uint32_t ct = 0; ct < KT; ++ct, wj += bs) {
                const uint32_t src = pt + ct * bs + row_off;
                const uint32_t* s0 = reinterpret_cast<const uint32_t*>(src);
                const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src + FACE);
                uint32_t* d0 = reinterpret_cast<uint32_t*>(wj);
#if OPM_ADD
                uint32_t v0[8], v1[8];
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 8; ++q) {
                    v0[q] = s0[q];
                    v1[q] = s1[q];
                }
                uint32_t* f1 = d0 + (FACE / 4);
                uint32_t* f2 = d0 + (2 * FACE / 4);
                uint32_t* f3 = d0 + (3 * FACE / 4);
                for (uint32_t rr = 0; rr < 16; ++rr) {
                    const uint32_t off = rr * 8;
#pragma GCC unroll 8
                    for (uint32_t q = 0; q < 8; ++q) {
                        d0[off + q] = v0[q];
                        f2[off + q] = v0[q];
                        f1[off + q] = v1[q];
                        f3[off + q] = v1[q];
                    }
                }
#else
                uint32_t* d1 = d0 + (FACE / 4);
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 8; ++q) {
                    d0[q] = s0[q];
                    d1[q] = s1[q];
                }
#endif
            }
            asm volatile("" ::: "memory");
            cb_push_back(cb_pj, KT);
            cur_bi = bi;
        }

        const uint32_t chunk_page_base = bi * ROW_TILES + ch * GRAN;
        cb_reserve_back(cb_z, GRAN);
        uint32_t wz = get_write_ptr(cb_z);
        uint32_t lk = bank_shift;
        for (uint32_t k = 0; k < GRAN; ++k, wz += zs) {
            noc_async_read_page(chunk_page_base + lk, sz, wz);
            if (++lk == GRAN) {
                lk = 0;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_z, GRAN);
    }
}
