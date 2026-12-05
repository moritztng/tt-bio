// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_opm backward Stage 1 reader:
// Each core owns nrows consecutive i rows within a SINGLE batch b: [b, row0 .. row0 + nrows - 1].
// - Reads pi[b, 0..NT*KT-1] ONCE at start into cb_pi (when DO_PJ && !OPM_ADD).
// - Generates 1.0f bf16 scaler tile ONCE into cb_scaler (when DO_PJ).
// - Per row i: populates cb_pj[0..KT-1] with ALL 32 rows filled with pj[b, i, ct] (when DO_PI && !OPM_ADD).
// - Streams g_out and/or g_lo sequentially in granules of GRAN tiles across jt=0..NT-1, ct=0..KT-1.
// Common runtime args: [gout_addr, glo_addr, pi_addr, pj_addr].
// Per-core runtime args: [b, row0, nrows, cid].
#ifndef HAS_GOUT
#define HAS_GOUT 1
#endif
#ifndef HAS_GLO
#define HAS_GLO 1
#endif
#ifndef DO_PI
#define DO_PI 1
#endif
#ifndef DO_PJ
#define DO_PJ 1
#endif
#ifndef OPM_ADD
#define OPM_ADD 0
#endif

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(2);
    constexpr uint32_t GRAN = get_compile_time_arg_val(3);

    constexpr auto a0 = TensorAccessorArgs<4>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();

#if HAS_GOUT
    const auto sgout = TensorAccessor(a0, get_common_arg_val<uint32_t>(0));
#endif
#if HAS_GLO
    const auto sglo = TensorAccessor(a1, get_common_arg_val<uint32_t>(1));
#endif
#if DO_PJ && !OPM_ADD
    const auto spi = TensorAccessor(a2, get_common_arg_val<uint32_t>(2));
#endif
#if DO_PI && !OPM_ADD
    const auto spj = TensorAccessor(a3, get_common_arg_val<uint32_t>(3));
#endif

    const uint32_t b = get_arg_val<uint32_t>(0);
    const uint32_t row0 = get_arg_val<uint32_t>(1);
    const uint32_t nrows = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_gout = 0;
    constexpr uint32_t cb_glo = 1;
    constexpr uint32_t cb_pi = 2;
    constexpr uint32_t cb_pj = 3;
    constexpr uint32_t cb_pjt = 4;

    constexpr uint32_t ROW_TILES = NT * KT;

#if DO_PJ && !OPM_ADD
    {
        const uint32_t bs = get_tile_size(cb_pi);
        cb_reserve_back(cb_pi, ROW_TILES);
        uint32_t wi = get_write_ptr(cb_pi);
        const uint32_t pi_base = b * ROW_TILES;
        for (uint32_t t = 0; t < ROW_TILES; ++t, wi += bs) {
            noc_async_read_page(pi_base + t, spi, wi);
        }
        noc_async_read_barrier();
        cb_push_back(cb_pi, ROW_TILES);
    }
#endif

#if DO_PI && !OPM_ADD
    constexpr uint32_t FACE = 512;   // 16 x 16 bf16 = 512 bytes
    constexpr uint32_t PROW = 32;    // 16 bf16 = 32 bytes = 8 uint32
    const uint32_t pjs = get_tile_size(cb_pj);
    cb_reserve_back(cb_pjt, KT);
    const uint32_t pt = get_write_ptr(cb_pjt);
    uint32_t pblk = 0xFFFFFFFF;
#endif

#if HAS_GOUT
    const uint32_t gout_s = get_tile_size(cb_gout);
#endif
#if HAS_GLO
    const uint32_t glo_s = get_tile_size(cb_glo);
#endif

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t i = row0 + r;
        const uint32_t bi = b * N + i;

#if DO_PI && !OPM_ADD
        const uint32_t blk = bi / 32;
        if (blk != pblk) {
            uint32_t wp = pt;
            const uint32_t pj_base = blk * KT;
            for (uint32_t ct = 0; ct < KT; ++ct, wp += pjs) {
                noc_async_read_page(pj_base + ct, spj, wp);
            }
            noc_async_read_barrier();
            pblk = blk;
        }
        cb_reserve_back(cb_pj, KT);
        const uint32_t r_in_tile = i % 32;
        const uint32_t row_off = (r_in_tile >> 4) * 2 * FACE + (r_in_tile & 15) * PROW;
        uint32_t wj = get_write_ptr(cb_pj);
        for (uint32_t ct = 0; ct < KT; ++ct, wj += pjs) {
            const uint32_t src = pt + ct * pjs + row_off;
            volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
            volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + FACE);
            uint32_t v0[8], v1[8];
            for (uint32_t q = 0; q < 8; ++q) {
                v0[q] = s0[q];
                v1[q] = s1[q];
            }
            volatile tt_l1_ptr uint32_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wj);
            volatile tt_l1_ptr uint32_t* f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wj + FACE);
            volatile tt_l1_ptr uint32_t* f2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wj + 2 * FACE);
            volatile tt_l1_ptr uint32_t* f3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wj + 3 * FACE);
            for (uint32_t row = 0; row < 16; ++row) {
                const uint32_t off = row * 8;
                for (uint32_t q = 0; q < 8; ++q) {
                    f0[off + q] = v0[q];
                    f2[off + q] = v0[q];
                    f1[off + q] = v1[q];
                    f3[off + q] = v1[q];
                }
            }
        }
        cb_push_back(cb_pj, KT);
#endif

        const uint32_t page_base = bi * ROW_TILES;
        for (uint32_t t0 = 0; t0 < ROW_TILES; t0 += GRAN) {
#if HAS_GOUT
            cb_reserve_back(cb_gout, GRAN);
            uint32_t w0 = get_write_ptr(cb_gout);
#endif
#if HAS_GLO
            cb_reserve_back(cb_glo, GRAN);
            uint32_t w1 = get_write_ptr(cb_glo);
#endif
            for (uint32_t k = 0; k < GRAN; ++k) {
                const uint32_t page = page_base + t0 + k;
#if HAS_GOUT
                noc_async_read_page(page, sgout, w0);
                w0 += gout_s;
#endif
#if HAS_GLO
                noc_async_read_page(page, sglo, w1);
                w1 += glo_s;
#endif
            }
            noc_async_read_barrier();
#if HAS_GOUT
            cb_push_back(cb_gout, GRAN);
#endif
#if HAS_GLO
            cb_push_back(cb_glo, GRAN);
#endif
        }
    }
}
