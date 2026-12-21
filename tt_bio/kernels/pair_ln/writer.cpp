// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_ln writer (tt_bio/pair_ln.py):
//   HM == 0: writes OUT_TILES (= Kt when NW==0, else NW) per row in batches of W_BATCH rows,
//            flushing once per batch to amortize NOC write flush overhead.
//   HM == 1: gathers transposed bias tiles via CPU uint32_t copy into 2 alternating unit stages
//            (c_15) and writes head-major [1, H, S, S] / [H, S, S] directly to L1 or DRAM.
#include "api/dataflow/dataflow_api.h"

#ifndef HM
#define HM 0
#endif
#ifndef W_BATCH
#define W_BATCH 4
#endif

void kernel_main() {
    constexpr uint32_t OUT_TILES = get_compile_time_arg_val(0);
    constexpr uint32_t MT = get_compile_time_arg_val(1);
    constexpr uint32_t H = get_compile_time_arg_val(2);
    constexpr uint32_t U_STRIDE = get_compile_time_arg_val(3);
    constexpr auto o_args = TensorAccessorArgs<4>();
    const auto oo = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);
    const uint32_t stagger = get_arg_val<uint32_t>(2);

    constexpr uint32_t out_cb = tt::CBIndex::c_2;
    const uint32_t tb = get_tile_size(out_cb);

    if constexpr (HM) {
        constexpr uint32_t ROW = 32, FACE = 16 * ROW, HALF = 2 * FACE;
        constexpr uint32_t N_UNITS = 2 * MT * MT;
        const uint32_t stage = get_write_ptr(tt::CBIndex::c_15);
        uint32_t stage_busy[2] = {0, 0};
        for (uint32_t i = 0; i < nrows; i += W_BATCH) {
            const uint32_t B = (nrows - i < W_BATCH) ? (nrows - i) : W_BATCH;
            cb_wait_front(out_cb, B);
            uint32_t s = get_read_ptr(out_cb);
            for (uint32_t b = 0; b < B; ++b, s += tb) {
                const uint32_t idx = i + b;
                const uint32_t t = r0 + idx;
                const uint32_t u_lin = t >> 4;
                const uint32_t k = t & 15;
                const uint32_t sb = u_lin & 1;
                if ((k == 0 || idx == 0) && stage_busy[sb]) {
                    noc_async_writes_flushed();
                    stage_busy[0] = 0;
                    stage_busy[1] = 0;
                }
                const uint32_t st = stage + sb * H * HALF;
                for (uint32_t h = 0; h < H; ++h) {
                    const uint32_t at = s + (h >> 4) * HALF + (h & 15) * ROW;
                    const auto* p0 = reinterpret_cast<const uint32_t*>(at);
                    auto* q0 = reinterpret_cast<uint32_t*>(st + h * HALF + k * ROW);
                    const auto* p1 = reinterpret_cast<const uint32_t*>(at + FACE);
                    auto* q1 = reinterpret_cast<uint32_t*>(st + h * HALF + FACE + k * ROW);
                    for (uint32_t w = 0; w < 8; ++w) {
                        q0[w] = p0[w];
                        q1[w] = p1[w];
                    }
                }
                if (k == 15 || idx + 1 == nrows) {
                    const uint32_t u = (U_STRIDE == 1) ? u_lin : ((u_lin * U_STRIDE) % N_UNITS);
                    const uint32_t bt = (u >> 1) / MT;
                    const uint32_t jt = (u >> 1) % MT;
                    const uint32_t half = u & 1;
                    const uint32_t k0 = (r0 > (t & ~15u)) ? (r0 & 15) : 0;
                    const uint32_t len = (k + 1 - k0) * ROW;
                    const uint32_t st_base = st + k0 * ROW;
                    for (uint32_t h = 0; h < H; ++h) {
                        const uint64_t d = oo.get_noc_addr((h * MT + bt) * MT + jt) + half * HALF + k0 * ROW;
                        if (len == FACE) {
                            noc_async_write(st_base + h * HALF, d, HALF);
                        } else {
                            noc_async_write(st_base + h * HALF, d, len);
                            noc_async_write(st_base + h * HALF + FACE, d + FACE, len);
                        }
                    }
                    stage_busy[sb] = 1;
                }
            }
            cb_pop_front(out_cb, B);
        }
        if (stage_busy[0] || stage_busy[1]) {
            noc_async_writes_flushed();
        }
    } else {
        for (uint32_t i = 0; i < nrows; i += W_BATCH) {
            const uint32_t B = (nrows - i < W_BATCH) ? (nrows - i) : W_BATCH;
            cb_wait_front(out_cb, B * OUT_TILES);
            uint32_t src = get_read_ptr(out_cb);
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t ir = i + b + stagger;
                const uint32_t r = r0 + (ir >= nrows ? ir - nrows : ir);
                for (uint32_t j = 0; j < OUT_TILES; ++j, src += tb) {
                    noc_async_write_page(r * OUT_TILES + j, oo, src);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(out_cb, B * OUT_TILES);
        }
    }
    noc_async_write_barrier();
}
