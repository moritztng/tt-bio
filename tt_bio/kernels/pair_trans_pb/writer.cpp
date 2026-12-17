// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_trans_pb writer (tt_bio/pair_trans_pb.py):
//   Drains z' (cb_out = c_2, CT tiles/row) to DRAM in batches of W_BATCH rows,
//   and when HM == 1 also drains transposed pb tiles (cb_pbout = c_24, 1 tile/row),
//   gathers them into alternating half-unit stages (c_15), and writes head-major
//   [1, H, S, S] directly to L1 (or DRAM fallback).
#include "api/dataflow/dataflow_api.h"

#ifndef HM
#define HM 0
#endif
#ifndef W_BATCH
#define W_BATCH 4
#endif
#ifndef ABL
#define ABL 0
#endif

void kernel_main() {
    constexpr uint32_t CT = get_compile_time_arg_val(0);
    constexpr uint32_t MT = get_compile_time_arg_val(1);
    constexpr uint32_t H = get_compile_time_arg_val(2);
    constexpr uint32_t U_STRIDE = get_compile_time_arg_val(3);

    constexpr auto oz_args = TensorAccessorArgs<4>();
    const auto soz = TensorAccessor(oz_args, get_common_arg_val<uint32_t>(0));
#if HM
    constexpr auto opb_args = TensorAccessorArgs<oz_args.next_compile_time_args_offset()>();
    const auto sopb = TensorAccessor(opb_args, get_common_arg_val<uint32_t>(1));
#endif

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);
    const uint32_t stagger = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_out = 2;
    constexpr uint32_t cb_pbout = 24;
    const uint32_t tz = get_tile_size(cb_out);

#if HM
    constexpr uint32_t ROW = 32, FACE = 16 * ROW, HALF = 2 * FACE;
    constexpr uint32_t N_UNITS = 2 * MT * MT;
    const uint32_t tpb = get_tile_size(cb_pbout);
    const uint32_t stage = get_write_ptr(15);

    for (uint32_t i = 0; i < nrows; i += W_BATCH) {
        const uint32_t B = (nrows - i < W_BATCH) ? (nrows - i) : W_BATCH;

        // 1. Drain z' immediately while compute runs pb epilogue on cb_zb
        cb_wait_front(cb_out, B * CT);
        if constexpr ((ABL & 4) == 0) {
            uint32_t sz = get_read_ptr(cb_out);
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t t = r0 + i + b;
                const uint32_t u_lin = t >> 4;
                const uint32_t u = (U_STRIDE == 1) ? u_lin : ((u_lin * U_STRIDE) % N_UNITS);
                const uint32_t r = (((u >> 1) / MT) * 32 + (u & 1) * 16 + (t & 15)) * MT + ((u >> 1) % MT);
                for (uint32_t c = 0; c < CT; ++c, sz += tz) {
                    noc_async_write_page(r * CT + c, soz, sz);
                }
            }
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_out, B * CT);

        // 2. Drain transposed pb tiles and gather/write head-major half-units to L1
        cb_wait_front(cb_pbout, B);
        if constexpr ((ABL & 4) == 0) {
            uint32_t s = get_read_ptr(cb_pbout);
            for (uint32_t b = 0; b < B; ++b, s += tpb) {
                const uint32_t idx = i + b;
                const uint32_t t = r0 + idx;
                const uint32_t u_lin = t >> 4;
                const uint32_t k = t & 15;
                const uint32_t st = stage + (u_lin & 1) * H * HALF;
                for (uint32_t h = 0; h < H; ++h) {
                    const uint32_t at = s + (h >> 4) * HALF + (h & 15) * ROW;
                    const auto* p0 = reinterpret_cast<const uint32_t*>(at);
                    auto* q0 = reinterpret_cast<uint32_t*>(st + h * HALF + k * ROW);
                    const auto* p1 = reinterpret_cast<const uint32_t*>(at + FACE);
                    auto* q1 = reinterpret_cast<uint32_t*>(st + h * HALF + FACE + k * ROW);
                    uint32_t a0 = p0[0], a1 = p0[1], a2 = p0[2], a3 = p0[3];
                    uint32_t b0 = p0[4], b1 = p0[5], b2 = p0[6], b3 = p0[7];
                    q0[0] = a0; q0[1] = a1; q0[2] = a2; q0[3] = a3;
                    q0[4] = b0; q0[5] = b1; q0[6] = b2; q0[7] = b3;
                    a0 = p1[0]; a1 = p1[1]; a2 = p1[2]; a3 = p1[3];
                    b0 = p1[4]; b1 = p1[5]; b2 = p1[6]; b3 = p1[7];
                    q1[0] = a0; q1[1] = a1; q1[2] = a2; q1[3] = a3;
                    q1[4] = b0; q1[5] = b1; q1[6] = b2; q1[7] = b3;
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
                        const uint64_t d = sopb.get_noc_addr((h * MT + bt) * MT + jt) + half * HALF + k0 * ROW;
                        if (len == FACE) {
                            noc_async_write(st_base + h * HALF, d, HALF);
                        } else {
                            noc_async_write(st_base + h * HALF, d, len);
                            noc_async_write(st_base + h * HALF + FACE, d + FACE, len);
                        }
                    }
                    noc_async_writes_flushed();
                }
            }
        }
        cb_pop_front(cb_pbout, B);
    }
#else
    for (uint32_t i = 0; i < nrows; i += W_BATCH) {
        const uint32_t B = (nrows - i < W_BATCH) ? (nrows - i) : W_BATCH;
        cb_wait_front(cb_out, B * CT);
        if constexpr ((ABL & 4) == 0) {
            uint32_t sz = get_read_ptr(cb_out);
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t ir = i + b + stagger;
                const uint32_t r = r0 + (ir >= nrows ? ir - nrows : ir);
                for (uint32_t c = 0; c < CT; ++c, sz += tz) {
                    noc_async_write_page(r * CT + c, soz, sz);
                }
            }
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_out, B * CT);
    }
#endif
    noc_async_write_barrier();
}
