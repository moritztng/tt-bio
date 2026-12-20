// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res balanced-NOC split-B writer (NCRISC/NOC 1): loads columns [NB0, NT) of b[c] into cb_b1 (c_3)
// and drains out[c] from cb_out (c_16) in contiguous row order. Preloads b1[first] and overlaps b1[u+1]
// with draining out[u] (cb_b1 is depth 2).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t tail_u = get_arg_val<uint32_t>(2);
    const uint32_t tail_r0 = get_arg_val<uint32_t>(3);
    const uint32_t tail_rc = get_arg_val<uint32_t>(4);
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr bool TB = get_compile_time_arg_val(3);
    constexpr uint32_t NB0 = get_compile_time_arg_val(4);
    constexpr uint32_t NB1 = NT - NB0;
    constexpr uint32_t W = get_compile_time_arg_val(5);
    constexpr uint32_t cb_b1 = 3, cb_out = 16;
    constexpr auto o_args = TensorAccessorArgs<6>();
    constexpr auto b_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const auto so = TensorAccessor(o_args, out_addr);
    const auto sb = TensorAccessor(b_args, b_addr);
    const uint32_t to = get_tile_size(cb_out);
    const uint32_t tb = get_tile_size(cb_b1);
    constexpr uint32_t CH = MT * NT;
    constexpr uint32_t B1_TILES = KT * NB1;

    if (count == 0 && tail_rc == 0) {
        return;
    }

    auto load_b1 = [&](uint32_t u) {
        if constexpr (NB1 > 0) {
            const uint32_t c = u;
            const uint32_t rot = (c + 4) & 7;
            cb_reserve_back(cb_b1, B1_TILES);
            const uint32_t w0 = get_write_ptr(cb_b1);
#ifndef BRES_NO_B
#if defined(BRES_B_PACE) && BRES_B_PACE > 0
            uint32_t issued = 0;
#endif
            if constexpr (TB) {
                const uint32_t rn = rot % NB1;
                for (uint32_t ni = 0; ni < NB1; ++ni) {
                    const uint32_t lo = ni + rn < NB1 ? ni + rn : ni + rn - NB1;
                    const uint32_t n = NB0 + lo;
                    for (uint32_t k = 0; k < KT; ++k) {
                        noc_async_read_page(c * KT * NT + n * KT + k, sb, w0 + (k * NB1 + lo) * tb);
#if defined(BRES_B_PACE) && BRES_B_PACE > 0
                        if (++issued == BRES_B_PACE) {
                            noc_async_read_barrier();
                            issued = 0;
                        }
#endif
                    }
                }
            } else {
                const uint32_t rk = rot % KT;
                for (uint32_t ki = 0; ki < KT; ++ki) {
                    const uint32_t k = ki + rk < KT ? ki + rk : ki + rk - KT;
                    for (uint32_t lo = 0; lo < NB1; ++lo) {
                        const uint32_t n = NB0 + lo;
                        noc_async_read_page(c * KT * NT + k * NT + n, sb, w0 + (k * NB1 + lo) * tb);
#if defined(BRES_B_PACE) && BRES_B_PACE > 0
                        if (++issued == BRES_B_PACE) {
                            noc_async_read_barrier();
                            issued = 0;
                        }
#endif
                    }
                }
            }
#endif
            noc_async_read_barrier();
            cb_push_back(cb_b1, B1_TILES);
        }
    };

    auto drain_out = [&](uint32_t u, uint32_t r0, uint32_t rc) {
        const uint32_t c = u, row0 = c * MT;
#ifdef BRES_ROT
        const uint32_t rot = c % CH;
#endif
#ifdef BRES_ROW_ROT
        const uint32_t r_rot = (c & 7) % rc;
#endif
        for (uint32_t ri = 0; ri < rc; ++ri) {
#ifdef BRES_ROW_ROT
            const uint32_t off = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            const uint32_t r = r0 + off;
#else
            const uint32_t r = r0 + ri;
#endif
            for (uint32_t n = 0; n < NT; n += W) {
                cb_wait_front(cb_out, W);
                uint32_t rd = get_read_ptr(cb_out);
#ifndef BRES_NO_WRITE
                for (uint32_t i = 0; i < W; ++i, rd += to) {
#ifdef BRES_ROT
                    const uint32_t q = r * NT + n + i + rot;
                    noc_async_write_page(row0 * NT + (q < CH ? q : q - CH), so, rd);
#else
                    noc_async_write_page((row0 + r) * NT + n + i, so, rd);
#endif
                }
                noc_async_writes_flushed();
#endif
                cb_pop_front(cb_out, W);
            }
        }
    };

    if (count > 0) {
        load_b1(first);
        for (uint32_t u = first; u < first + count; ++u) {
            if (u + 1 < first + count) {
                load_b1(u + 1);
            } else if (tail_rc > 0) {
                load_b1(tail_u);
            }
            drain_out(u, 0, MT);
        }
        if (tail_rc > 0) {
            drain_out(tail_u, tail_r0, tail_rc);
        }
    } else if (tail_rc > 0) {
        load_b1(tail_u);
        drain_out(tail_u, tail_r0, tail_rc);
    }
    noc_async_write_barrier();
}
