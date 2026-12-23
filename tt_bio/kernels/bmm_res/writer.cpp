// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res writer (tt_bio/bmm_res.py): drains c_16 W tiles at a time (W divides NB). Work unit u is channel u / NS, output columns
// [j*NB, (j+1)*NB) with j = u % NS (the last block starts at NT - NB where NB does not divide NT, and rewrites the
// shared columns with the same bytes); row tile r of it is pages (c*MT + r)*NT + j*NB + [0, NB) of out. Unsplit
// (NB = NT = W) that is one contiguous row of NT pages per wait, pair_swiglu_ws's writer.
//
// BRES_ROT (bmm_res.matmul(rot=)): channel c's page q goes to c*MT*NT + (q + c) % (MT*NT), so a channel's tile (i, j)
// moves one bank per channel and a reader of one (i, j) across channels spreads over every bank.
//
// Common runtime args: out address. Per-core runtime args: first unit, unit count.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t tail_u = get_arg_val<uint32_t>(2);
    const uint32_t tail_r0 = get_arg_val<uint32_t>(3);
    const uint32_t tail_rc = get_arg_val<uint32_t>(4);
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t W = get_compile_time_arg_val(3);
    constexpr uint32_t NS = (NT + NB - 1) / NB;
    constexpr uint32_t cb_out = 16;
    constexpr auto o_args = TensorAccessorArgs<4>();
    const auto so = TensorAccessor(o_args, out_addr);
    const uint32_t to = get_tile_size(cb_out);
    constexpr uint32_t CH = MT * NT;
    auto run_unit = [&](uint32_t u, uint32_t r0, uint32_t rc) {
        const uint32_t c = u / NS, row0 = c * MT, j = u % NS, n0 = j * NB + NB > NT ? NT - NB : j * NB;
#ifdef BRES_ROT
        const uint32_t rot = c % CH;
#endif
#ifdef BRES_ROW_ROT
#ifdef BRES_A_MCAST
        const uint32_t r_rot = (c & 7) % rc;
#else
        const uint32_t r_rot = ((c + j * 4) & 7) % rc;
#endif
#endif
        for (uint32_t ri = 0; ri < rc; ++ri) {
#ifdef BRES_ROW_ROT
            const uint32_t off = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            const uint32_t r = r0 + off;
#else
            const uint32_t r = r0 + ri;
#endif
            for (uint32_t n = 0; n < NB; n += W) {
                cb_wait_front(cb_out, W);
                uint32_t rd = get_read_ptr(cb_out);
#ifndef BRES_NO_WRITE  // time attribution only (af2_trimul_bmm_sweep --abl)
                const uint32_t w_cur = (NB - n < W) ? (NB - n) : W;
                for (uint32_t i = 0; i < w_cur; ++i, rd += to) {
#ifdef BRES_ROT
                    const uint32_t q = r * NT + n0 + n + i + rot;
                    noc_async_write_page(row0 * NT + (q < CH ? q : q - CH), so, rd);
#else
                    noc_async_write_page((row0 + r) * NT + n0 + n + i, so, rd);
#endif
                }
#endif
                noc_async_writes_flushed();
                cb_pop_front(cb_out, W);
            }
        }
    };
#ifdef BRES_A_MCAST
    const uint32_t mc_j = get_arg_val<uint32_t>(5);
    const uint32_t mc_c0 = get_arg_val<uint32_t>(6);
    const uint32_t mc_cc = get_arg_val<uint32_t>(7);
    for (uint32_t c = mc_c0; c < mc_c0 + mc_cc; ++c) {
        run_unit(c * NS + mc_j, 0, MT);
    }
#else
    for (uint32_t u = first; u < first + count; ++u) {
        run_unit(u, 0, MT);
    }
    if (tail_rc > 0) {
        run_unit(tail_u, tail_r0, tail_rc);
    }
#endif
    noc_async_write_barrier();
}
