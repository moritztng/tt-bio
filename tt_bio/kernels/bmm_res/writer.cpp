// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res writer (tt_bio/bmm_res.py): drains c_16 W tiles at a time (W divides NB).
// Under BRES_SPLIT_A, writer (NCRISC, NOC 1) also streams a from L1 into c_0 (or c_2 when TA) while reader
// (BRISC, NOC 0) is 100% dedicated to streaming b from DRAM. Under BRES_L1_ROT, row/k/col indices are rotated by
// core_idx to eliminate 8-way L1 bank contention across 120 cores (bit-exact).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t tail_c = get_arg_val<uint32_t>(2);
    const uint32_t tail_n0 = get_arg_val<uint32_t>(3);
    const uint32_t tail_nb = get_arg_val<uint32_t>(4);
    const uint32_t tail_r0 = get_arg_val<uint32_t>(5);
    const uint32_t tail_rc = get_arg_val<uint32_t>(6);
    const uint32_t core_idx = get_arg_val<uint32_t>(7);
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t W = get_compile_time_arg_val(3);
    constexpr uint32_t KT = get_compile_time_arg_val(4);
    constexpr bool TA = get_compile_time_arg_val(5);
    constexpr uint32_t NS = (NT + NB - 1) / NB;
    constexpr uint32_t cb_out = 16;
    constexpr auto o_args = TensorAccessorArgs<6>();
    const auto so = TensorAccessor(o_args, out_addr);
    const uint32_t to = get_tile_size(cb_out);
    constexpr uint32_t CH = MT * NT;
#ifdef BRES_SPLIT_A
    constexpr uint32_t cb_a = TA ? 2 : 0;
    const uint32_t a_addr = get_common_arg_val<uint32_t>(1);
    constexpr auto a_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const auto sa = TensorAccessor(a_args, a_addr);
    const uint32_t ta = get_tile_size(cb_a);
#endif
#ifdef BRES_L1_ROT
    const uint32_t k_rot = (core_idx & 7) % KT;
    const uint32_t o_rot = (core_idx & 3) % W;
#else
    const uint32_t k_rot = 0, o_rot = 0;
#endif

#ifdef BRES_SPLIT_A
    auto issue_read_a_row = [&](uint32_t c, uint32_t r) {
        cb_reserve_back(cb_a, KT);
        const uint32_t w0 = get_write_ptr(cb_a);
#ifndef BRES_NO_A
        for (uint32_t ki = 0; ki < KT; ++ki) {
            const uint32_t k = ki + k_rot < KT ? ki + k_rot : ki + k_rot - KT;
            noc_async_read_page(c * MT * KT + (TA ? k * MT + r : r * KT + k), sa, w0 + k * ta);
        }
#endif
    };
    auto finish_read_a_row = [&]() {
        noc_async_read_barrier();
        cb_push_back(cb_a, KT);
    };
#endif

    auto write_out_chunk = [&](uint32_t c, uint32_t r, uint32_t n0, uint32_t n) {
        const uint32_t row0 = c * MT;
#ifdef BRES_ROT
        const uint32_t rot = c % CH;
#endif
        cb_wait_front(cb_out, W);
        const uint32_t rd0 = get_read_ptr(cb_out);
#ifndef BRES_NO_WRITE  // time attribution only (af2_trimul_bmm_sweep --abl)
        for (uint32_t ii = 0; ii < W; ++ii) {
            const uint32_t i = ii + o_rot < W ? ii + o_rot : ii + o_rot - W;
#ifdef BRES_ROT
            const uint32_t q = r * NT + n0 + n + i + rot;
            noc_async_write_page(row0 * NT + (q < CH ? q : q - CH), so, rd0 + i * to);
#else
            noc_async_write_page((row0 + r) * NT + n0 + n + i, so, rd0 + i * to);
#endif
        }
#endif
        noc_async_writes_flushed();
        cb_pop_front(cb_out, W);
    };

    auto run_unit = [&](uint32_t c, uint32_t n0, uint32_t nb_eff, uint32_t r0, uint32_t rc) {
#ifdef BRES_L1_ROT
        const uint32_t r_rot = (core_idx & 7) % rc;
#else
        const uint32_t r_rot = 0;
#endif
        auto row_at = [&](uint32_t ri) -> uint32_t {
            const uint32_t off = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            return r0 + off;
        };
#ifdef BRES_SPLIT_A
        // Deadlock-free 1-row prefetch overlapped with out draining: issue async reads for row ri+1,
        // drain first half of row ri from cb_out so compute never stalls on cb_out, then barrier+push ri+1
        // before compute finishes row ri, then drain second half of row ri.
        issue_read_a_row(c, row_at(0));
        finish_read_a_row();
        const uint32_t n_chunks = nb_eff / W;
        const uint32_t split_chunk = n_chunks > 1 ? n_chunks / 2 : 0;
        for (uint32_t ri = 0; ri < rc; ++ri) {
            const uint32_t r = row_at(ri);
            const bool has_next = (ri + 1 < rc);
            if (has_next) {
                issue_read_a_row(c, row_at(ri + 1));
            }
            for (uint32_t ci = 0; ci < split_chunk; ++ci) {
                write_out_chunk(c, r, n0, ci * W);
            }
            if (has_next) {
                finish_read_a_row();
            }
            for (uint32_t ci = split_chunk; ci < n_chunks; ++ci) {
                write_out_chunk(c, r, n0, ci * W);
            }
        }
#else
        for (uint32_t ri = 0; ri < rc; ++ri) {
            const uint32_t r = row_at(ri);
            for (uint32_t n = 0; n < nb_eff; n += W) {
                write_out_chunk(c, r, n0, n);
            }
        }
#endif
    };

    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t c = u / NS, j = u % NS, n0 = j * NB + NB > NT ? NT - NB : j * NB;
        run_unit(c, n0, NB, 0, MT);
    }
    if (tail_rc > 0) {
        run_unit(tail_c, tail_n0, tail_nb, tail_r0, tail_rc);
    }
    noc_async_write_barrier();
}
