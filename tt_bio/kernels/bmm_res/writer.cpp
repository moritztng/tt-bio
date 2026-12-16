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
#ifdef BRES_SPLIT_A
    constexpr uint32_t KT = get_compile_time_arg_val(o_args.next_compile_time_args_offset());
    constexpr bool TA = get_compile_time_arg_val(o_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t AG = get_compile_time_arg_val(o_args.next_compile_time_args_offset() + 2);
    constexpr uint32_t A_DEPTH = get_compile_time_arg_val(o_args.next_compile_time_args_offset() + 3);
    constexpr auto a_args = TensorAccessorArgs<o_args.next_compile_time_args_offset() + 4>();
    const auto sa = TensorAccessor(a_args, get_common_arg_val<uint32_t>(1));
    constexpr uint32_t cb_a = TA ? 2 : 0;
    const uint32_t ta_sz = get_tile_size(cb_a);
    auto issue_a = [&](uint32_t c, uint32_t r, uint32_t k0) {
        const uint32_t g = KT - k0 < AG ? KT - k0 : AG;
        cb_reserve_back(cb_a, AG);
        uint32_t w = get_write_ptr(cb_a);
#ifndef BRES_NO_A
        for (uint32_t k = k0; k < k0 + g; ++k, w += ta_sz) {
            noc_async_read_page(c * MT * KT + (TA ? k * MT + r : r * KT + k), sa, w);
        }
#endif
    };
#endif
    auto drain_row = [&](uint32_t row0, uint32_t n0, [[maybe_unused]] uint32_t rot, uint32_t r) {
        for (uint32_t n = 0; n < NB; n += W) {
            cb_wait_front(cb_out, W);
            uint32_t rd = get_read_ptr(cb_out);
#ifndef BRES_NO_WRITE  // time attribution only (af2_trimul_bmm_sweep --abl)
            for (uint32_t i = 0; i < W; ++i, rd += to) {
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
    };
    auto run_unit = [&](uint32_t u, uint32_t r0, uint32_t rc) {
        const uint32_t c = u / NS, row0 = c * MT, j = u % NS, n0 = j * NB + NB > NT ? NT - NB : j * NB;
#ifdef BRES_ROT
        const uint32_t rot = c % CH;
#else
        const uint32_t rot = 0;
#endif
#ifdef BRES_SPLIT_A
        if (rc == 0) {
            return;
        }
        if constexpr (!TA && AG == KT && A_DEPTH >= 2) {
            // Double-buffered full-row a: overlap L1 read of row r+1 with compute + L1 write of row r.
            issue_a(c, r0, 0);
            noc_async_read_barrier();
            cb_push_back(cb_a, AG);
            for (uint32_t r = r0; r < r0 + rc; ++r) {
                const bool has_next = (r + 1 < r0 + rc);
                if (has_next) {
                    issue_a(c, r + 1, 0);
                }
                drain_row(row0, n0, rot, r);
                if (has_next) {
                    noc_async_read_barrier();
                    cb_push_back(cb_a, AG);
                }
            }
        } else if constexpr (TA && A_DEPTH * AG >= KT) {
            // Transposed a with full-row capacity in cb_a_raw (e.g. AG=4, A_DEPTH=4 = 16 tiles):
            // push row r0, then issue all KT tiles of row r+1 before drain_row(r) so compute overlaps
            // row r's matmul with row r+1's L1 reads and never stalls on cb_a_raw.
            for (uint32_t k0 = 0; k0 < KT; k0 += AG) {
                issue_a(c, r0, k0);
                noc_async_read_barrier();
                cb_push_back(cb_a, AG);
            }
            for (uint32_t r = r0; r < r0 + rc; ++r) {
                const bool has_next = (r + 1 < r0 + rc);
                if (has_next) {
                    for (uint32_t k0 = 0; k0 < KT; k0 += AG) {
                        issue_a(c, r + 1, k0);
                        noc_async_read_barrier();
                        cb_push_back(cb_a, AG);
                    }
                }
                drain_row(row0, n0, rot, r);
            }
        } else if constexpr (TA && A_DEPTH >= 2) {
            // Transposed a (AG=4, A_DEPTH=2): push all groups of row r0, then overlap group 0 of row r+1 with drain(r).
            for (uint32_t k0 = 0; k0 < KT; k0 += AG) {
                issue_a(c, r0, k0);
                noc_async_read_barrier();
                cb_push_back(cb_a, AG);
            }
            for (uint32_t r = r0; r < r0 + rc; ++r) {
                const bool has_next = (r + 1 < r0 + rc);
                if (has_next) {
                    issue_a(c, r + 1, 0);
                }
                drain_row(row0, n0, rot, r);
                if (has_next) {
                    noc_async_read_barrier();
                    cb_push_back(cb_a, AG);
                    for (uint32_t k0 = AG; k0 < KT; k0 += AG) {
                        issue_a(c, r + 1, k0);
                        noc_async_read_barrier();
                        cb_push_back(cb_a, AG);
                    }
                }
            }
        } else {
            for (uint32_t r = r0; r < r0 + rc; ++r) {
                for (uint32_t k0 = 0; k0 < KT; k0 += AG) {
                    issue_a(c, r, k0);
                    noc_async_read_barrier();
                    cb_push_back(cb_a, AG);
                }
                drain_row(row0, n0, rot, r);
            }
        }
#else
        for (uint32_t r = r0; r < r0 + rc; ++r) {
            drain_row(row0, n0, rot, r);
        }
#endif
    };
    for (uint32_t u = first; u < first + count; ++u) {
        run_unit(u, 0, MT);
    }
    if (tail_rc > 0) {
        run_unit(tail_u, tail_r0, tail_rc);
    }
    noc_async_write_barrier();
}
