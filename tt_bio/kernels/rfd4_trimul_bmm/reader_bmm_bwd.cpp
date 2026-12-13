// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused single-pass TriMul backward BMM NOC0 dataflow kernel (tt_bio/rfd4/trimul_bmm_fused.py).
// Symmetric Dual-NOC + Full-Duplex R/W overlap with writer_bmm_bwd.cpp on NOC1:
//   - Reads dC[c] (cb_dc, c_0) and A[c] (cb_a, c_3) on NOC0 with bank-staggered tile order.
//   - Overlaps async DRAM reads of dC[c+1] with async DRAM writes of dB_top[c] (rows 0..DB_TOP_ROWS-1)
//     on full-duplex NOC0 with a single flush per channel.
//
// Common runtime args: dc_addr, a_addr, db_addr.
// Per-core runtime args: first_ch, num_ch, bank_shift.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dc_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t a_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t db_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t first_ch = get_arg_val<uint32_t>(0);
    const uint32_t num_ch = get_arg_val<uint32_t>(1);
    const uint32_t bank_shift = get_arg_val<uint32_t>(2);
    if (num_ch == 0) {
        return;
    }

    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t SBH = get_compile_time_arg_val(1);
    constexpr uint32_t SBW = get_compile_time_arg_val(2);
    constexpr uint32_t DB_TOP_ROWS = get_compile_time_arg_val(3);
    constexpr uint32_t DC_DEPTH = get_compile_time_arg_val(4);

    constexpr uint32_t CH_TILES = NT * NT;
    constexpr uint32_t TOP_TILES = DB_TOP_ROWS * NT;
    constexpr uint32_t SUB_TILES = SBH * SBW;
    constexpr uint32_t BAND_TILES = SBH * NT;

    constexpr uint32_t cb_dc = 0;
    constexpr uint32_t cb_a = 3;
    constexpr uint32_t cb_out0 = 16;

    constexpr auto dc_args = TensorAccessorArgs<5>();
    constexpr auto a_args = TensorAccessorArgs<dc_args.next_compile_time_args_offset()>();
    constexpr auto db_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto sdc = TensorAccessor(dc_args, dc_addr);
    const auto sa = TensorAccessor(a_args, a_addr);
    const auto sdb = TensorAccessor(db_args, db_addr);

    const uint32_t tb_dc = get_tile_size(cb_dc);
    const uint32_t tb_a = get_tile_size(cb_a);
    const uint32_t tb_out = (DB_TOP_ROWS > 0) ? get_tile_size(cb_out0) : 0;
    const uint32_t bs_nt = bank_shift % NT;

    auto issue_read_square = [&](uint32_t cb_id, const auto& acc, uint32_t tb, uint32_t c) {
        cb_reserve_back(cb_id, CH_TILES);
        const uint32_t w_base = get_write_ptr(cb_id);
        const uint32_t ch_base = c * CH_TILES;
        for (uint32_t r = 0; r < NT; ++r) {
            const uint32_t r_off = r * NT;
            uint32_t col = bs_nt;
            for (uint32_t cc = 0; cc < NT; ++cc) {
                noc_async_read_page(ch_base + r_off + col, acc, w_base + (r_off + col) * tb);
                if (++col == NT) col = 0;
            }
        }
    };

    auto finish_read_square = [&](uint32_t cb_id) {
        noc_async_read_barrier();
        cb_push_back(cb_id, CH_TILES);
    };

    auto issue_write_db_top = [&](uint32_t c) {
        if constexpr (DB_TOP_ROWS > 0) {
            const uint32_t ch_base = c * CH_TILES;
            uint32_t waited = 0;
            uint32_t rd_base = 0;
            for (uint32_t m = 0; m < DB_TOP_ROWS; m += SBH) {
                waited += BAND_TILES;
                cb_wait_front(cb_out0, waited);
                if (m == 0) {
                    rd_base = get_read_ptr(cb_out0);
                }
                const uint32_t band_base = rd_base + (waited - BAND_TILES) * tb_out;
                for (uint32_t r = 0; r < SBH; ++r) {
                    const uint32_t row_page = ch_base + (m + r) * NT;
                    uint32_t col = bs_nt;
                    for (uint32_t cc = 0; cc < NT; ++cc) {
                        const uint32_t sb_idx = col / SBW;
                        const uint32_t c_in_sb = col - sb_idx * SBW;
                        const uint32_t tile_off = sb_idx * SUB_TILES + r * SBW + c_in_sb;
                        noc_async_write_page(row_page + col, sdb, band_base + tile_off * tb_out);
                        if (++col == NT) col = 0;
                    }
                }
            }
        }
    };

    auto finish_write_db_top = [&]() {
        if constexpr (DB_TOP_ROWS > 0) {
            noc_async_writes_flushed();
            cb_pop_front(cb_out0, TOP_TILES);
        }
    };

    if constexpr (DC_DEPTH >= 2) {
        // Cold start: read dC[0] on NOC0 in parallel with writer reading B[0] on NOC1.
        issue_read_square(cb_dc, sdc, tb_dc, first_ch);
        finish_read_square(cb_dc);
        for (uint32_t i = 0; i < num_ch; ++i) {
            // While compute runs dA[i], read A[i] and prefetch dC[i+1].
            issue_read_square(cb_a, sa, tb_a, first_ch + i);
            finish_read_square(cb_a);
            if (i + 1 < num_ch) {
                issue_read_square(cb_dc, sdc, tb_dc, first_ch + i + 1);
                finish_read_square(cb_dc);
            }
            issue_write_db_top(first_ch + i);
            finish_write_db_top();
        }
    } else {
        for (uint32_t i = 0; i < num_ch; ++i) {
            issue_read_square(cb_dc, sdc, tb_dc, first_ch + i);
            finish_read_square(cb_dc);
            issue_read_square(cb_a, sa, tb_a, first_ch + i);
            finish_read_square(cb_a);
            issue_write_db_top(first_ch + i);
            finish_write_db_top();
        }
    }
    if constexpr (DB_TOP_ROWS > 0) {
        noc_async_write_barrier();
    }
}
