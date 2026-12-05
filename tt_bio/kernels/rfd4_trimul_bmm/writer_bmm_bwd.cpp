// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused single-pass TriMul backward BMM NOC1 dataflow kernel (tt_bio/rfd4/trimul_bmm_fused.py).
// Symmetric Dual-NOC + Full-Duplex R/W overlap partner to reader_bmm_bwd.cpp (NOC0):
//   - Reads B[c] (cb_b, c_1) on NOC1 in parallel with dC[c] on NOC0 (2x faster cold start).
//   - Overlaps async DRAM reads of B[c+1] with async DRAM writes of dA[c] on full-duplex NOC1,
//     then drains bottom (NT - DB_TOP_ROWS) rows of dB[c] from cb_out_db1 (c_18).
//
// Common runtime args: b_addr, da_addr, db_addr.
// Per-core runtime args: first_ch, num_ch, bank_shift.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t b_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t da_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t db_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t first_ch = get_arg_val<uint32_t>(0);
    const uint32_t num_ch = get_arg_val<uint32_t>(1);
    const uint32_t bank_shift = get_arg_val<uint32_t>(2);
    if (num_ch == 0) {
        return;
    }

    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr bool INCOMING = get_compile_time_arg_val(1);
    constexpr uint32_t SBH = get_compile_time_arg_val(2);
    constexpr uint32_t SBW = get_compile_time_arg_val(3);
    constexpr uint32_t DB_TOP_ROWS = get_compile_time_arg_val(4);
    constexpr uint32_t B_DEPTH = get_compile_time_arg_val(5);

    constexpr uint32_t CH_TILES = NT * NT;
    constexpr uint32_t SUB_TILES = SBH * SBW;
    constexpr uint32_t BAND_TILES = SBH * NT;
    constexpr uint32_t SBH_A = (NT % 4 == 0) ? 4 : ((NT % 2 == 0) ? 2 : 1);
    constexpr uint32_t BAND_A_TILES = SBH_A * NT;
    constexpr uint32_t BOT_TILES = (NT - DB_TOP_ROWS) * NT;

    constexpr uint32_t cb_b = 1;
    constexpr uint32_t cb_out_da = 17;
    constexpr uint32_t cb_out_db1 = 18;

    constexpr auto b_args = TensorAccessorArgs<6>();
    constexpr auto da_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto db_args = TensorAccessorArgs<da_args.next_compile_time_args_offset()>();
    const auto sb = TensorAccessor(b_args, b_addr);
    const auto sda = TensorAccessor(da_args, da_addr);
    const auto sdb = TensorAccessor(db_args, db_addr);

    const uint32_t tb_b = get_tile_size(cb_b);
    const uint32_t tb_out = get_tile_size(cb_out_da);
    const uint32_t bs_nt = bank_shift % NT;

    auto issue_read_b = [&](uint32_t c) {
        cb_reserve_back(cb_b, CH_TILES);
        const uint32_t w_base = get_write_ptr(cb_b);
        const uint32_t ch_base = c * CH_TILES;
        for (uint32_t r = 0; r < NT; ++r) {
            const uint32_t r_off = r * NT;
            uint32_t col = bs_nt;
            for (uint32_t cc = 0; cc < NT; ++cc) {
                noc_async_read_page(ch_base + r_off + col, sb, w_base + (r_off + col) * tb_b);
                if (++col == NT) col = 0;
            }
        }
    };

    auto finish_read_b = [&]() {
        noc_async_read_barrier();
        cb_push_back(cb_b, CH_TILES);
    };

    auto issue_write_da = [&](uint32_t c) {
        const uint32_t ch_base = c * CH_TILES;
        uint32_t waited = 0;
        uint32_t rd_base = 0;
        if constexpr (!INCOMING) {
            for (uint32_t m = 0; m < NT; m += SBH) {
                waited += BAND_TILES;
                cb_wait_front(cb_out_da, waited);
                if (m == 0) {
                    rd_base = get_read_ptr(cb_out_da);
                }
                const uint32_t band_base = rd_base + (waited - BAND_TILES) * tb_out;
                for (uint32_t r = 0; r < SBH; ++r) {
                    const uint32_t row_page = ch_base + (m + r) * NT;
                    uint32_t col = bs_nt;
                    for (uint32_t cc = 0; cc < NT; ++cc) {
                        const uint32_t sb_idx = col / SBW;
                        const uint32_t c_in_sb = col - sb_idx * SBW;
                        const uint32_t tile_off = sb_idx * SUB_TILES + r * SBW + c_in_sb;
                        noc_async_write_page(row_page + col, sda, band_base + tile_off * tb_out);
                        if (++col == NT) col = 0;
                    }
                }
            }
        } else {
            for (uint32_t m = 0; m < NT; m += SBH_A) {
                waited += BAND_A_TILES;
                cb_wait_front(cb_out_da, waited);
                if (m == 0) {
                    rd_base = get_read_ptr(cb_out_da);
                }
                const uint32_t band_base = rd_base + (waited - BAND_A_TILES) * tb_out;
                for (uint32_t r = 0; r < SBH_A; ++r) {
                    const uint32_t row_page = ch_base + (m + r) * NT;
                    uint32_t col = bs_nt;
                    for (uint32_t cc = 0; cc < NT; ++cc) {
                        const uint32_t tile_off = col * SBH_A + r;
                        noc_async_write_page(row_page + col, sda, band_base + tile_off * tb_out);
                        if (++col == NT) col = 0;
                    }
                }
            }
        }
    };

    auto finish_write_da = [&]() {
        noc_async_writes_flushed();
        cb_pop_front(cb_out_da, CH_TILES);
    };

    auto write_db_bot = [&](uint32_t c) {
        if constexpr (DB_TOP_ROWS < NT) {
            const uint32_t ch_base = c * CH_TILES;
            uint32_t waited = 0;
            uint32_t rd_base = 0;
            for (uint32_t m = DB_TOP_ROWS; m < NT; m += SBH) {
                waited += BAND_TILES;
                cb_wait_front(cb_out_db1, waited);
                if (m == DB_TOP_ROWS) {
                    rd_base = get_read_ptr(cb_out_db1);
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
            noc_async_writes_flushed();
            cb_pop_front(cb_out_db1, BOT_TILES);
        }
    };

    if constexpr (B_DEPTH >= 2) {
        issue_read_b(first_ch);
        finish_read_b();
        for (uint32_t i = 0; i < num_ch; ++i) {
            if (i + 1 < num_ch) {
                issue_read_b(first_ch + i + 1);
                finish_read_b();
            }
            issue_write_da(first_ch + i);
            finish_write_da();
            write_db_bot(first_ch + i);
        }
    } else {
        for (uint32_t i = 0; i < num_ch; ++i) {
            issue_read_b(first_ch + i);
            finish_read_b();
            issue_write_da(first_ch + i);
            finish_write_da();
            write_db_bot(first_ch + i);
        }
    }
    noc_async_write_barrier();
}
