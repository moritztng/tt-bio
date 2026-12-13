// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul forward BMM NOC0 dataflow kernel (tt_bio/rfd4/trimul_bmm_fused.py).
// Symmetric Dual-NOC + Full-Duplex R/W overlap (50/50 split with writer_bmm_fwd.cpp on NOC1):
//   - Reads whole-channel A[c] (MT*KT tiles) into cb_a (c_0, or c_2 when TA=1) on NOC0
//     with bank-staggered tile order (eliminates same-bank collisions on TA=1 and N=256).
//   - Overlaps async DRAM reads of A[c+1] with async DRAM writes of C_top[c] (rows 0..MT_TOP-1)
//     on full-duplex NOC0 with a single flush per channel.
//
// Common runtime args: a_addr, out_addr.
// Per-core runtime args: first_ch, num_ch, bank_shift.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t first_ch = get_arg_val<uint32_t>(0);
    const uint32_t num_ch = get_arg_val<uint32_t>(1);
    const uint32_t bank_shift = get_arg_val<uint32_t>(2);
    if (num_ch == 0) {
        return;
    }

    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr bool TA = get_compile_time_arg_val(3);
    constexpr uint32_t SBH = get_compile_time_arg_val(4);
    constexpr uint32_t SBW = get_compile_time_arg_val(5);
    constexpr uint32_t MT_TOP = get_compile_time_arg_val(6);
    constexpr uint32_t DEPTH = get_compile_time_arg_val(7);

    constexpr uint32_t cb_a = TA ? 2 : 0;
    constexpr uint32_t cb_out0 = 16;
    constexpr uint32_t A_TILES = MT * KT;
    constexpr uint32_t CH_OUT_TILES = MT * NT;
    constexpr uint32_t TOP_TILES = MT_TOP * NT;
    constexpr uint32_t SUB_TILES = SBH * SBW;
    constexpr uint32_t BAND_TILES = SBH * NT;

    constexpr auto a_args = TensorAccessorArgs<8>();
    constexpr auto o_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto sa = TensorAccessor(a_args, a_addr);
    const auto so = TensorAccessor(o_args, out_addr);

    const uint32_t tb_a = get_tile_size(cb_a);
    const uint32_t tb_out = (MT_TOP > 0) ? get_tile_size(cb_out0) : 0;
    const uint32_t bs_kt = bank_shift % KT;
    const uint32_t bs_mt = bank_shift % MT;
    const uint32_t bs_nt = bank_shift % NT;

    auto issue_read_a = [&](uint32_t c) {
        cb_reserve_back(cb_a, A_TILES);
        const uint32_t wa_base = get_write_ptr(cb_a);
        const uint32_t a_base = c * A_TILES;
        if constexpr (TA) {
            // A is stored [KT, MT]; sweep r inner (contiguous pages -> all 8 DRAM banks).
            for (uint32_t k = 0; k < KT; ++k) {
                const uint32_t k_page = a_base + k * MT;
                uint32_t r = bs_mt;
                for (uint32_t rr = 0; rr < MT; ++rr) {
                    noc_async_read_page(k_page + r, sa, wa_base + (r * KT + k) * tb_a);
                    if (++r == MT) r = 0;
                }
            }
        } else {
            for (uint32_t r = 0; r < MT; ++r) {
                const uint32_t r_off = r * KT;
                uint32_t k = bs_kt;
                for (uint32_t kk = 0; kk < KT; ++kk) {
                    noc_async_read_page(a_base + r_off + k, sa, wa_base + (r_off + k) * tb_a);
                    if (++k == KT) k = 0;
                }
            }
        }
    };

    auto finish_read_a = [&]() {
        noc_async_read_barrier();
        cb_push_back(cb_a, A_TILES);
    };

    auto issue_write_c_top = [&](uint32_t c) {
        if constexpr (MT_TOP > 0) {
            const uint32_t ch_base = c * CH_OUT_TILES;
            uint32_t waited = 0;
            uint32_t rd_base = 0;
            for (uint32_t m = 0; m < MT_TOP; m += SBH) {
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
                        noc_async_write_page(row_page + col, so, band_base + tile_off * tb_out);
                        if (++col == NT) col = 0;
                    }
                }
            }
        }
    };

    auto finish_write_c_top = [&]() {
        if constexpr (MT_TOP > 0) {
            noc_async_writes_flushed();
            cb_pop_front(cb_out0, TOP_TILES);
        }
    };

    if constexpr (DEPTH >= 2) {
        issue_read_a(first_ch);
        finish_read_a();
        for (uint32_t i = 0; i < num_ch; ++i) {
            if (i + 1 < num_ch) {
                issue_read_a(first_ch + i + 1);
                finish_read_a();
            }
            issue_write_c_top(first_ch + i);
            finish_write_c_top();
        }
    } else {
        for (uint32_t i = 0; i < num_ch; ++i) {
            issue_read_a(first_ch + i);
            finish_read_a();
            issue_write_c_top(first_ch + i);
            finish_write_c_top();
        }
    }
    if constexpr (MT_TOP > 0) {
        noc_async_write_barrier();
    }
}
