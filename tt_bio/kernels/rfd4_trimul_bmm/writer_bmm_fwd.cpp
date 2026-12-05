// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul forward BMM NOC1 dataflow kernel (tt_bio/rfd4/trimul_bmm_fused.py).
// Symmetric Dual-NOC + Full-Duplex R/W overlap partner to reader_bmm_fwd.cpp (NOC0):
//   - Reads whole-channel B[c] (KT*NT tiles) into cb_b (c_1) on NOC1 in parallel with A[c]
//     using bank-staggered tile order (eliminates 8x same-bank collision on TB=1).
//   - Overlaps async DRAM reads of B[c+1] with async DRAM writes of C_bot[c] (rows MT_TOP..MT-1)
//     on full-duplex NOC1 with a single flush per channel.
//
// Common runtime args: b_addr, out_addr.
// Per-core runtime args: first_ch, num_ch, bank_shift.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t b_addr = get_common_arg_val<uint32_t>(0);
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
    constexpr bool TB = get_compile_time_arg_val(3);
    constexpr uint32_t SBH = get_compile_time_arg_val(4);
    constexpr uint32_t SBW = get_compile_time_arg_val(5);
    constexpr uint32_t MT_TOP = get_compile_time_arg_val(6);
    constexpr uint32_t DEPTH = get_compile_time_arg_val(7);

    constexpr uint32_t cb_b = 1;
    constexpr uint32_t cb_out1 = 17;
    constexpr uint32_t B_TILES = KT * NT;
    constexpr uint32_t CH_OUT_TILES = MT * NT;
    constexpr uint32_t BOT_TILES = (MT - MT_TOP) * NT;
    constexpr uint32_t SUB_TILES = SBH * SBW;
    constexpr uint32_t BAND_TILES = SBH * NT;

    constexpr auto b_args = TensorAccessorArgs<8>();
    constexpr auto o_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    const auto sb = TensorAccessor(b_args, b_addr);
    const auto so = TensorAccessor(o_args, out_addr);

    const uint32_t tb_b = get_tile_size(cb_b);
    const uint32_t tb_out = get_tile_size(cb_out1);
    const uint32_t bs_kt = bank_shift % KT;
    const uint32_t bs_nt = bank_shift % NT;

    auto issue_read_b = [&](uint32_t c) {
        cb_reserve_back(cb_b, B_TILES);
        const uint32_t wb_base = get_write_ptr(cb_b);
        const uint32_t b_base = c * B_TILES;
        if constexpr (TB) {
            // B is stored [NT, KT]; sweep k inner (contiguous pages -> all 8 DRAM banks),
            // placing tile (n, k) at cb_b[k * NT + n] for matmul unpacker TB=1.
            for (uint32_t n = 0; n < NT; ++n) {
                const uint32_t n_page = b_base + n * KT;
                uint32_t k = bs_kt;
                for (uint32_t kk = 0; kk < KT; ++kk) {
                    noc_async_read_page(n_page + k, sb, wb_base + (k * NT + n) * tb_b);
                    if (++k == KT) k = 0;
                }
            }
        } else {
            for (uint32_t k = 0; k < KT; ++k) {
                const uint32_t k_off = k * NT;
                uint32_t n = bs_nt;
                for (uint32_t nn = 0; nn < NT; ++nn) {
                    noc_async_read_page(b_base + k_off + n, sb, wb_base + (k_off + n) * tb_b);
                    if (++n == NT) n = 0;
                }
            }
        }
    };

    auto finish_read_b = [&]() {
        noc_async_read_barrier();
        cb_push_back(cb_b, B_TILES);
    };

    auto issue_write_c_bot = [&](uint32_t c) {
        const uint32_t ch_base = c * CH_OUT_TILES;
        uint32_t waited = 0;
        uint32_t rd_base = 0;
        for (uint32_t m = MT_TOP; m < MT; m += SBH) {
            waited += BAND_TILES;
            cb_wait_front(cb_out1, waited);
            if (m == MT_TOP) {
                rd_base = get_read_ptr(cb_out1);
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
    };

    auto finish_write_c_bot = [&]() {
        noc_async_writes_flushed();
        cb_pop_front(cb_out1, BOT_TILES);
    };

    if constexpr (DEPTH >= 2) {
        issue_read_b(first_ch);
        finish_read_b();
        for (uint32_t i = 0; i < num_ch; ++i) {
            if (i + 1 < num_ch) {
                issue_read_b(first_ch + i + 1);
                finish_read_b();
            }
            issue_write_c_bot(first_ch + i);
            finish_write_c_bot();
        }
    } else {
        for (uint32_t i = 0; i < num_ch; ++i) {
            issue_read_b(first_ch + i);
            finish_read_b();
            issue_write_c_bot(first_ch + i);
            finish_write_c_bot();
        }
    }
    noc_async_write_barrier();
}
