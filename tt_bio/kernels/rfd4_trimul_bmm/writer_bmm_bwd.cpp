// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused single-pass TriMul backward BMM writer (tt_bio/rfd4/trimul_bmm_fused.py).
// Drains dA[c] then dB[c] sequentially from shared cb_out (c_16) in 4-tile subblocks
// using non-blocking noc_async_writes_flushed() + single final noc_async_write_barrier().
//
// Common runtime args: da_addr, db_addr.
// Per-core runtime args: first_ch, num_ch.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t da_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t db_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t first_ch = get_arg_val<uint32_t>(0);
    const uint32_t num_ch = get_arg_val<uint32_t>(1);

    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr bool INCOMING = get_compile_time_arg_val(1);
    constexpr uint32_t SBH = get_compile_time_arg_val(2);
    constexpr uint32_t SBW = get_compile_time_arg_val(3);

    constexpr uint32_t cb_out = 16;
    constexpr uint32_t CH_TILES = NT * NT;
    constexpr uint32_t SUB_TILES = SBH * SBW;
    constexpr uint32_t SBH_A = (NT % 4 == 0) ? 4 : ((NT % 2 == 0) ? 2 : 1);

    constexpr auto da_args = TensorAccessorArgs<4>();
    constexpr auto db_args = TensorAccessorArgs<da_args.next_compile_time_args_offset()>();
    const auto sda = TensorAccessor(da_args, da_addr);
    const auto sdb = TensorAccessor(db_args, db_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);

    for (uint32_t c = first_ch; c < first_ch + num_ch; ++c) {
        const uint32_t ch_base = c * CH_TILES;

        // 1. Drain dA[c]
        if constexpr (!INCOMING) {
            for (uint32_t m = 0; m < NT; m += SBH) {
                const uint32_t row_base = ch_base + m * NT;
                for (uint32_t n = 0; n < NT; n += SBW) {
                    cb_wait_front(cb_out, SUB_TILES);
                    uint32_t rd = get_read_ptr(cb_out);
                    uint32_t p = row_base + n;
                    for (uint32_t r = 0; r < SBH; ++r, p += NT) {
                        for (uint32_t col = 0; col < SBW; ++col, rd += tile_bytes) {
                            noc_async_write_page(p + col, sda, rd);
                        }
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, SUB_TILES);
                }
            }
        } else {
            for (uint32_t m = 0; m < NT; m += SBH_A) {
                const uint32_t row_base = ch_base + m * NT;
                for (uint32_t n = 0; n < NT; ++n) {
                    cb_wait_front(cb_out, SBH_A);
                    uint32_t rd = get_read_ptr(cb_out);
                    uint32_t p = row_base + n;
                    for (uint32_t r = 0; r < SBH_A; ++r, p += NT, rd += tile_bytes) {
                        noc_async_write_page(p, sda, rd);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, SBH_A);
                }
            }
        }

        // 2. Drain dB[c]
        for (uint32_t m = 0; m < NT; m += SBH) {
            const uint32_t row_base = ch_base + m * NT;
            for (uint32_t n = 0; n < NT; n += SBW) {
                cb_wait_front(cb_out, SUB_TILES);
                uint32_t rd = get_read_ptr(cb_out);
                uint32_t p = row_base + n;
                for (uint32_t r = 0; r < SBH; ++r, p += NT) {
                    for (uint32_t col = 0; col < SBW; ++col, rd += tile_bytes) {
                        noc_async_write_page(p + col, sdb, rd);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, SUB_TILES);
            }
        }
    }
    noc_async_write_barrier();
}
