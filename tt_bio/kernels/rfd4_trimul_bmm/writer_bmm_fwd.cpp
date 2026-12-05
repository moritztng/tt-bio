// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul forward BMM writer (tt_bio/rfd4/trimul_bmm_fused.py).
// Drains contiguous SBH x SBW output subblocks (4 tiles) immediately as compute produces them,
// using non-blocking noc_async_writes_flushed() + single final noc_async_write_barrier().
//
// Common runtime args: out_addr.
// Per-core runtime args: first_ch, num_ch.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t first_ch = get_arg_val<uint32_t>(0);
    const uint32_t num_ch = get_arg_val<uint32_t>(1);

    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t SBH = get_compile_time_arg_val(2);
    constexpr uint32_t SBW = get_compile_time_arg_val(3);

    constexpr uint32_t cb_out = 16;
    constexpr uint32_t SUB_TILES = SBH * SBW;
    constexpr uint32_t CH_TILES = MT * NT;

    constexpr auto o_args = TensorAccessorArgs<4>();
    const auto so = TensorAccessor(o_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);

    for (uint32_t c = first_ch; c < first_ch + num_ch; ++c) {
        const uint32_t ch_base = c * CH_TILES;
        for (uint32_t m = 0; m < MT; m += SBH) {
            const uint32_t row_base = ch_base + m * NT;
            for (uint32_t n = 0; n < NT; n += SBW) {
                cb_wait_front(cb_out, SUB_TILES);
                uint32_t rd = get_read_ptr(cb_out);
                uint32_t p = row_base + n;
                for (uint32_t r = 0; r < SBH; ++r, p += NT) {
                    for (uint32_t col = 0; col < SBW; ++col, rd += tile_bytes) {
                        noc_async_write_page(p + col, so, rd);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, SUB_TILES);
            }
        }
    }
    noc_async_write_barrier();
}
