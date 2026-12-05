// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// TriangleMultiplication fused output-gate reader:
// Reads p_out [B, N, N, C] (contiguous tile t) and g_out slice from xw [B, N, N, Cw]
// at tile offset g_tile_off (page = (t / Ct) * Ctw + g_tile_off + (t % Ct)), GRAN=4 tiles/barrier.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t p_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t xw_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t g_tile_off = get_common_arg_val<uint32_t>(2);

    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t Ct = get_arg_val<uint32_t>(2);
    const uint32_t Ctw = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_p = 0;
    constexpr uint32_t cb_g = 1;
    constexpr uint32_t GRAN = 4;

    constexpr auto p_args = TensorAccessorArgs<0>();
    constexpr auto xw_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    const auto p = TensorAccessor(p_args, p_addr);
    const auto xw = TensorAccessor(xw_args, xw_addr);
    const uint32_t tile_bytes = get_tile_size(cb_p);

    uint32_t t = first_tile;
    uint32_t row = t / Ct;
    uint32_t ct = t - row * Ct;
    uint32_t g_row_base = row * Ctw + g_tile_off;

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_reserve_back(cb_p, n);
        cb_reserve_back(cb_g, n);
        uint32_t lp = get_write_ptr(cb_p);
        uint32_t lg = get_write_ptr(cb_g);
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_read_page(t, p, lp);
            noc_async_read_page(g_row_base + ct, xw, lg);
            lp += tile_bytes;
            lg += tile_bytes;
            ++t;
            if (++ct == Ct) {
                ct = 0;
                g_row_base += Ctw;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_p, n);
        cb_push_back(cb_g, n);
    }
}
