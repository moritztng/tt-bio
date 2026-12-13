// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// TriangleMultiplication fused output-gate BACKWARD writer:
// Writes dp_out [B, N, N, C] contiguously and writes dg_out straight into grad_slab [B, N, N, Cw]
// at tile offset g_tile_off (or into a standalone [B, N, N, C] tensor when Ctw == Ct && g_tile_off == 0).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dp_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dg_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t g_tile_off = get_common_arg_val<uint32_t>(2);

    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t Ct = get_arg_val<uint32_t>(2);
    const uint32_t Ctw = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_dp = 16;
    constexpr uint32_t cb_dg = 17;
    constexpr uint32_t GRAN = 8;

    constexpr auto dp_args = TensorAccessorArgs<0>();
    constexpr auto dg_args = TensorAccessorArgs<dp_args.next_compile_time_args_offset()>();
    const auto dp = TensorAccessor(dp_args, dp_addr);
    const auto dg = TensorAccessor(dg_args, dg_addr);
    const uint32_t tile_bytes = get_tile_size(cb_dp);

    uint32_t t = first_tile;
    uint32_t row = t / Ct;
    uint32_t ct = t - row * Ct;
    uint32_t g_row_base = row * Ctw + g_tile_off;

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_dp, n);
        cb_wait_front(cb_dg, n);
        uint32_t ldp = get_read_ptr(cb_dp);
        uint32_t ldg = get_read_ptr(cb_dg);
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_write_page(t, dp, ldp);
            noc_async_write_page(g_row_base + ct, dg, ldg);
            ldp += tile_bytes;
            ldg += tile_bytes;
            ++t;
            if (++ct == Ct) {
                ct = 0;
                g_row_base += Ctw;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_dp, n);
        cb_pop_front(cb_dg, n);
    }
    noc_async_write_barrier();
}
