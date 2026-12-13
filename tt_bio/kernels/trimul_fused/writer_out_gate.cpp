// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// TriangleMultiplication fused output-gate writer (dual-NOC full-duplex):
// Prefetches g_out slice from xw [B, N, N, Cw] into cb_g (c_1) on NOC1 read channel while
// draining computed output tiles from cb_out (c_16) -> DRAM on NOC1 write channel.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t xw_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t g_tile_off = get_common_arg_val<uint32_t>(2);

    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t Ct = get_arg_val<uint32_t>(2);
    const uint32_t Ctw = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_g = 1;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t GRAN = 8;

    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto xw_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr);
    const auto xw = TensorAccessor(xw_args, xw_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);

    uint32_t row = first_tile / Ct;
    uint32_t ct = first_tile - row * Ct;
    uint32_t g_row_base = row * Ctw + g_tile_off;

    auto issue_g = [&](uint32_t n) {
        cb_reserve_back(cb_g, n);
        uint32_t lg = get_write_ptr(cb_g);
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_read_page(g_row_base + ct, xw, lg);
            lg += tile_bytes;
            if (++ct == Ct) {
                ct = 0;
                g_row_base += Ctw;
            }
        }
    };

    if (num_tiles > 0) {
        const uint32_t n0 = (num_tiles < GRAN) ? num_tiles : GRAN;
        issue_g(n0);
        noc_async_read_barrier();
        cb_push_back(cb_g, n0);
    }

    uint32_t t = first_tile;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        const uint32_t next_i = i + GRAN;
        const uint32_t n_next = (next_i < num_tiles)
            ? ((num_tiles - next_i < GRAN) ? (num_tiles - next_i) : GRAN)
            : 0;
        if (n_next > 0) {
            issue_g(n_next);
        }

        cb_wait_front(cb_out, n);
        uint32_t lo = get_read_ptr(cb_out);
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_write_page(t, out, lo);
            lo += tile_bytes;
            ++t;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, n);

        if (n_next > 0) {
            noc_async_read_barrier();
            cb_push_back(cb_g, n_next);
        }
    }
    noc_async_write_barrier();
}
