// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// masked_residual_dual forward reader:
//   y  = x + u * col0(mask)
//   lo = rne_bf16(y)   (when DUAL=1, x is fp32)
// Streams rows of WT contiguous tiles (one mask tile per row, GRAN tiles per batch).
// Common args: [x_addr, u_addr, m_addr].
// Per-core args: [row0, nrows].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t GRAN = get_compile_time_arg_val(1);
    constexpr auto x_args = TensorAccessorArgs<2>();
    constexpr auto u_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<u_args.next_compile_time_args_offset()>();

    const auto sx = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto su = TensorAccessor(u_args, get_common_arg_val<uint32_t>(1));
    const auto sm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(2));

    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_x = 0;
    constexpr uint32_t cb_u = 1;
    constexpr uint32_t cb_m = 2;

    const uint32_t xs = get_tile_size(cb_x);
    const uint32_t us = get_tile_size(cb_u);

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t row = row0 + r;
        cb_reserve_back(cb_m, 1);
        noc_async_read_page(row, sm, get_write_ptr(cb_m));

        const uint32_t base = row * WT;
        for (uint32_t c = 0; c < WT; c += GRAN) {
            cb_reserve_back(cb_x, GRAN);
            cb_reserve_back(cb_u, GRAN);
            uint32_t wx = get_write_ptr(cb_x);
            uint32_t wu = get_write_ptr(cb_u);
            for (uint32_t k = 0; k < GRAN; ++k, wx += xs, wu += us) {
                const uint32_t p = base + c + k;
                noc_async_read_page(p, sx, wx);
                noc_async_read_page(p, su, wu);
            }
            noc_async_read_barrier();
            if (c == 0) {
                cb_push_back(cb_m, 1);
            }
            cb_push_back(cb_x, GRAN);
            cb_push_back(cb_u, GRAN);
        }
    }
}
