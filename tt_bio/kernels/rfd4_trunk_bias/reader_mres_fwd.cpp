// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// masked_residual_dual forward reader (v2):
//   y  = x + u * col0(mask)
//   lo = rne_bf16(y)   (when DUAL=1, x is fp32)
// Streams rows of WT tiles with 8/8 GDDR6 bank-staggered chunk+tile rotation matching writer,
// and batches per-tensor reads (all x then all u) to avoid GDDR6 row-buffer bank conflicts.
// Common args: [x_addr, u_addr, m_addr].
// Per-core args: [row0, nrows, cid].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t GRAN = get_compile_time_arg_val(1);
    constexpr uint32_t N_CHUNKS = WT / GRAN;
    constexpr auto x_args = TensorAccessorArgs<2>();
    constexpr auto u_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<u_args.next_compile_time_args_offset()>();

    const auto sx = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto su = TensorAccessor(u_args, get_common_arg_val<uint32_t>(1));
    const auto sm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(2));

    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);
    const uint32_t cid = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_x = 0;
    constexpr uint32_t cb_u = 1;
    constexpr uint32_t cb_m = 2;

    const uint32_t xs = get_tile_size(cb_x);
    const uint32_t us = get_tile_size(cb_u);

    const uint32_t k_shift = cid % GRAN;
    const uint32_t c_shift = (N_CHUNKS > 1) ? ((cid / GRAN) % N_CHUNKS) : 0;

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t row = row0 + r;
        cb_reserve_back(cb_m, 1);
        noc_async_read_page(row, sm, get_write_ptr(cb_m));

        const uint32_t base = row * WT;
        uint32_t c_idx = c_shift;
        for (uint32_t ci = 0; ci < N_CHUNKS; ++ci) {
            const uint32_t c = c_idx * GRAN;
            if (++c_idx == N_CHUNKS) c_idx = 0;

            cb_reserve_back(cb_x, GRAN);
            cb_reserve_back(cb_u, GRAN);
            uint32_t wx = get_write_ptr(cb_x);
            uint32_t wu = get_write_ptr(cb_u);

            uint32_t kr = k_shift;
            for (uint32_t k = 0; k < GRAN; ++k, wx += xs) {
                noc_async_read_page(base + c + kr, sx, wx);
                if (++kr == GRAN) kr = 0;
            }
            kr = k_shift;
            for (uint32_t k = 0; k < GRAN; ++k, wu += us) {
                noc_async_read_page(base + c + kr, su, wu);
                if (++kr == GRAN) kr = 0;
            }
            noc_async_read_barrier();
            if (ci == 0) {
                cb_push_back(cb_m, 1);
            }
            cb_push_back(cb_x, GRAN);
            cb_push_back(cb_u, GRAN);
        }
    }
}
