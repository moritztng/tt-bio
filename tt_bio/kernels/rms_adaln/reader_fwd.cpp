// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln forward reader (tt_bio/rms_adaln.py):
// Reads one tile-row of x first so compute starts RMS reduction immediately, then bursts
// the full row of g_pre and beta into L1 in one async read pass.
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr auto x_args = TensorAccessorArgs<1>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto g = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1));
    const auto b = TensorAccessor(b_args, get_common_arg_val<uint32_t>(2));

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_g = tt::CBIndex::c_1;
    constexpr uint32_t cb_b = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
    const uint32_t tb_x = get_tile_size(cb_x);
    const uint32_t tb_g = get_tile_size(cb_g);
    const uint32_t tb_b = get_tile_size(cb_b);

    generate_reduce_scaler(cb_scaler, 0x3f803f80u);

    for (uint32_t r = r0; r < r0 + nr; ++r) {
        const uint32_t row_base = r * KT;
        cb_reserve_back(cb_x, KT);
        uint32_t wx = get_write_ptr(cb_x);
        for (uint32_t k = 0; k < KT; ++k, wx += tb_x) {
            noc_async_read_page(row_base + k, x, wx);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, KT);

        cb_reserve_back(cb_g, KT);
        cb_reserve_back(cb_b, KT);
        uint32_t wg = get_write_ptr(cb_g);
        uint32_t wb = get_write_ptr(cb_b);
        for (uint32_t k = 0; k < KT; ++k, wg += tb_g, wb += tb_b) {
            noc_async_read_page(row_base + k, g, wg);
            noc_async_read_page(row_base + k, b, wb);
        }
        noc_async_read_barrier();
        cb_push_back(cb_g, KT);
        cb_push_back(cb_b, KT);
    }
}
