// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln backward reader (tt_bio/rms_adaln.py):
// Reads one tile-row of x, then d and g_pre into L1 CBs (one DRAM read each).
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr auto x_args = TensorAccessorArgs<1>();
    constexpr auto d_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();

    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto d = TensorAccessor(d_args, get_common_arg_val<uint32_t>(1));
    const auto g = TensorAccessor(g_args, get_common_arg_val<uint32_t>(2));

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_d = tt::CBIndex::c_1;
    constexpr uint32_t cb_g = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
    const uint32_t tb_x = get_tile_size(cb_x);
    const uint32_t tb_d = get_tile_size(cb_d);
    const uint32_t tb_g = get_tile_size(cb_g);

    generate_reduce_scaler(cb_scaler, 0x3f803f80u);

    for (uint32_t r = r0; r < r0 + nr; ++r) {
        const uint32_t row_base = r * KT;
        // Land x first so compute can start RMSNorm rstd while d and g_pre stream in.
        cb_reserve_back(cb_x, KT);
        uint32_t wx = get_write_ptr(cb_x);
        for (uint32_t k = 0; k < KT; ++k, wx += tb_x) {
            noc_async_read_page(row_base + k, x, wx);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, KT);

        cb_reserve_back(cb_d, KT);
        cb_reserve_back(cb_g, KT);
        uint32_t wd = get_write_ptr(cb_d);
        uint32_t wg = get_write_ptr(cb_g);
        for (uint32_t k = 0; k < KT; ++k, wd += tb_d, wg += tb_g) {
            noc_async_read_page(row_base + k, d, wd);
            noc_async_read_page(row_base + k, g, wg);
        }
        noc_async_read_barrier();
        cb_push_back(cb_d, KT);
        cb_push_back(cb_g, KT);
    }
}
