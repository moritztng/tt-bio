// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused ReLU backward + bias-grad reader (tt_bio/rfd4/pair_trans_fused.py):
// Streams BLK-tile chunks of dout (cb_d) and h (cb_h) per tile-row, plus unit reduce scaler.
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    const uint32_t d_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t h_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t BLK = get_compile_time_arg_val(1);
    constexpr uint32_t cb_d = tt::CBIndex::c_0;
    constexpr uint32_t cb_h = tt::CBIndex::c_1;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;

    constexpr auto d_args = TensorAccessorArgs<2>();
    constexpr auto h_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    const auto sd = TensorAccessor(d_args, d_addr);
    const auto sh = TensorAccessor(h_args, h_addr);

    generate_reduce_scaler(cb_scaler, 0x3f803f80u);  // 1.0 in bf16 for exact REDUCE_COL sum

    const uint32_t tb_d = get_tile_size(cb_d);
    const uint32_t tb_h = get_tile_size(cb_h);

    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t row_base = (first_row + r) * Wt;
        for (uint32_t k0 = 0; k0 < Wt; k0 += BLK) {
            const uint32_t n = (Wt - k0 < BLK) ? (Wt - k0) : BLK;
            cb_reserve_back(cb_d, n);
            cb_reserve_back(cb_h, n);
            uint32_t wd = get_write_ptr(cb_d);
            uint32_t wh = get_write_ptr(cb_h);
            for (uint32_t j = 0; j < n; ++j, wd += tb_d, wh += tb_h) {
                noc_async_read_page(row_base + k0 + j, sd, wd);
                noc_async_read_page(row_base + k0 + j, sh, wh);
            }
            noc_async_read_barrier();
            cb_push_back(cb_d, n);
            cb_push_back(cb_h, n);
        }
    }
}
