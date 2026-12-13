// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused ReLU backward reader (tt_bio/rfd4/pair_trans_fused.py):
// Streams GRAN tiles at a time of dout (cb_d) and h_post_relu (cb_h) from DRAM.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t d_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t h_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t cb_d = tt::CBIndex::c_0;
    constexpr uint32_t cb_h = tt::CBIndex::c_1;

    constexpr auto d_args = TensorAccessorArgs<1>();
    constexpr auto h_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    const auto sd = TensorAccessor(d_args, d_addr);
    const auto sh = TensorAccessor(h_args, h_addr);

    const uint32_t tb_d = get_tile_size(cb_d);
    const uint32_t tb_h = get_tile_size(cb_h);

    uint32_t t = first_tile;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_reserve_back(cb_d, n);
        cb_reserve_back(cb_h, n);
        uint32_t wd = get_write_ptr(cb_d);
        uint32_t wh = get_write_ptr(cb_h);
        for (uint32_t k = 0; k < n; ++k, wd += tb_d, wh += tb_h) {
            noc_async_read_page(t + k, sd, wd);
            noc_async_read_page(t + k, sh, wh);
        }
        noc_async_read_barrier();
        cb_push_back(cb_d, n);
        cb_push_back(cb_h, n);
        t += n;
    }
}
