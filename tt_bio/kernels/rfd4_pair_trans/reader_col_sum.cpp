// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused leading-dimension column sum reader (tt_bio/rfd4/pair_trans_fused.py):
// Streams bank-staggered RBLK*Wt-tile bursts of x from DRAM into cb_x (spreading reads across
// all 8 GDDR6 channels while keeping canonical CB tile order) + unit bf16 reduce scaler (1.0).
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);
    const uint32_t bank_shift = get_arg_val<uint32_t>(2);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t RBLK = get_compile_time_arg_val(1);
    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_1;

    constexpr auto x_args = TensorAccessorArgs<2>();
    const auto sx = TensorAccessor(x_args, x_addr);

    generate_reduce_scaler(cb_scaler, 0x3f803f80u);  // 1.0 in bf16

    const uint32_t tb = get_tile_size(cb_x);
    uint32_t r = 0;
    while (r + RBLK <= num_rows) {
        const uint32_t n_tiles = RBLK * Wt;
        cb_reserve_back(cb_x, n_tiles);
        const uint32_t wx_base = get_write_ptr(cb_x);
        for (uint32_t rr = 0; rr < RBLK; ++rr) {
            const uint32_t page = (first_row + r + rr) * Wt;
            const uint32_t wx = wx_base + rr * Wt * tb;
            uint32_t j = bank_shift;
            for (uint32_t k = 0; k < Wt; ++k) {
                noc_async_read_page(page + j, sx, wx + j * tb);
                if (++j == Wt) j = 0;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, n_tiles);
        r += RBLK;
    }
    for (; r < num_rows; ++r) {
        const uint32_t page = (first_row + r) * Wt;
        cb_reserve_back(cb_x, Wt);
        const uint32_t wx = get_write_ptr(cb_x);
        uint32_t j = bank_shift;
        for (uint32_t k = 0; k < Wt; ++k) {
            noc_async_read_page(page + j, sx, wx + j * tb);
            if (++j == Wt) j = 0;
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, Wt);
    }
}
