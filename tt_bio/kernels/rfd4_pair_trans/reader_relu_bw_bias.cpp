// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused ReLU backward + bias-grad reader (tt_bio/rfd4/pair_trans_fused.py):
// - Generates 2-tile bf16 cb_scaler (tile 0 = 1.0 for exact REDUCE_COL sum, tile 1 = 0.0 for tail add).
// - Bank-staggers GDDR6 tile reads within each BLK chunk by `bank_shift` across all 8 DRAM channels
//   while preserving canonical tile order in cb_d / cb_h.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t d_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t h_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);
    const uint32_t bank_shift = get_arg_val<uint32_t>(2);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t BLK = get_compile_time_arg_val(1);
    constexpr uint32_t cb_d = tt::CBIndex::c_0;
    constexpr uint32_t cb_h = tt::CBIndex::c_1;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;

    constexpr auto d_args = TensorAccessorArgs<2>();
    constexpr auto h_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    const auto sd = TensorAccessor(d_args, d_addr);
    const auto sh = TensorAccessor(h_args, h_addr);

    // cb_scaler: tile 0 = 1.0 (bf16) for REDUCE_COL, tile 1 = 0.0 (bf16) for odd-row tail add.
    cb_reserve_back(cb_scaler, 2);
    volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 512; ++i) {
        sp[i] = 0x3f803f80u;
    }
    for (uint32_t i = 512; i < 1024; ++i) {
        sp[i] = 0;
    }
    cb_push_back(cb_scaler, 2);

    const uint32_t tb_d = get_tile_size(cb_d);
    const uint32_t tb_h = get_tile_size(cb_h);

    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t row_base = (first_row + r) * Wt;
        for (uint32_t k0 = 0; k0 < Wt; k0 += BLK) {
            const uint32_t n = (Wt - k0 < BLK) ? (Wt - k0) : BLK;
            cb_reserve_back(cb_d, n);
            cb_reserve_back(cb_h, n);
            const uint32_t wd = get_write_ptr(cb_d);
            const uint32_t wh = get_write_ptr(cb_h);
            uint32_t j = (n == BLK) ? bank_shift : 0;
            for (uint32_t k = 0; k < n; ++k) {
                noc_async_read_page(row_base + k0 + j, sd, wd + j * tb_d);
                noc_async_read_page(row_base + k0 + j, sh, wh + j * tb_h);
                if (++j == n) j = 0;
            }
            noc_async_read_barrier();
            cb_push_back(cb_d, n);
            cb_push_back(cb_h, n);
        }
    }
}
