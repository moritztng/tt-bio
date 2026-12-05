// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// High-throughput Blackhole 12x10 LayerNorm / RMSNorm backward reader (tt_bio/lnbw.py):
// - Generates 2-tile cb_scaler (tile 0 = 1/p2 bf16 for REDUCE_ROW/COL, tile 1 = 0.0 bf16 for gamma bcast)
//   and 1-tile fp32 cb_zero (for 1-tile rstd broadcast & zero-reconfig fp32 dx epilogue).
// - Bank-staggers GDDR6 tile reads by `bank_shift = core_idx % Wt` across all 8 DRAM channels.
// - Issues gamma + row 0 of (x, g) under a single NOC barrier to eliminate startup RTT.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t gamma_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);
    const uint32_t bank_shift = get_arg_val<uint32_t>(2);

    if (num_rows == 0) {
        return;
    }

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t DO_GAMMA = get_compile_time_arg_val(1);
    constexpr uint32_t SCALER = get_compile_time_arg_val(2);  // packed bf16 1/p2

    constexpr uint32_t cb_x = 0;
    constexpr uint32_t cb_g = 1;
    constexpr uint32_t cb_gamma_raw = 2;
    constexpr uint32_t cb_scaler = 3;
    constexpr uint32_t cb_zero = 4;

    constexpr auto x_args = TensorAccessorArgs<3>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto gm_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const auto sx = TensorAccessor(x_args, x_addr);
    const auto sg = TensorAccessor(g_args, g_addr);

    // cb_scaler: tile 0 = all 1/p2 (bf16), tile 1 = all 0.0 (bf16).
    cb_reserve_back(cb_scaler, 2);
    volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 512; ++i) {
        sp[i] = SCALER;
    }
    for (uint32_t i = 512; i < 1024; ++i) {
        sp[i] = 0;
    }
    cb_push_back(cb_scaler, 2);

    // cb_zero: 1 fp32 zero tile.
    cb_reserve_back(cb_zero, 1);
    volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_zero));
    for (uint32_t i = 0; i < 1024; ++i) {
        zp[i] = 0;
    }
    cb_push_back(cb_zero, 1);

    const uint32_t tx = get_tile_size(cb_x);
    const uint32_t tg = get_tile_size(cb_g);

    auto issue_row = [&](uint32_t page, uint32_t wx, uint32_t wg) {
        uint32_t j = bank_shift;
        for (uint32_t k = 0; k < Wt; ++k) {
            noc_async_read_page(page + j, sx, wx + j * tx);
            noc_async_read_page(page + j, sg, wg + j * tg);
            if (++j == Wt) j = 0;
        }
    };

    if constexpr (DO_GAMMA) {
        const auto sgm = TensorAccessor(gm_args, gamma_addr);
        const uint32_t tgm = get_tile_size(cb_gamma_raw);
        cb_reserve_back(cb_gamma_raw, Wt);
        const uint32_t wgm = get_write_ptr(cb_gamma_raw);
        uint32_t j = bank_shift;
        for (uint32_t k = 0; k < Wt; ++k) {
            noc_async_read_page(j, sgm, wgm + j * tgm);
            if (++j == Wt) j = 0;
        }
    }
    {
        cb_reserve_back(cb_x, Wt);
        cb_reserve_back(cb_g, Wt);
        const uint32_t wx = get_write_ptr(cb_x);
        const uint32_t wg = get_write_ptr(cb_g);
        issue_row(first_row * Wt, wx, wg);
        noc_async_read_barrier();
        if constexpr (DO_GAMMA) {
            cb_push_back(cb_gamma_raw, Wt);
        }
        cb_push_back(cb_x, Wt);
        cb_push_back(cb_g, Wt);
    }

    for (uint32_t r = 1; r < num_rows; ++r) {
        cb_reserve_back(cb_x, Wt);
        cb_reserve_back(cb_g, Wt);
        const uint32_t wx = get_write_ptr(cb_x);
        const uint32_t wg = get_write_ptr(cb_g);
        issue_row((first_row + r) * Wt, wx, wg);
        noc_async_read_barrier();
        cb_push_back(cb_x, Wt);
        cb_push_back(cb_g, Wt);
    }
}
