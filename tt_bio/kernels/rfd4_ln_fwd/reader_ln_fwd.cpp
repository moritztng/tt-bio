// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass LayerNorm / RMSNorm (+ optional Residual Add) forward reader
// (tt_bio/rfd4/ln_fwd_fused.py).
//
// Key Blackhole 12x10 optimizations:
//   1. Fills cb_scaler tile 0 with `1/p2` (for systolic matmul row reduction)
//      and tile 1 with `0` (for FPU `add_tiles_bcast_rows` of gamma/beta).
//   2. Issues gamma/beta + row 0 of x (+ res) under a single NOC read barrier
//      so compute broadcasts gamma/beta on FPU (~1 us) and starts row 0 with
//      zero idle RTT.
//   3. Bank-staggers tile reads by `bank_shift = core_idx % Wt` across all 8
//      GDDR6 channels, streaming 1 row per barrier into a multi-row CB (`441 GB/s`
//      verified on BH 12x10).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t res_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t gamma_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t beta_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);
    const uint32_t bank_shift = get_arg_val<uint32_t>(2);

    if (num_rows == 0) {
        return;
    }

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t DO_RES = get_compile_time_arg_val(1);
    constexpr uint32_t DO_GAMMA = get_compile_time_arg_val(2);
    constexpr uint32_t DO_BETA = get_compile_time_arg_val(3);
    constexpr uint32_t SCALER = get_compile_time_arg_val(4);

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_res = tt::CBIndex::c_1;
    constexpr uint32_t cb_gamma_raw = tt::CBIndex::c_2;
    constexpr uint32_t cb_beta_raw = tt::CBIndex::c_3;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_4;

    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto res_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto gm_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    constexpr auto bt_args = TensorAccessorArgs<gm_args.next_compile_time_args_offset()>();

    const auto sx = TensorAccessor(x_args, x_addr);
    const auto sres = TensorAccessor(res_args, res_addr);

    // Tile 0 of cb_scaler = all 1/p2 (bf16); tile 1 (when params exist) = all zeros (bf16).
    constexpr uint32_t scaler_tiles = (DO_GAMMA || DO_BETA) ? 2 : 1;
    cb_reserve_back(cb_scaler, scaler_tiles);
    volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 512; ++i) {
        sp[i] = SCALER;
    }
    if constexpr (scaler_tiles == 2) {
        for (uint32_t i = 512; i < 1024; ++i) {
            sp[i] = 0;
        }
    }
    cb_push_back(cb_scaler, scaler_tiles);

    const uint32_t tx = get_tile_size(cb_x);
    const uint32_t tres = DO_RES ? get_tile_size(cb_res) : 0;

    auto issue_row = [&](uint32_t page, uint32_t wx, uint32_t wr) {
        uint32_t j = bank_shift;
        if constexpr (DO_RES) {
            for (uint32_t k = 0; k < Wt; ++k) {
                noc_async_read_page(page + j, sx, wx + j * tx);
                noc_async_read_page(page + j, sres, wr + j * tres);
                if (++j == Wt) j = 0;
            }
        } else {
            for (uint32_t k = 0; k < Wt; ++k) {
                noc_async_read_page(page + j, sx, wx + j * tx);
                if (++j == Wt) j = 0;
            }
        }
    };

    // Issue gamma, beta, and row 0 of x (+ res) together under a single NOC barrier.
    if constexpr (DO_GAMMA) {
        const auto sgm = TensorAccessor(gm_args, gamma_addr);
        const uint32_t tg = get_tile_size(cb_gamma_raw);
        cb_reserve_back(cb_gamma_raw, Wt);
        const uint32_t wg = get_write_ptr(cb_gamma_raw);
        uint32_t j = bank_shift;
        for (uint32_t k = 0; k < Wt; ++k) {
            noc_async_read_page(j, sgm, wg + j * tg);
            if (++j == Wt) j = 0;
        }
    }
    if constexpr (DO_BETA) {
        const auto sbt = TensorAccessor(bt_args, beta_addr);
        const uint32_t tb = get_tile_size(cb_beta_raw);
        cb_reserve_back(cb_beta_raw, Wt);
        const uint32_t wb = get_write_ptr(cb_beta_raw);
        uint32_t j = bank_shift;
        for (uint32_t k = 0; k < Wt; ++k) {
            noc_async_read_page(j, sbt, wb + j * tb);
            if (++j == Wt) j = 0;
        }
    }
    {
        const uint32_t page0 = first_row * Wt;
        cb_reserve_back(cb_x, Wt);
        const uint32_t wx = get_write_ptr(cb_x);
        uint32_t wr = 0;
        if constexpr (DO_RES) {
            cb_reserve_back(cb_res, Wt);
            wr = get_write_ptr(cb_res);
        }
        issue_row(page0, wx, wr);
        noc_async_read_barrier();
        if constexpr (DO_GAMMA) cb_push_back(cb_gamma_raw, Wt);
        if constexpr (DO_BETA) cb_push_back(cb_beta_raw, Wt);
        cb_push_back(cb_x, Wt);
        if constexpr (DO_RES) cb_push_back(cb_res, Wt);
    }

    // Stream remaining rows 1 row per barrier into multi-row circular buffers.
    for (uint32_t r = 1; r < num_rows; ++r) {
        cb_reserve_back(cb_x, Wt);
        const uint32_t wx = get_write_ptr(cb_x);
        uint32_t wr = 0;
        if constexpr (DO_RES) {
            cb_reserve_back(cb_res, Wt);
            wr = get_write_ptr(cb_res);
        }
        issue_row((first_row + r) * Wt, wx, wr);
        noc_async_read_barrier();
        cb_push_back(cb_x, Wt);
        if constexpr (DO_RES) cb_push_back(cb_res, Wt);
    }
}
