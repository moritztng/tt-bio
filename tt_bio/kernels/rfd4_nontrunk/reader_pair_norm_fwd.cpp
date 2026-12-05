// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused RFD4 PairBuilder double-RMSNorm + AdaLN forward reader
// (tt_bio/rfd4/nontrunk_fused.py):
//   Reads x [B, N, N, C] (fp32), lnw [1, 1, 1, C] (fp32), gamma [B, 1, 1, C] (fp32),
//   beta [B, 1, 1, C] (fp32). Each core processes strictly one batch index `batch_idx`,
//   loading lnw, gamma[batch_idx], and beta[batch_idx] once at startup.
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t lnw_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t gam_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t bet_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);
    const uint32_t batch_idx = get_arg_val<uint32_t>(2);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t SCALER = get_compile_time_arg_val(1);  // packed bf16 1/p2

    if (num_rows == 0) {
        return;
    }

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_lnw = tt::CBIndex::c_1;
    constexpr uint32_t cb_gam = tt::CBIndex::c_2;
    constexpr uint32_t cb_bet = tt::CBIndex::c_3;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_4;

    constexpr auto x_args = TensorAccessorArgs<2>();
    constexpr auto lnw_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto gam_args = TensorAccessorArgs<lnw_args.next_compile_time_args_offset()>();
    constexpr auto bet_args = TensorAccessorArgs<gam_args.next_compile_time_args_offset()>();

    const auto sx = TensorAccessor(x_args, x_addr);
    const auto slnw = TensorAccessor(lnw_args, lnw_addr);
    const auto sgam = TensorAccessor(gam_args, gam_addr);
    const auto sbet = TensorAccessor(bet_args, bet_addr);

    generate_reduce_scaler(cb_scaler, SCALER);

    const uint32_t tw = get_tile_size(cb_lnw);
    const uint32_t b_off = batch_idx * Wt;
    cb_reserve_back(cb_lnw, Wt);
    cb_reserve_back(cb_gam, Wt);
    cb_reserve_back(cb_bet, Wt);
    uint32_t w_lnw = get_write_ptr(cb_lnw);
    uint32_t w_gam = get_write_ptr(cb_gam);
    uint32_t w_bet = get_write_ptr(cb_bet);
    for (uint32_t j = 0; j < Wt; ++j, w_lnw += tw, w_gam += tw, w_bet += tw) {
        noc_async_read_page(j, slnw, w_lnw);
        noc_async_read_page(b_off + j, sgam, w_gam);
        noc_async_read_page(b_off + j, sbet, w_bet);
    }
    noc_async_read_barrier();
    cb_push_back(cb_lnw, Wt);
    cb_push_back(cb_gam, Wt);
    cb_push_back(cb_bet, Wt);

    const uint32_t tx = get_tile_size(cb_x);
    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t page = (first_row + r) * Wt;
        cb_reserve_back(cb_x, Wt);
        uint32_t wx = get_write_ptr(cb_x);
        for (uint32_t j = 0; j < Wt; ++j, wx += tx) {
            noc_async_read_page(page + j, sx, wx);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, Wt);
    }
}
