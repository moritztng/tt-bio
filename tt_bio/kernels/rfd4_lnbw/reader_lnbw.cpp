// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// LayerNorm / RMSNorm backward reader (tt_bio/lnbw.py):
// Generates 1-tile bf16 cb_scaler (1/p2), 1-tile fp32 cb_eps, and 1-tile fp32 cb_zero,
// loads gamma once into L1, then streams tile-rows of (x, g) with double-buffered CBs.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t gamma_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t DO_GAMMA = get_compile_time_arg_val(1);
    constexpr uint32_t SCALER = get_compile_time_arg_val(2);  // packed bf16 1/p2
    constexpr uint32_t EPS = get_compile_time_arg_val(3);     // fp32 eps bits

    constexpr uint32_t cb_x = 0;
    constexpr uint32_t cb_g = 1;
    constexpr uint32_t cb_gamma = 2;
    constexpr uint32_t cb_scaler = 3;
    constexpr uint32_t cb_eps = 4;
    constexpr uint32_t cb_zero = 15;

    constexpr auto x_args = TensorAccessorArgs<4>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto gm_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const auto sx = TensorAccessor(x_args, x_addr);
    const auto sg = TensorAccessor(g_args, g_addr);

    cb_reserve_back(cb_scaler, 1);
    volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 512; ++i) {
        sp[i] = SCALER;
    }
    cb_push_back(cb_scaler, 1);

    cb_reserve_back(cb_eps, 1);
    volatile tt_l1_ptr uint32_t* ep = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
    for (uint32_t i = 0; i < 1024; ++i) {
        ep[i] = EPS;
    }
    cb_push_back(cb_eps, 1);

    cb_reserve_back(cb_zero, 1);
    volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_zero));
    for (uint32_t i = 0; i < 1024; ++i) {
        zp[i] = 0;
    }
    cb_push_back(cb_zero, 1);

    if constexpr (DO_GAMMA) {
        const auto sgm = TensorAccessor(gm_args, gamma_addr);
        const uint32_t tgm = get_tile_size(cb_gamma);
        cb_reserve_back(cb_gamma, Wt);
        uint32_t w = get_write_ptr(cb_gamma);
        for (uint32_t j = 0; j < Wt; ++j, w += tgm) {
            noc_async_read_page(j, sgm, w);
        }
        noc_async_read_barrier();
        cb_push_back(cb_gamma, Wt);
    }

    const uint32_t tx = get_tile_size(cb_x);
    const uint32_t tg = get_tile_size(cb_g);
    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t page = (first_row + r) * Wt;
        cb_reserve_back(cb_x, Wt);
        cb_reserve_back(cb_g, Wt);
        uint32_t wx = get_write_ptr(cb_x);
        uint32_t wg = get_write_ptr(cb_g);
        for (uint32_t j = 0; j < Wt; ++j, wx += tx) {
            noc_async_read_page(page + j, sx, wx);
        }
        for (uint32_t j = 0; j < Wt; ++j, wg += tg) {
            noc_async_read_page(page + j, sg, wg);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, Wt);
        cb_push_back(cb_g, Wt);
    }
}
