// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused LayerNorm (+ optional Residual Grad Add) backward reader
// (tt_bio/rfd4/pair_trans_fused.py).
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t gamma_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t gres_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t DO_GAMMA = get_compile_time_arg_val(1);
    constexpr uint32_t DO_RES = get_compile_time_arg_val(2);
    constexpr uint32_t SCALER = get_compile_time_arg_val(3);  // packed bf16 1/p2
    constexpr uint32_t EPS = get_compile_time_arg_val(4);     // fp32 bits of eps

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_g = tt::CBIndex::c_1;
    constexpr uint32_t cb_gamma = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
    constexpr uint32_t cb_eps = tt::CBIndex::c_4;
    constexpr uint32_t cb_gres = tt::CBIndex::c_11;

    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto gm_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto gr_args = TensorAccessorArgs<gm_args.next_compile_time_args_offset()>();

    const auto sx = TensorAccessor(x_args, x_addr);
    const auto sg = TensorAccessor(g_args, g_addr);
    const auto sgr = TensorAccessor(gr_args, gres_addr);

    generate_reduce_scaler(cb_scaler, SCALER);
    {
        cb_reserve_back(cb_eps, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t i = 0; i < 1024; ++i) {
            p[i] = EPS;
        }
        cb_push_back(cb_eps, 1);
    }
    if constexpr (DO_GAMMA) {
        const auto sgm = TensorAccessor(gm_args, gamma_addr);
        const uint32_t tb = get_tile_size(cb_gamma);
        cb_reserve_back(cb_gamma, Wt);
        uint32_t w = get_write_ptr(cb_gamma);
        for (uint32_t j = 0; j < Wt; ++j, w += tb) {
            noc_async_read_page(j, sgm, w);
        }
        noc_async_read_barrier();
        cb_push_back(cb_gamma, Wt);
    }

    const uint32_t tx = get_tile_size(cb_x);
    const uint32_t tg = get_tile_size(cb_g);
    const uint32_t tgr = DO_RES ? get_tile_size(cb_gres) : 0;

    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t page = (first_row + r) * Wt;
        cb_reserve_back(cb_x, Wt);
        cb_reserve_back(cb_g, Wt);
        uint32_t wx = get_write_ptr(cb_x);
        uint32_t wg = get_write_ptr(cb_g);
        if constexpr (DO_RES) {
            cb_reserve_back(cb_gres, Wt);
            uint32_t wgr = get_write_ptr(cb_gres);
            for (uint32_t j = 0; j < Wt; ++j, wx += tx, wg += tg, wgr += tgr) {
                noc_async_read_page(page + j, sx, wx);
                noc_async_read_page(page + j, sg, wg);
                noc_async_read_page(page + j, sgr, wgr);
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, Wt);
            cb_push_back(cb_g, Wt);
            cb_push_back(cb_gres, Wt);
        } else {
            for (uint32_t j = 0; j < Wt; ++j, wx += tx, wg += tg) {
                noc_async_read_page(page + j, sx, wx);
                noc_async_read_page(page + j, sg, wg);
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, Wt);
            cb_push_back(cb_g, Wt);
        }
    }
}
