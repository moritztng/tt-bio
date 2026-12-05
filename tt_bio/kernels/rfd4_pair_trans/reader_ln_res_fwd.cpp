// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused LayerNorm (+ optional Residual Add) forward reader
// (tt_bio/rfd4/pair_trans_fused.py).
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    const uint32_t z_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t res_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t gamma_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t beta_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t DO_RES = get_compile_time_arg_val(1);
    constexpr uint32_t DO_GAMMA = get_compile_time_arg_val(2);
    constexpr uint32_t DO_BETA = get_compile_time_arg_val(3);
    constexpr uint32_t SCALER = get_compile_time_arg_val(4);  // packed bf16 1/p2
    constexpr uint32_t EPS = get_compile_time_arg_val(5);     // fp32 bits of eps

    constexpr uint32_t cb_z = tt::CBIndex::c_0;
    constexpr uint32_t cb_res = tt::CBIndex::c_1;
    constexpr uint32_t cb_gamma = tt::CBIndex::c_2;
    constexpr uint32_t cb_beta = tt::CBIndex::c_3;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_4;
    constexpr uint32_t cb_eps = tt::CBIndex::c_5;

    constexpr auto z_args = TensorAccessorArgs<6>();
    constexpr auto res_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    constexpr auto gm_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    constexpr auto bt_args = TensorAccessorArgs<gm_args.next_compile_time_args_offset()>();

    const auto sz = TensorAccessor(z_args, z_addr);
    const auto sres = TensorAccessor(res_args, res_addr);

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
    if constexpr (DO_BETA) {
        const auto sbt = TensorAccessor(bt_args, beta_addr);
        const uint32_t tb = get_tile_size(cb_beta);
        cb_reserve_back(cb_beta, Wt);
        uint32_t w = get_write_ptr(cb_beta);
        for (uint32_t j = 0; j < Wt; ++j, w += tb) {
            noc_async_read_page(j, sbt, w);
        }
        noc_async_read_barrier();
        cb_push_back(cb_beta, Wt);
    }

    const uint32_t tz = get_tile_size(cb_z);
    const uint32_t tres = DO_RES ? get_tile_size(cb_res) : 0;

    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t page = (first_row + r) * Wt;
        cb_reserve_back(cb_z, Wt);
        uint32_t wz = get_write_ptr(cb_z);
        if constexpr (DO_RES) {
            cb_reserve_back(cb_res, Wt);
            uint32_t wr = get_write_ptr(cb_res);
            for (uint32_t j = 0; j < Wt; ++j, wz += tz, wr += tres) {
                noc_async_read_page(page + j, sz, wz);
                noc_async_read_page(page + j, sres, wr);
            }
            noc_async_read_barrier();
            cb_push_back(cb_z, Wt);
            cb_push_back(cb_res, Wt);
        } else {
            for (uint32_t j = 0; j < Wt; ++j, wz += tz) {
                noc_async_read_page(page + j, sz, wz);
            }
            noc_async_read_barrier();
            cb_push_back(cb_z, Wt);
        }
    }
}
