// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul fused move_back + LayerNorm reader (tt_bio/rfd4/trimul_bmm_fused.py).
// Reads x [B, C, N, N] (Bfp8_b or Float16_b) one full (b, it, jt) channel pillar (C = Ct * 32 tiles)
// per unit in one DRAM burst, plus broadcasts gamma/beta/scaler/eps once per core.
// When IN_BFP8=1, pushes raw Bfp8_b tiles to cb_raw (c_0) for compute to unpack into cb_stage (c_24, BF16).
// When IN_BFP8=0, pushes BF16 tiles directly into cb_stage (c_24).
//
// Common runtime args: x_addr, gamma_addr, beta_addr.
// Per-core runtime args: first_unit, num_units.
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t gamma_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t beta_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);

    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t SCALER = get_compile_time_arg_val(2);
    constexpr uint32_t EPS = get_compile_time_arg_val(3);

    constexpr uint32_t C_TILES = Ct * 32;
#ifdef IN_BFP8
    constexpr uint32_t cb_dst = 0;   // cb_raw (Bfp8_b)
#else
    constexpr uint32_t cb_dst = 24;  // cb_stage (Float16_b)
#endif
    constexpr uint32_t cb_gamma = 2;
    constexpr uint32_t cb_beta = 3;
    constexpr uint32_t cb_scaler = 4;
    constexpr uint32_t cb_eps = 5;

    constexpr auto x_args = TensorAccessorArgs<4>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const auto sx = TensorAccessor(x_args, x_addr);
    const auto sg = TensorAccessor(g_args, gamma_addr);
    const auto sb = TensorAccessor(b_args, beta_addr);

    const uint32_t tb_x = get_tile_size(cb_dst);
    constexpr uint32_t BF16_TILE_BYTES = 2048;

    generate_reduce_scaler(cb_scaler, SCALER);
    {
        cb_reserve_back(cb_eps, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t i = 0; i < 1024; ++i) {
            p[i] = EPS;
        }
        cb_push_back(cb_eps, 1);
    }
    {
        cb_reserve_back(cb_gamma, Ct);
        cb_reserve_back(cb_beta, Ct);
        uint32_t wg = get_write_ptr(cb_gamma);
        uint32_t wb = get_write_ptr(cb_beta);
        for (uint32_t t = 0; t < Ct; ++t, wg += BF16_TILE_BYTES, wb += BF16_TILE_BYTES) {
            noc_async_read_page(t, sg, wg);
            noc_async_read_page(t, sb, wb);
        }
        noc_async_read_barrier();
        cb_push_back(cb_gamma, Ct);
        cb_push_back(cb_beta, Ct);
    }

    constexpr uint32_t NtNt = Nt * Nt;
    for (uint32_t u = first_unit; u < first_unit + num_units; ++u) {
        const uint32_t b = u / NtNt;
        const uint32_t rem = u - b * NtNt;
        const uint32_t it = rem / Nt;
        const uint32_t jt = rem - it * Nt;

        cb_reserve_back(cb_dst, C_TILES);
        uint32_t dst = get_write_ptr(cb_dst);
        uint32_t page = (b * C_TILES) * NtNt + it * Nt + jt;
        for (uint32_t c = 0; c < C_TILES; ++c, dst += tb_x, page += NtNt) {
            noc_async_read_page(page, sx, dst);
        }
        noc_async_read_barrier();
        cb_push_back(cb_dst, C_TILES);
    }
}
