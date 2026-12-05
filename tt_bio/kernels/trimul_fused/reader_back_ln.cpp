// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication fused move_back + out_norm (LayerNorm) reader (P=2, R=16 rows/unit).
// Dual-NOC split pipeline with 2-slot overlapped DRAM prefetch:
//   - BRISC reads x [B, C, N, N] half-tiles via NOC0-READ into double-buffered cb_stage (jt-fastest).
//   - When STAGE_SLOTS == 2, issues DRAM reads for unit ui+1 on NOC0-READ concurrently with
//     non-posted NOC0-WRITE L1 gather of even rows of unit ui into cb_in0 (full-duplex NOC0).
//   - NCRISC concurrently gathers odd rows into cb_in1 and drains cb_out to DRAM via NOC1.
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t gamma_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t beta_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    if (num_units == 0) {
        return;
    }

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Ct = get_compile_time_arg_val(2);
    constexpr uint32_t SCALER = get_compile_time_arg_val(3);
    constexpr uint32_t EPS = get_compile_time_arg_val(4);
    constexpr uint32_t BRISC_ROWS = get_compile_time_arg_val(5);
    constexpr uint32_t STAGE_SLOTS = get_compile_time_arg_val(6);

    constexpr uint32_t TILE_BYTES = 2048;
    constexpr uint32_t HALF_BYTES = 1024;
    constexpr uint32_t FACE_BYTES = 512;
    constexpr uint32_t FACE_ROW_BYTES = 32;
    constexpr uint32_t C = Ct * 32;
    constexpr uint32_t NtNt = Nt * Nt;
    constexpr uint32_t BNtNt = B * NtNt;

    constexpr uint32_t cb_in0 = 0, cb_gamma = 2, cb_beta = 3, cb_scaler = 4, cb_eps = 5, cb_stage = 24;

    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const auto sx = TensorAccessor(x_args, x_addr);

    // Issue gamma/beta DRAM reads first, overlapping with scaler + eps L1 fill.
    const auto sg = TensorAccessor(g_args, gamma_addr);
    const auto sb = TensorAccessor(b_args, beta_addr);
    cb_reserve_back(cb_gamma, Ct);
    cb_reserve_back(cb_beta, Ct);
    uint32_t wg = get_write_ptr(cb_gamma);
    uint32_t wb = get_write_ptr(cb_beta);
    for (uint32_t t = 0; t < Ct; ++t) {
        noc_async_read_page(t, sg, wg);
        noc_async_read_page(t, sb, wb);
        wg += TILE_BYTES;
        wb += TILE_BYTES;
    }

    generate_reduce_scaler(cb_scaler, SCALER);
    {
        cb_reserve_back(cb_eps, 1);
        volatile tt_l1_ptr uint32_t* p =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t i = 0; i < 1024; ++i) {
            p[i] = EPS;
        }
        cb_push_back(cb_eps, 1);
    }
    noc_async_read_barrier();
    cb_push_back(cb_gamma, Ct);
    cb_push_back(cb_beta, Ct);

    auto start_read = [&](uint32_t u, uint32_t stage_ptr) {
        const uint32_t part = (u >= BNtNt) ? 1u : 0u;
        const uint32_t blk = u - part * BNtNt;
        const uint32_t b = blk / NtNt;
        const uint32_t rem = blk - b * NtNt;
        const uint32_t it = rem / Nt;
        const uint32_t jt = rem - it * Nt;
        const uint32_t off = part * HALF_BYTES;
        uint32_t page = (b * C) * NtNt + it * Nt + jt;
        uint32_t dst = stage_ptr;
        for (uint32_t c = 0; c < C; ++c) {
            noc_async_read(sx.get_noc_addr(page, off), dst, HALF_BYTES);
            page += NtNt;
            dst += HALF_BYTES;
        }
    };

    auto gather_even = [&](uint32_t stage_ptr) {
        if constexpr (BRISC_ROWS > 0) {
            for (uint32_t il = 0; il < 16; il += 2) {
                cb_reserve_back(cb_in0, Ct);
                uint32_t d_tile = get_write_ptr(cb_in0);
                noc_async_write_one_packet_set_state<false>(get_noc_addr(d_tile), FACE_ROW_BYTES);
                for (uint32_t ct = 0; ct < Ct; ++ct) {
                    uint32_t s0 = stage_ptr + ct * 32 * HALF_BYTES + il * FACE_ROW_BYTES;
                    uint32_t s1 = s0 + FACE_BYTES;
                    uint32_t d0 = d_tile;
                    uint32_t d1 = d_tile + FACE_BYTES;
                    for (uint32_t cl = 0; cl < 16; ++cl) {
                        noc_async_write_one_packet_with_state<false>(s0, d0);
                        noc_async_write_one_packet_with_state<false>(s1, d1);
                        s0 += HALF_BYTES;
                        s1 += HALF_BYTES;
                        d0 += FACE_ROW_BYTES;
                        d1 += FACE_ROW_BYTES;
                    }
                    d0 = d_tile + 2 * FACE_BYTES;
                    d1 = d_tile + 3 * FACE_BYTES;
                    for (uint32_t cl = 16; cl < 32; ++cl) {
                        noc_async_write_one_packet_with_state<false>(s0, d0);
                        noc_async_write_one_packet_with_state<false>(s1, d1);
                        s0 += HALF_BYTES;
                        s1 += HALF_BYTES;
                        d0 += FACE_ROW_BYTES;
                        d1 += FACE_ROW_BYTES;
                    }
                    d_tile += TILE_BYTES;
                }
                noc_async_write_barrier();
                cb_push_back(cb_in0, Ct);
            }
        }
    };

    if constexpr (STAGE_SLOTS >= 2) {
        cb_reserve_back(cb_stage, 1);
        uint32_t cur_stage = get_write_ptr(cb_stage);
        start_read(first_unit, cur_stage);
        noc_async_read_barrier();
        cb_push_back(cb_stage, 1);

        for (uint32_t ui = 0; ui < num_units; ++ui) {
            uint32_t next_stage = 0;
            if (ui + 1 < num_units) {
                cb_reserve_back(cb_stage, 1);
                next_stage = get_write_ptr(cb_stage);
                start_read(first_unit + ui + 1, next_stage);
            }
            gather_even(cur_stage);
            if (ui + 1 < num_units) {
                noc_async_read_barrier();
                cb_push_back(cb_stage, 1);
                cur_stage = next_stage;
            }
        }
    } else {
        for (uint32_t ui = 0; ui < num_units; ++ui) {
            cb_reserve_back(cb_stage, 1);
            const uint32_t cur_stage = get_write_ptr(cb_stage);
            start_read(first_unit + ui, cur_stage);
            noc_async_read_barrier();
            cb_push_back(cb_stage, 1);
            gather_even(cur_stage);
        }
    }
}
