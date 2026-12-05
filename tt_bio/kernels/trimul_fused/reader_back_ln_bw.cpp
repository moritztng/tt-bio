// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication fused (out_norm_bw + move_fwd) reader (P=2, R=16 rows/unit).
// Full-duplex NOC0 pipeline:
//   - When STAGE_SLOTS == 2, prefetches ab [B, C, N, N] of unit u+1 (C/16 half-tiles per row)
//     alongside dy [B, N, N, C] on NOC0-READ while gathering ab of unit u into cb_in via
//     non-posted NOC0-WRITE.
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t gamma_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    if (num_units == 0) {
        return;
    }

    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t SCALER = get_compile_time_arg_val(2);
    constexpr uint32_t EPS = get_compile_time_arg_val(3);
    constexpr uint32_t STAGE_SLOTS = get_compile_time_arg_val(4);

    constexpr uint32_t R = 16;
    constexpr uint32_t TILE_BYTES = 2048;
    constexpr uint32_t HALF_BYTES = 1024;
    constexpr uint32_t FACE_BYTES = 512;
    constexpr uint32_t FACE_ROW_BYTES = 32;
    constexpr uint32_t N = Nt * 32;
    constexpr uint32_t C = Ct * 32;
    constexpr uint32_t NtNt = Nt * Nt;
    constexpr uint32_t C_PER_ROW = C / R;

    constexpr uint32_t cb_in = 0, cb_g = 1, cb_gamma = 2, cb_scaler = 3, cb_eps = 4, cb_stage_x = 24;

    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto gm_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const auto sx = TensorAccessor(x_args, x_addr);
    const auto sg = TensorAccessor(g_args, g_addr);
    const auto sgm = TensorAccessor(gm_args, gamma_addr);

    cb_reserve_back(cb_gamma, Ct);
    uint32_t wgm = get_write_ptr(cb_gamma);
    for (uint32_t t = 0; t < Ct; ++t) {
        noc_async_read_page(t, sgm, wgm);
        wgm += TILE_BYTES;
    }
    generate_reduce_scaler(cb_scaler, SCALER);
    {
        cb_reserve_back(cb_eps, 1);
        volatile tt_l1_ptr uint32_t* pe =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t i = 0; i < 1024; ++i) {
            pe[i] = EPS;
        }
        cb_push_back(cb_eps, 1);
    }
    noc_async_read_barrier();
    cb_push_back(cb_gamma, Ct);

    auto read_x_chunk = [&](uint32_t u, uint32_t stage_ptr, uint32_t c0, uint32_t c1) {
        const uint32_t part = u & 1u;
        const uint32_t blk = u >> 1u;
        const uint32_t b = blk / NtNt;
        const uint32_t rem = blk - b * NtNt;
        const uint32_t it = rem / Nt;
        const uint32_t jt = rem - it * Nt;
        const uint32_t off = part * HALF_BYTES;
        uint32_t page = (b * C + c0) * NtNt + it * Nt + jt;
        uint32_t dst = stage_ptr + c0 * HALF_BYTES;
        for (uint32_t c = c0; c < c1; ++c) {
            noc_async_read(sx.get_noc_addr(page, off), dst, HALF_BYTES);
            page += NtNt;
            dst += HALF_BYTES;
        }
    };

    auto gather_x_row = [&](uint32_t cur_stage, uint32_t il, uint32_t d_tile) {
        noc_async_write_one_packet_set_state<false>(get_noc_addr(d_tile), FACE_ROW_BYTES);
        for (uint32_t ct = 0; ct < Ct; ++ct) {
            uint32_t s0 = cur_stage + ct * 32 * HALF_BYTES + il * FACE_ROW_BYTES;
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
    };

    cb_reserve_back(cb_stage_x, STAGE_SLOTS);
    const uint32_t stage0 = get_write_ptr(cb_stage_x);
    const uint32_t stage_base[2] = {stage0, stage0 + ((STAGE_SLOTS >= 2) ? (C * HALF_BYTES) : 0u)};

    if constexpr (STAGE_SLOTS >= 2) {
        read_x_chunk(first_unit, stage_base[0], 0, C);
        noc_async_read_barrier();
    }

    uint32_t slot = 0;
    for (uint32_t ui = 0; ui < num_units; ++ui) {
        const uint32_t u = first_unit + ui;
        const uint32_t part = u & 1u;
        const uint32_t blk = u >> 1u;
        const uint32_t b = blk / NtNt;
        const uint32_t rem = blk - b * NtNt;
        const uint32_t it = rem / Nt;
        const uint32_t jt = rem - it * Nt;
        const uint32_t i_base = b * N + it * 32 + part * R;

        const uint32_t cur_stage = stage_base[slot];
        const uint32_t nxt_stage = stage_base[slot ^ 1u];
        const bool has_next = (STAGE_SLOTS >= 2) && (ui + 1 < num_units);

        if constexpr (STAGE_SLOTS < 2) {
            read_x_chunk(u, cur_stage, 0, C);
            noc_async_read_barrier();
        }

        for (uint32_t il = 0; il < R; ++il) {
            cb_reserve_back(cb_g, Ct);
            cb_reserve_back(cb_in, Ct);
            uint32_t wg = get_write_ptr(cb_g);
            const uint32_t g_page = ((i_base + il) * Nt + jt) * Ct;
            for (uint32_t t = 0; t < Ct; ++t) {
                noc_async_read_page(g_page + t, sg, wg);
                wg += TILE_BYTES;
            }
            if (has_next) {
                read_x_chunk(u + 1, nxt_stage, il * C_PER_ROW, (il + 1) * C_PER_ROW);
            }
            gather_x_row(cur_stage, il, get_write_ptr(cb_in));
            noc_async_write_barrier();
            noc_async_read_barrier();
            cb_push_back(cb_g, Ct);
            cb_push_back(cb_in, Ct);
        }
        if constexpr (STAGE_SLOTS >= 2) {
            slot ^= 1u;
        }
    }
}
