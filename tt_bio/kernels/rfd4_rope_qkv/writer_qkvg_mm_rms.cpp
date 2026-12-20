// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Weight-pinned Q/K/V/G fused projection + QK-RMSNorm + Head-Split forward writer.
// Roles 0/1/2 (Q/K/V) write head-split [B, H, N, D]; role 3 (G) writes compact [B, N, C].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);       // 0=Q, 1=K, 2=V, 3=G
    const uint32_t first_row = get_arg_val<uint32_t>(1);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    const uint32_t local_core = get_arg_val<uint32_t>(3);
    if (num_rows == 0) {
        return;
    }

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t LT = get_compile_time_arg_val(1);
    constexpr uint32_t DT = get_compile_time_arg_val(2);
    constexpr uint32_t OUT_CHUNK = get_compile_time_arg_val(3);
    constexpr uint32_t H = Kt / DT;
    constexpr uint32_t LTDT = LT * DT;
    constexpr uint32_t cb_out = 16;

    constexpr auto q_args = TensorAccessorArgs<4>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    const auto sq = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0));
    const auto sk = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1));
    const auto sv = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2));
    const auto sg = TensorAccessor(g_args, get_common_arg_val<uint32_t>(3));

    const uint32_t tb = get_tile_size(cb_out);
    const uint32_t ch_shift = local_core % OUT_CHUNK;

    if (role == 3) {
        // Compact [B, N, C] row-major output for gate G.
        for (uint32_t i = 0; i < num_rows; ++i) {
            const uint32_t row_base = (first_row + i) * Kt;
            for (uint32_t c0 = 0; c0 < Kt; c0 += OUT_CHUNK) {
                cb_wait_front(cb_out, OUT_CHUNK);
                const uint32_t rd_base = get_read_ptr(cb_out);
                for (uint32_t j = 0; j < OUT_CHUNK; ++j) {
                    uint32_t k = j + ch_shift;
                    if (k >= OUT_CHUNK) k -= OUT_CHUNK;
                    noc_async_write_page(row_base + c0 + k, sg, rd_base + k * tb);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, OUT_CHUNK);
            }
        }
        noc_async_write_barrier();
        return;
    }

    uint32_t b = first_row / LT;
    uint32_t lt = first_row - b * LT;
    for (uint32_t i = 0; i < num_rows; ++i) {
        const uint32_t base = (b * H * LT + lt) * DT;
        for (uint32_t c0 = 0; c0 < Kt; c0 += OUT_CHUNK) {
            cb_wait_front(cb_out, OUT_CHUNK);
            const uint32_t rd_base = get_read_ptr(cb_out);
            if (role == 0) {
                for (uint32_t j = 0; j < OUT_CHUNK; ++j) {
                    uint32_t k = j + ch_shift;
                    if (k >= OUT_CHUNK) k -= OUT_CHUNK;
                    const uint32_t c = c0 + k;
                    const uint32_t h = c / DT;
                    const uint32_t s = c - h * DT;
                    noc_async_write_page(base + h * LTDT + s, sq, rd_base + k * tb);
                }
            } else if (role == 1) {
                for (uint32_t j = 0; j < OUT_CHUNK; ++j) {
                    uint32_t k = j + ch_shift;
                    if (k >= OUT_CHUNK) k -= OUT_CHUNK;
                    const uint32_t c = c0 + k;
                    const uint32_t h = c / DT;
                    const uint32_t s = c - h * DT;
                    noc_async_write_page(base + h * LTDT + s, sk, rd_base + k * tb);
                }
            } else {
                for (uint32_t j = 0; j < OUT_CHUNK; ++j) {
                    uint32_t k = j + ch_shift;
                    if (k >= OUT_CHUNK) k -= OUT_CHUNK;
                    const uint32_t c = c0 + k;
                    const uint32_t h = c / DT;
                    const uint32_t s = c - h * DT;
                    noc_async_write_page(base + h * LTDT + s, sv, rd_base + k * tb);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, OUT_CHUNK);
        }
        if (++lt == LT) {
            lt = 0;
            ++b;
        }
    }
    noc_async_write_barrier();
}
