// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_attn backward writer (tt_bio/rfd4/attn_fused.py):
// Drains dV, row-streamed d_bias, dQ, dK in compute production order into [B, N, H*D] (or [B, H, N, D]) & [B, H, N, N].
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Dt = get_compile_time_arg_val(2);
    constexpr uint32_t layout_bnhd = get_compile_time_arg_val(3);

    constexpr auto dq_args = TensorAccessorArgs<4>();
    constexpr auto dk_args = TensorAccessorArgs<dq_args.next_compile_time_args_offset()>();
    constexpr auto dv_args = TensorAccessorArgs<dk_args.next_compile_time_args_offset()>();
    constexpr auto dbias_args = TensorAccessorArgs<dv_args.next_compile_time_args_offset()>();

    const auto dq_acc = TensorAccessor(dq_args, get_common_arg_val<uint32_t>(0));
    const auto dk_acc = TensorAccessor(dk_args, get_common_arg_val<uint32_t>(1));
    const auto dv_acc = TensorAccessor(dv_args, get_common_arg_val<uint32_t>(2));
    const auto dbias_acc = TensorAccessor(dbias_args, get_common_arg_val<uint32_t>(3));

    const uint32_t u_start = get_arg_val<uint32_t>(0);
    const uint32_t u_count = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_out_qkv = tt::CBIndex::c_16;
    constexpr uint32_t cb_dbias = tt::CBIndex::c_17;

    const uint32_t tb_qkv = get_tile_size(cb_out_qkv);
    const uint32_t tb_dbias = get_tile_size(cb_dbias);

    constexpr uint32_t hd_tiles = H * Dt;
    constexpr uint32_t col_tiles = Nt * Dt;

    auto write_qkv = [&](const auto& acc, uint32_t b, uint32_t h, uint32_t u) {
        cb_wait_front(cb_out_qkv, col_tiles);
        uint32_t ptr = get_read_ptr(cb_out_qkv);
        if constexpr (layout_bnhd) {
            const uint32_t b_row_base = b * Nt;
            const uint32_t h_col = h * Dt;
            for (uint32_t r = 0; r < Nt; ++r) {
                const uint32_t row_off = (b_row_base + r) * hd_tiles + h_col;
                for (uint32_t d = 0; d < Dt; ++d, ptr += tb_qkv) {
                    noc_async_write_page(row_off + d, acc, ptr);
                }
            }
        } else {
            const uint32_t base = u * col_tiles;
            for (uint32_t i = 0; i < col_tiles; ++i, ptr += tb_qkv) {
                noc_async_write_page(base + i, acc, ptr);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out_qkv, col_tiles);
    };

    for (uint32_t u = u_start; u < u_start + u_count; ++u) {
        const uint32_t h = u % H;
        const uint32_t b = u / H;

        // 1. dV
        write_qkv(dv_acc, b, h, u);

        // 2. Row-streamed d_bias
        const uint32_t bias_base = u * Nt * Nt;
        for (uint32_t r = 0; r < Nt; ++r) {
            cb_wait_front(cb_dbias, Nt);
            uint32_t ptr = get_read_ptr(cb_dbias);
            const uint32_t row_off = bias_base + r * Nt;
            for (uint32_t j = 0; j < Nt; ++j, ptr += tb_dbias) {
                noc_async_write_page(row_off + j, dbias_acc, ptr);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_dbias, Nt);
        }

        // 3. dQ
        write_qkv(dq_acc, b, h, u);

        // 4. dK
        write_qkv(dk_acc, b, h, u);
    }
}
