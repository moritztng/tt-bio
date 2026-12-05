// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_attn backward writer (tt_bio/rfd4/attn_fused.py):
// Drains dV (p=0), row-streamed d_bias (Qt rows), dQ_chunk (Qt rows), dK (p=0) into DRAM
// using bank-staggered writes and noc_async_writes_flushed() to avoid per-row write stalls.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Dt = get_compile_time_arg_val(2);
    constexpr uint32_t Qt = get_compile_time_arg_val(3);
    constexpr uint32_t P_WAYS = get_compile_time_arg_val(4);
    constexpr uint32_t layout_bnhd = get_compile_time_arg_val(5);

    constexpr auto dq_args = TensorAccessorArgs<6>();
    constexpr auto dk_args = TensorAccessorArgs<dq_args.next_compile_time_args_offset()>();
    constexpr auto dv_args = TensorAccessorArgs<dk_args.next_compile_time_args_offset()>();
    constexpr auto dbias_args = TensorAccessorArgs<dv_args.next_compile_time_args_offset()>();

    const auto dq_acc = TensorAccessor(dq_args, get_common_arg_val<uint32_t>(0));
    const auto dk_acc = TensorAccessor(dk_args, get_common_arg_val<uint32_t>(1));
    const auto dv_acc = TensorAccessor(dv_args, get_common_arg_val<uint32_t>(2));
    const auto dbias_acc = TensorAccessor(dbias_args, get_common_arg_val<uint32_t>(3));

    const uint32_t u_start = get_arg_val<uint32_t>(0);
    const uint32_t u_count = get_arg_val<uint32_t>(1);
    const uint32_t p_idx = get_arg_val<uint32_t>(2);
    const uint32_t bshift = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_out_qkv = tt::CBIndex::c_16;
    constexpr uint32_t cb_dbias = tt::CBIndex::c_17;

    const uint32_t tb_qkv = get_tile_size(cb_out_qkv);
    const uint32_t tb_dbias = get_tile_size(cb_dbias);

    constexpr uint32_t hd_tiles = H * Dt;
    constexpr uint32_t col_tiles = Nt * Dt;
    constexpr uint32_t qcol_tiles = Qt * Dt;

    auto write_qkv_rows = [&](const auto& acc, uint32_t b, uint32_t h, uint32_t u, uint32_t r0, uint32_t n_rows) {
        const uint32_t n_tiles = n_rows * Dt;
        cb_wait_front(cb_out_qkv, n_tiles);
        uint32_t ptr = get_read_ptr(cb_out_qkv);
        if constexpr (layout_bnhd) {
            const uint32_t b_row_base = b * Nt + r0;
            const uint32_t h_col = h * Dt;
            for (uint32_t r = 0; r < n_rows; ++r) {
                const uint32_t row_off = (b_row_base + r) * hd_tiles + h_col;
                for (uint32_t d = 0; d < Dt; ++d, ptr += tb_qkv) {
                    noc_async_write_page(row_off + d, acc, ptr);
                }
            }
        } else {
            const uint32_t base = u * col_tiles + r0 * Dt;
            for (uint32_t i = 0; i < n_tiles; ++i, ptr += tb_qkv) {
                noc_async_write_page(base + i, acc, ptr);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out_qkv, n_tiles);
    };

    for (uint32_t u = u_start; u < u_start + u_count; ++u) {
        const uint32_t h = u % H;
        const uint32_t b = u / H;
        const uint32_t r0 = p_idx * Qt;

        // 1. dV (leader only when P_WAYS > 1)
        if (p_idx == 0) {
            write_qkv_rows(dv_acc, b, h, u, 0, Nt);
        }

        // 2. Row-streamed d_bias (this core's Qt rows)
        const uint32_t bias_base = (u * Nt + r0) * Nt;
        for (uint32_t r = 0; r < Qt; ++r) {
            cb_wait_front(cb_dbias, Nt);
            const uint32_t ptr = get_read_ptr(cb_dbias);
            const uint32_t row_off = bias_base + r * Nt;
            uint32_t j = bshift;
            for (uint32_t t = 0; t < Nt; ++t) {
                noc_async_write_page(row_off + j, dbias_acc, ptr + j * tb_dbias);
                if (++j == Nt) j = 0;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_dbias, Nt);
        }

        // 3. dQ_chunk (this core's Qt rows)
        write_qkv_rows(dq_acc, b, h, u, r0, Qt);

        // 4. dK (leader only when P_WAYS > 1)
        if (p_idx == 0) {
            write_qkv_rows(dk_acc, b, h, u, 0, Nt);
        }
    }
    noc_async_write_barrier();
}
