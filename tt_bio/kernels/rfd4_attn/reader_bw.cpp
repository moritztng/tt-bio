// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_attn backward reader (tt_bio/rfd4/attn_fused.py):
// Streams Q, K, dO, V directly from [B, N, H*D] (or [B, H, N, D]) and bias row-by-row from [B, H, N, N].
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Dt = get_compile_time_arg_val(2);
    constexpr uint32_t layout_bnhd = get_compile_time_arg_val(3);

    constexpr auto q_args = TensorAccessorArgs<4>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto do_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto bias_args = TensorAccessorArgs<do_args.next_compile_time_args_offset()>();

    const auto q_acc = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0));
    const auto k_acc = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1));
    const auto v_acc = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2));
    const auto do_acc = TensorAccessor(do_args, get_common_arg_val<uint32_t>(3));
    const auto bias_acc = TensorAccessor(bias_args, get_common_arg_val<uint32_t>(4));

    const uint32_t u_start = get_arg_val<uint32_t>(0);
    const uint32_t u_count = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_q = tt::CBIndex::c_0;
    constexpr uint32_t cb_k = tt::CBIndex::c_1;
    constexpr uint32_t cb_v = tt::CBIndex::c_2;
    constexpr uint32_t cb_do = tt::CBIndex::c_3;
    constexpr uint32_t cb_bias = tt::CBIndex::c_4;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_5;

    const uint32_t tb_q = get_tile_size(cb_q);
    const uint32_t tb_k = get_tile_size(cb_k);
    const uint32_t tb_v = get_tile_size(cb_v);
    const uint32_t tb_do = get_tile_size(cb_do);
    const uint32_t tb_bias = get_tile_size(cb_bias);

    constexpr uint32_t hd_tiles = H * Dt;
    constexpr uint32_t col_tiles = Nt * Dt;

    generate_reduce_scaler(cb_scaler, 0x3f803f80u);

    for (uint32_t u = u_start; u < u_start + u_count; ++u) {
        const uint32_t h = u % H;
        const uint32_t b = u / H;

        // 1. Land Q and K first so compute can start Q @ K^T immediately.
        cb_reserve_back(cb_q, col_tiles);
        cb_reserve_back(cb_k, col_tiles);
        uint32_t wq = get_write_ptr(cb_q);
        uint32_t wk = get_write_ptr(cb_k);
        if constexpr (layout_bnhd) {
            const uint32_t b_row_base = b * Nt;
            const uint32_t h_col = h * Dt;
            for (uint32_t r = 0; r < Nt; ++r) {
                const uint32_t row_off = (b_row_base + r) * hd_tiles + h_col;
                for (uint32_t d = 0; d < Dt; ++d, wq += tb_q, wk += tb_k) {
                    noc_async_read_page(row_off + d, q_acc, wq);
                    noc_async_read_page(row_off + d, k_acc, wk);
                }
            }
        } else {
            const uint32_t base = u * col_tiles;
            for (uint32_t i = 0; i < col_tiles; ++i, wq += tb_q, wk += tb_k) {
                noc_async_read_page(base + i, q_acc, wq);
                noc_async_read_page(base + i, k_acc, wk);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_q, col_tiles);
        cb_push_back(cb_k, col_tiles);

        // 2. Stream bias row-by-row while compute executes Q @ K^T and softmax.
        const uint32_t bias_base = u * Nt * Nt;
        for (uint32_t r = 0; r < Nt; ++r) {
            cb_reserve_back(cb_bias, Nt);
            uint32_t wb = get_write_ptr(cb_bias);
            const uint32_t row_off = bias_base + r * Nt;
            for (uint32_t j = 0; j < Nt; ++j, wb += tb_bias) {
                noc_async_read_page(row_off + j, bias_acc, wb);
            }
            noc_async_read_barrier();
            cb_push_back(cb_bias, Nt);
        }

        // 3. Land dO and V for dV = P^T @ dO and dP = dO @ V^T.
        cb_reserve_back(cb_do, col_tiles);
        cb_reserve_back(cb_v, col_tiles);
        uint32_t wdo = get_write_ptr(cb_do);
        uint32_t wv = get_write_ptr(cb_v);
        if constexpr (layout_bnhd) {
            const uint32_t b_row_base = b * Nt;
            const uint32_t h_col = h * Dt;
            for (uint32_t r = 0; r < Nt; ++r) {
                const uint32_t row_off = (b_row_base + r) * hd_tiles + h_col;
                for (uint32_t d = 0; d < Dt; ++d, wdo += tb_do, wv += tb_v) {
                    noc_async_read_page(row_off + d, do_acc, wdo);
                    noc_async_read_page(row_off + d, v_acc, wv);
                }
            }
        } else {
            const uint32_t base = u * col_tiles;
            for (uint32_t i = 0; i < col_tiles; ++i, wdo += tb_do, wv += tb_v) {
                noc_async_read_page(base + i, do_acc, wdo);
                noc_async_read_page(base + i, v_acc, wv);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_do, col_tiles);
        cb_push_back(cb_v, col_tiles);
    }
}
