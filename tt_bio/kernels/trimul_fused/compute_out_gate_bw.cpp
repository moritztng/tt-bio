// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// TriangleMultiplication fused output-gate BACKWARD compute:
//   s  = sigmoid(g)
//   dp = d * s
//   dg = d * p * (s - s * s)
// All intermediates stay in fp32 DST; CB synchronization batched in 4-tile chunks.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t d_cb = get_compile_time_arg_val(0);
    constexpr uint32_t p_cb = get_compile_time_arg_val(1);
    constexpr uint32_t g_cb = get_compile_time_arg_val(2);
    constexpr uint32_t dp_cb = get_compile_time_arg_val(3);
    constexpr uint32_t dg_cb = get_compile_time_arg_val(4);
    constexpr uint32_t d_is_fp32 = get_compile_time_arg_val(5);
    constexpr uint32_t CB_GRAN = 4;
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);

    init_sfpu(d_cb, dp_cb);
    for (uint32_t i = 0; i < num_tiles; i += CB_GRAN) {
        const uint32_t n = (num_tiles - i < CB_GRAN) ? (num_tiles - i) : CB_GRAN;
        cb_wait_front(d_cb, n);
        cb_wait_front(p_cb, n);
        cb_wait_front(g_cb, n);
        cb_reserve_back(dp_cb, n);
        cb_reserve_back(dg_cb, n);

        for (uint32_t j = 0; j < n; ++j) {
            tile_regs_acquire();
            if constexpr (d_is_fp32) {
                reconfig_data_format_srca(p_cb, d_cb);
            }
            copy_tile_to_dst_init_short(d_cb);
            copy_tile(d_cb, j, 0);
            if constexpr (d_is_fp32) {
                reconfig_data_format_srca(d_cb, g_cb);
            }
            copy_tile_to_dst_init_short(g_cb);
            copy_tile(g_cb, j, 1);
            copy_tile_to_dst_init_short(p_cb);
            copy_tile(p_cb, j, 2);
            sigmoid_tile_init();
            sigmoid_tile(1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 3);  // dp = d * s
            mul_binary_tile(2, 0, 2);  // p * d
            mul_binary_tile(1, 1, 0);  // s * s
            sub_binary_tile_init();
            sub_binary_tile(1, 0, 1);  // s * (1 - s)
            mul_binary_tile_init();
            mul_binary_tile(2, 1, 2);  // dg = p * d * s * (1 - s)
            tile_regs_commit();

            tile_regs_wait();
            pack_tile(3, dp_cb);
            pack_tile(2, dg_cb);
            tile_regs_release();
        }

        cb_pop_front(d_cb, n);
        cb_pop_front(p_cb, n);
        cb_pop_front(g_cb, n);
        cb_push_back(dp_cb, n);
        cb_push_back(dg_cb, n);
    }
}
