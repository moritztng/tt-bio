// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication gated channel-move compute:
// out = transpose_wh(p * sigmoid(g)), bit-exact with ttnn.multiply_(p, g, [SIGMOID]) + permute.
// Hoisted init calls outside the per-tile loop (all CBs uniform bfloat16), GRAN=4 tiles/acquire.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_wh.h"

void kernel_main() {
    constexpr uint32_t p_cb = get_compile_time_arg_val(0);      // c_0
    constexpr uint32_t g_cb = get_compile_time_arg_val(1);      // c_1
    constexpr uint32_t sig_cb = get_compile_time_arg_val(2);    // c_2
    constexpr uint32_t out_cb = get_compile_time_arg_val(3);    // c_16
    constexpr uint32_t GRAN = get_compile_time_arg_val(4);      // 4
    constexpr uint32_t has_mask = get_compile_time_arg_val(5);  // 0 or 1
    constexpr uint32_t mask_cb = get_compile_time_arg_val(6);   // c_3

    const uint32_t num_tiles = get_arg_val<uint32_t>(0);

    binary_op_init_common(p_cb, sig_cb, out_cb);

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;

        cb_wait_front(g_cb, n);
        cb_reserve_back(sig_cb, n);
        tile_regs_acquire();
        transpose_wh_init_short(g_cb);
        for (uint32_t j = 0; j < n; ++j) {
            transpose_wh_tile(g_cb, j, j);
        }
        sigmoid_tile_init();
        for (uint32_t j = 0; j < n; ++j) {
            sigmoid_tile(j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile(j, sig_cb);
        }
        tile_regs_release();
        cb_pop_front(g_cb, n);
        cb_push_back(sig_cb, n);

        cb_wait_front(p_cb, n);
        cb_wait_front(sig_cb, n);
        if constexpr (has_mask) {
            cb_wait_front(mask_cb, n);
        }
        cb_reserve_back(out_cb, n);
        tile_regs_acquire();
        transpose_wh_init_short(p_cb);
        for (uint32_t j = 0; j < n; ++j) {
            transpose_wh_tile(p_cb, j, j);
        }
        if constexpr (has_mask) {
            mul_bcast_rows_init_short(sig_cb, mask_cb);
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles_bcast_rows(sig_cb, mask_cb, j, j, n + j);
            }
        } else {
            copy_tile_to_dst_init_short(sig_cb);
            for (uint32_t j = 0; j < n; ++j) {
                copy_tile(sig_cb, j, n + j);
            }
        }
        mul_binary_tile_init();
        for (uint32_t j = 0; j < n; ++j) {
            mul_binary_tile(j, n + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile(j, out_cb);
        }
        tile_regs_release();
        cb_pop_front(p_cb, n);
        cb_pop_front(sig_cb, n);
        if constexpr (has_mask) {
            cb_pop_front(mask_cb, n);
        }
        cb_push_back(out_cb, n);
    }
}
