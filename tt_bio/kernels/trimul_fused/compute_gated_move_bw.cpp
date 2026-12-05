// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication gated channel-move BACKWARD compute:
//   da' = transpose_wh(gathered da tile) * [mask]
//   s   = sigmoid(g)
//   dp  = da' * s
//   dg  = dp * p * (1 - s)
// For bf16 da, runs 8 tiles/acquire on the FPU matrix engine (only sigmoid uses SFPU; eliminates
// all 6 slow SFPU binary ops per tile). For fp32 da, keeps fp32 DST accumulation (1 tile/acquire).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_wh.h"

void kernel_main() {
    constexpr uint32_t da_cb = get_compile_time_arg_val(0);
    constexpr uint32_t p_cb = get_compile_time_arg_val(1);
    constexpr uint32_t g_cb = get_compile_time_arg_val(2);
    constexpr uint32_t dp_cb = get_compile_time_arg_val(3);
    constexpr uint32_t dg_cb = get_compile_time_arg_val(4);
    constexpr uint32_t da_is_fp32 = get_compile_time_arg_val(5);
    constexpr uint32_t has_mask = get_compile_time_arg_val(6);
    constexpr uint32_t mask_cb = get_compile_time_arg_val(7);
    constexpr uint32_t ones_cb = get_compile_time_arg_val(8);
    constexpr uint32_t t0_cb = get_compile_time_arg_val(9);
    constexpr uint32_t t1_cb = get_compile_time_arg_val(10);
    constexpr uint32_t t2_cb = get_compile_time_arg_val(11);
    constexpr uint32_t CB_GRAN = 8;
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);

    if constexpr (!da_is_fp32) {
        binary_op_init_common(p_cb, g_cb, dp_cb);
        cb_wait_front(ones_cb, 1);
    } else if constexpr (has_mask) {
        binary_op_init_common(p_cb, g_cb, dp_cb);
        cb_wait_front(ones_cb, 1);
    } else {
        transpose_wh_init(da_cb, dp_cb);
    }

    for (uint32_t i = 0; i < num_tiles; i += CB_GRAN) {
        const uint32_t n = (num_tiles - i < CB_GRAN) ? (num_tiles - i) : CB_GRAN;
        cb_wait_front(da_cb, n);
        cb_wait_front(p_cb, n);
        cb_wait_front(g_cb, n);
        if constexpr (has_mask) {
            cb_wait_front(mask_cb, n);
        }
        cb_reserve_back(dp_cb, n);
        cb_reserve_back(dg_cb, n);

        if constexpr (da_is_fp32) {
            for (uint32_t j = 0; j < n; ++j) {
                tile_regs_acquire();
                reconfig_data_format_srca(p_cb, da_cb);
                transpose_wh_init_short(da_cb);
                transpose_wh_tile(da_cb, j, 0);
                reconfig_data_format_srca(da_cb, g_cb);
                if constexpr (has_mask) {
                    mul_bcast_cols_init_short(ones_cb, mask_cb);
                    mul_tiles_bcast_cols(ones_cb, mask_cb, 0, j, 3);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 3, 0);
                }
                copy_tile_to_dst_init_short(g_cb);
                copy_tile(g_cb, j, 1);
                copy_tile_to_dst_init_short(p_cb);
                copy_tile(p_cb, j, 2);
                sigmoid_tile_init();
                sigmoid_tile(1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 3);  // dp = da' * s
                mul_binary_tile(2, 0, 2);  // p * da'
                mul_binary_tile(1, 1, 0);  // s * s
                sub_binary_tile_init();
                sub_binary_tile(1, 0, 1);  // s * (1 - s)
                mul_binary_tile_init();
                mul_binary_tile(2, 1, 2);  // dg = p * da' * s * (1 - s)
                tile_regs_commit();

                tile_regs_wait();
                pack_tile(3, dp_cb);
                pack_tile(2, dg_cb);
                tile_regs_release();
            }
        } else {
            // 8 tiles/acquire in fp32 DST (dst_full_sync_en=True: exact fp32 sigmoid + FPU ops).
            // 1. t0_cb = transpose_wh(da) [* mask]
            if constexpr (has_mask) {
                cb_reserve_back(t1_cb, n);
                tile_regs_acquire();
                transpose_wh_init_short(da_cb);
                for (uint32_t k = 0; k < n; ++k) transpose_wh_tile(da_cb, k, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < n; ++k) pack_tile(k, t1_cb);
                tile_regs_release();
                cb_push_back(t1_cb, n);

                cb_wait_front(t1_cb, n);
                cb_reserve_back(t0_cb, n);
                tile_regs_acquire();
                mul_bcast_cols_init_short(t1_cb, mask_cb);
                for (uint32_t k = 0; k < n; ++k) mul_tiles_bcast_cols(t1_cb, mask_cb, k, k, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < n; ++k) pack_tile(k, t0_cb);
                tile_regs_release();
                cb_pop_front(t1_cb, n);
                cb_push_back(t0_cb, n);
            } else {
                cb_reserve_back(t0_cb, n);
                tile_regs_acquire();
                transpose_wh_init_short(da_cb);
                for (uint32_t k = 0; k < n; ++k) transpose_wh_tile(da_cb, k, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < n; ++k) pack_tile(k, t0_cb);
                tile_regs_release();
                cb_push_back(t0_cb, n);
            }

            // 2. t1_cb = s = sigmoid(g) in fp32 DST
            cb_reserve_back(t1_cb, n);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(g_cb);
            for (uint32_t k = 0; k < n; ++k) copy_tile(g_cb, k, k);
            sigmoid_tile_init();
            for (uint32_t k = 0; k < n; ++k) sigmoid_tile(k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k, t1_cb);
            tile_regs_release();
            cb_push_back(t1_cb, n);

            // 3. dp = da' * s -> pack to BOTH dp_cb and t2_cb
            cb_wait_front(t0_cb, n);
            cb_wait_front(t1_cb, n);
            cb_reserve_back(t2_cb, n);
            tile_regs_acquire();
            mul_tiles_init(t0_cb, t1_cb);
            for (uint32_t k = 0; k < n; ++k) mul_tiles(t0_cb, t1_cb, k, k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k, dp_cb);
            for (uint32_t k = 0; k < n; ++k) pack_tile(k, t2_cb);
            tile_regs_release();
            cb_pop_front(t0_cb, n);
            cb_push_back(t2_cb, n);

            // 4. t0_cb = 1 - s
            cb_reserve_back(t0_cb, n);
            tile_regs_acquire();
            sub_tiles_init(ones_cb, t1_cb);
            for (uint32_t k = 0; k < n; ++k) sub_tiles(ones_cb, t1_cb, 0, k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k, t0_cb);
            tile_regs_release();
            cb_pop_front(t1_cb, n);
            cb_push_back(t0_cb, n);

            // 5. t1_cb = p * (1 - s)
            cb_wait_front(t0_cb, n);
            cb_reserve_back(t1_cb, n);
            tile_regs_acquire();
            mul_tiles_init(p_cb, t0_cb);
            for (uint32_t k = 0; k < n; ++k) mul_tiles(p_cb, t0_cb, k, k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k, t1_cb);
            tile_regs_release();
            cb_pop_front(t0_cb, n);
            cb_push_back(t1_cb, n);

            // 6. dg_cb = dp * (p * (1 - s))
            cb_wait_front(t2_cb, n);
            cb_wait_front(t1_cb, n);
            tile_regs_acquire();
            mul_tiles_init(t2_cb, t1_cb);
            for (uint32_t k = 0; k < n; ++k) mul_tiles(t2_cb, t1_cb, k, k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k, dg_cb);
            tile_regs_release();
            cb_pop_front(t2_cb, n);
            cb_pop_front(t1_cb, n);
        }

        cb_pop_front(da_cb, n);
        cb_pop_front(p_cb, n);
        cb_pop_front(g_cb, n);
        if constexpr (has_mask) {
            cb_pop_front(mask_cb, n);
        }
        cb_push_back(dp_cb, n);
        cb_push_back(dg_cb, n);
    }
    if constexpr (!da_is_fp32 || has_mask) {
        cb_pop_front(ones_cb, 1);
    }
}
