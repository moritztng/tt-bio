// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication gated channel-move BACKWARD compute:
//   da' = transpose_wh(gathered da tile) * [mask]
//   s   = sigmoid(g)
//   dp  = da' * s
//   dg  = p * da' * s * (1 - s)
// Runs completely in-DST in exact fp32 (fp32_dest_acc_en=True, dst_full_sync_en=False) for both
// bf16 and fp32 da: eliminates all 3 intermediate L1 CBs (t0/t1/t2) to avoid L1 SRAM bank
// contention with NOC0/NOC1 and yields higher fp32 parity than bf16 intermediate spills.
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
    constexpr uint32_t CB_GRAN = 8;
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);

    if constexpr (has_mask) {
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

        for (uint32_t j = 0; j < n; ++j) {
            tile_regs_acquire();
            if constexpr (da_is_fp32) {
                reconfig_data_format_srca(p_cb, da_cb);
            }
            transpose_wh_init_short(da_cb);
            transpose_wh_tile(da_cb, j, 0);
            if constexpr (da_is_fp32) {
                reconfig_data_format_srca(da_cb, g_cb);
            }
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

        cb_pop_front(da_cb, n);
        cb_pop_front(p_cb, n);
        cb_pop_front(g_cb, n);
        if constexpr (has_mask) {
            cb_pop_front(mask_cb, n);
        }
        cb_push_back(dp_cb, n);
        cb_push_back(dg_cb, n);
    }
    if constexpr (has_mask) {
        cb_pop_front(ones_cb, 1);
    }
}
