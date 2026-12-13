// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Post-SDPA Head-Merge + Sigmoid-Gate backward compute (v2).
// Optimizations:
//   - Single-pass fused 23-bit minimax-exp+NR SFPU computes BOTH do and dg in 1 pass
//     (eliminates slow stock sigmoid_tile + 5 separate binary SFPU passes + 4 SFPU re-inits!)
//   - Hoisted format reconfigs when inputs/outputs share dtypes
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "rope_qkv_sfpu.hpp"

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t DO_SIGMOID = get_compile_time_arg_val(0);
    constexpr uint32_t ALL_SAME_IN = get_compile_time_arg_val(1);
    constexpr uint32_t SAME_OUT = get_compile_time_arg_val(2);
    constexpr uint32_t DO_BF16 = get_compile_time_arg_val(3);
    constexpr uint32_t DG_BF16 = get_compile_time_arg_val(4);
    constexpr uint32_t cb_d = 0, cb_o = 1, cb_g = 2, cb_do = 16, cb_dg = 17;

    binary_op_init_common(cb_d, cb_g, cb_do);
    if constexpr (DO_SIGMOID) {
        rqkv_sig_init();
    }
    if constexpr (ALL_SAME_IN) {
        reconfig_data_format_srca(cb_d);
        copy_tile_to_dst_init_short(cb_d);
    }
    if constexpr (SAME_OUT) {
        pack_reconfig_data_format(cb_do);
    }

    for (uint32_t i = 0; i < num_tiles; ++i) {
        cb_wait_front(cb_d, 1);
        cb_wait_front(cb_o, 1);
        cb_wait_front(cb_g, 1);
        cb_reserve_back(cb_do, 1);
        cb_reserve_back(cb_dg, 1);

        tile_regs_acquire();
        if constexpr (ALL_SAME_IN) {
            copy_tile(cb_d, 0, 0);
            copy_tile(cb_o, 0, 1);
            copy_tile(cb_g, 0, 2);
        } else {
            reconfig_data_format_srca(cb_d);
            copy_tile_to_dst_init_short(cb_d);
            copy_tile(cb_d, 0, 0);
            reconfig_data_format_srca(cb_o);
            copy_tile_to_dst_init_short(cb_o);
            copy_tile(cb_o, 0, 1);
            reconfig_data_format_srca(cb_g);
            copy_tile_to_dst_init_short(cb_g);
            copy_tile(cb_g, 0, 2);
        }

        if constexpr (DO_SIGMOID) {
            rqkv_mg_bw_sig_tile<DO_BF16 != 0, DG_BF16 != 0>(0);
        } else {
            rqkv_mg_bw_nosig_tile<DO_BF16 != 0, DG_BF16 != 0>(0);
        }

        tile_regs_commit();
        tile_regs_wait();
        if constexpr (!SAME_OUT) {
            pack_reconfig_data_format(cb_do);
        }
        pack_tile(1, cb_do);
        if constexpr (!SAME_OUT) {
            pack_reconfig_data_format(cb_dg);
        }
        pack_tile(2, cb_dg);
        tile_regs_release();

        cb_pop_front(cb_d, 1);
        cb_pop_front(cb_o, 1);
        cb_pop_front(cb_g, 1);
        cb_push_back(cb_do, 1);
        cb_push_back(cb_dg, 1);
    }
}
