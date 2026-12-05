// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Post-SDPA Head-Merge + Sigmoid-Gate backward compute.
// Computes per tile in fp32 DEST (UnpackToDestFp32 on fp32 inputs):
//   DO_SIGMOID=1: s = sigmoid(g); do = d * s; dg = d * o * (s - s * s)
//   DO_SIGMOID=0: do = d * g; dg = d * o
// Packs do in o.dtype (fp32 or bf16) and dg in g.dtype (bf16 or fp32).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t DO_SIGMOID = get_compile_time_arg_val(0);
    constexpr uint32_t cb_d = 0, cb_o = 1, cb_g = 2, cb_do = 16, cb_dg = 17;

    binary_op_init_common(cb_d, cb_g, cb_do);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        cb_wait_front(cb_d, 1);
        cb_wait_front(cb_o, 1);
        cb_wait_front(cb_g, 1);
        cb_reserve_back(cb_do, 1);
        cb_reserve_back(cb_dg, 1);

        tile_regs_acquire();
        reconfig_data_format_srca(cb_d);
        copy_tile_to_dst_init_short(cb_d);
        copy_tile(cb_d, 0, 0);
        reconfig_data_format_srca(cb_g);
        copy_tile_to_dst_init_short(cb_g);
        copy_tile(cb_g, 0, 1);
        reconfig_data_format_srca(cb_o);
        copy_tile_to_dst_init_short(cb_o);
        copy_tile(cb_o, 0, 2);

        if constexpr (DO_SIGMOID) {
            sigmoid_tile_init();
            sigmoid_tile(1);            // dst[1] = s = sigmoid(g)
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 3);   // dst[3] = d * s = do
            mul_binary_tile(2, 0, 2);   // dst[2] = o * d
            mul_binary_tile(1, 1, 0);   // dst[0] = s * s
            sub_binary_tile_init();
            sub_binary_tile(1, 0, 1);   // dst[1] = s * (1 - s)
            mul_binary_tile_init();
            mul_binary_tile(2, 1, 2);   // dst[2] = o * d * s * (1 - s) = dg
        } else {
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 3);   // dst[3] = d * g = do
            mul_binary_tile(0, 2, 2);   // dst[2] = d * o = dg
        }

        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_do);
        pack_tile(3, cb_do);
        pack_reconfig_data_format(cb_dg);
        pack_tile(2, cb_dg);
        tile_regs_release();

        cb_pop_front(cb_d, 1);
        cb_pop_front(cb_o, 1);
        cb_pop_front(cb_g, 1);
        cb_push_back(cb_do, 1);
        cb_push_back(cb_dg, 1);
    }
}
