// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul BFP8/BF16 inverse channel-move compute (tt_bio/rfd4/trimul_bmm_fused.py).
// Per (b, it, jt, ct) group:
//   Stage 1 (IN_BFP8=1): unpack 32 Bfp8_b tiles from cb_raw (c_0) -> pack 32 Float16_b tiles into cb_stage (c_24).
//   Stage 2: wait 4 gathered Float16_b tiles in cb_in (c_1), transpose_wh -> pack 4 Float16_b tiles into cb_out (c_16).
// Enables downstream move_back directly from BFP8 TriMul bmm outputs without a separate typecast pass.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t cb_raw = 0;
    constexpr uint32_t cb_in = 1;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t cb_stage = 24;
    constexpr uint32_t TILE_H = 32;
    constexpr uint32_t GRAN = 4;

    const uint32_t num_groups = get_arg_val<uint32_t>(0);
    if (num_groups == 0) {
        return;
    }

#ifdef IN_BFP8
    unary_op_init_common(cb_raw, cb_stage);
#else
    unary_op_init_common(cb_in, cb_out);
#endif

    for (uint32_t gi = 0; gi < num_groups; ++gi) {
#ifdef IN_BFP8
        // Stage 1: unpack 32 Bfp8_b tiles -> Float16_b in cb_stage for exact 32-byte L1 row gather.
        reconfig_data_format_srca(cb_raw);
        copy_tile_to_dst_init_short(cb_raw);
        PACK((pack_reconfig_data_format(cb_stage)));
        cb_wait_front(cb_raw, TILE_H);
        cb_reserve_back(cb_stage, TILE_H);
        for (uint32_t i = 0; i < TILE_H; i += GRAN) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < GRAN; ++j) {
                copy_tile(cb_raw, i + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < GRAN; ++j) {
                pack_tile(j, cb_stage);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_raw, TILE_H);
        cb_push_back(cb_stage, TILE_H);

        reconfig_data_format_srca(cb_in);
        PACK((pack_reconfig_data_format(cb_out)));
#endif
        // Stage 2: transpose_wh 32 gathered BF16 tiles in chunks of 4 -> cb_out.
        transpose_wh_init_short(cb_in);
        for (uint32_t i = 0; i < TILE_H; i += GRAN) {
            cb_wait_front(cb_in, GRAN);
            cb_reserve_back(cb_out, GRAN);
            tile_regs_acquire();
            for (uint32_t j = 0; j < GRAN; ++j) {
                transpose_wh_tile(cb_in, j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < GRAN; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
            cb_pop_front(cb_in, GRAN);
            cb_push_back(cb_out, GRAN);
        }
    }
}
