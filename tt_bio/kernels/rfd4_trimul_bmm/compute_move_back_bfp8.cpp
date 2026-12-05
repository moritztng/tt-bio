// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul BFP8/BF16 inverse channel-move compute (tt_bio/rfd4/trimul_bmm_fused.py).
// Consumes dual-NOC split gathered halves: cb_in0 (c_1, rows 0..15) + cb_in1 (c_2, rows 16..31)
// in GRAN=8 tile batches -> cb_out (c_16, 32 tiles).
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
    constexpr uint32_t cb_in0 = 1;
    constexpr uint32_t cb_in1 = 2;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t cb_stage = 24;
    constexpr uint32_t TILE_H = 32;
    constexpr uint32_t HALF_H = 16;
    constexpr uint32_t GRAN = 8;

    const uint32_t num_groups = get_arg_val<uint32_t>(0);
    if (num_groups == 0) {
        return;
    }

    auto transpose_half = [&](uint32_t cb_in) {
        cb_wait_front(cb_in, HALF_H);
        for (uint32_t i = 0; i < HALF_H; i += GRAN) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < GRAN; ++j) {
                transpose_wh_tile(cb_in, i + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < GRAN; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_in, HALF_H);
    };

#ifdef IN_BFP8
    unary_op_init_common(cb_raw, cb_stage);

    auto run_unpack = [&]() {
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
    };

    auto run_transpose = [&]() {
        reconfig_data_format_srca(cb_in0);
        transpose_wh_init_short(cb_in0);
        PACK((pack_reconfig_data_format(cb_out)));
        cb_reserve_back(cb_out, TILE_H);
        transpose_half(cb_in0);
        transpose_wh_init_short(cb_in1);
        transpose_half(cb_in1);
        cb_push_back(cb_out, TILE_H);
    };

    run_unpack();
    for (uint32_t gi = 1; gi < num_groups; ++gi) {
        run_unpack();
        run_transpose();
    }
    run_transpose();
#else
    unary_op_init_common(cb_in0, cb_out);
    for (uint32_t gi = 0; gi < num_groups; ++gi) {
        cb_reserve_back(cb_out, TILE_H);
        transpose_wh_init_short(cb_in0);
        transpose_half(cb_in0);
        transpose_wh_init_short(cb_in1);
        transpose_half(cb_in1);
        cb_push_back(cb_out, TILE_H);
    }
#endif
}
