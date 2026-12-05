// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul BFP8-output channel-move compute (tt_bio/rfd4/trimul_bmm_fused.py).
// Optimizations vs naive 2-stage kernel:
//   1. ZERO cb_sig round-trip: computes transpose_wh(g)->sigmoid in dst[0..3], transpose_wh(p) in
//      dst[4..7], and mul_binary_tile(4+j, j, j) in ONE tile_regs_acquire() (8 BF16 DEST regs).
//   2. Overlapped across-group pipeline (cb_mid depth = 64 = 2 groups, cb_gather depth = 32):
//      Compute produces Stage 1(gi) into cb_mid WHILE writer L1-gathers Stage 1(gi-1) into cb_gather!
//   3. GRAN_PACK = 8 tiles/acquire in Stage 2 (copy_tile BF16 -> Bfp8_b in 4 acquires/group).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t cb_p = 0;
    constexpr uint32_t cb_g = 1;
    constexpr uint32_t cb_gather = 3;
    constexpr uint32_t cb_mid = 16;
    constexpr uint32_t cb_out_bfp8 = 17;
    constexpr uint32_t TILE_H = 32;
    constexpr uint32_t GRAN = 4;
    constexpr uint32_t GRAN_PACK = 8;

    const uint32_t num_groups = get_arg_val<uint32_t>(0);
    if (num_groups == 0) {
        return;
    }

#ifdef PACK_GATED
    unary_op_init_common(cb_g, cb_mid);
#else
    unary_op_init_common(cb_p, cb_mid);
#endif

    auto run_stage1 = [&]() {
        PACK((pack_reconfig_data_format(cb_mid)));
        for (uint32_t i = 0; i < TILE_H; i += GRAN) {
#ifdef PACK_GATED
            cb_wait_front(cb_g, GRAN);
            cb_wait_front(cb_p, GRAN);
            cb_reserve_back(cb_mid, GRAN);
            tile_regs_acquire();
            transpose_wh_init_short(cb_g);
            for (uint32_t j = 0; j < GRAN; ++j) {
                transpose_wh_tile(cb_g, j, j);
            }
            sigmoid_tile_init();
            for (uint32_t j = 0; j < GRAN; ++j) {
                sigmoid_tile(j);
            }
            transpose_wh_init_short(cb_p);
            for (uint32_t j = 0; j < GRAN; ++j) {
                transpose_wh_tile(cb_p, j, GRAN + j);
            }
            mul_binary_tile_init();
            for (uint32_t j = 0; j < GRAN; ++j) {
                mul_binary_tile(GRAN + j, j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < GRAN; ++j) {
                pack_tile(j, cb_mid);
            }
            tile_regs_release();
            cb_pop_front(cb_g, GRAN);
            cb_pop_front(cb_p, GRAN);
            cb_push_back(cb_mid, GRAN);
#else
            cb_wait_front(cb_p, GRAN);
            cb_reserve_back(cb_mid, GRAN);
            tile_regs_acquire();
            transpose_wh_init_short(cb_p);
            for (uint32_t j = 0; j < GRAN; ++j) {
                transpose_wh_tile(cb_p, j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < GRAN; ++j) {
                pack_tile(j, cb_mid);
            }
            tile_regs_release();
            cb_pop_front(cb_p, GRAN);
            cb_push_back(cb_mid, GRAN);
#endif
        }
    };

    auto run_stage2 = [&]() {
        // Repack 32 L1-gathered BF16 channel tiles -> Bfp8_b in cb_out_bfp8 (4x8 chunks).
        copy_tile_to_dst_init_short(cb_gather);
        PACK((pack_reconfig_data_format(cb_out_bfp8)));
        cb_wait_front(cb_gather, TILE_H);
        for (uint32_t i = 0; i < TILE_H; i += GRAN_PACK) {
            cb_reserve_back(cb_out_bfp8, GRAN_PACK);
            tile_regs_acquire();
            for (uint32_t j = 0; j < GRAN_PACK; ++j) {
                copy_tile(cb_gather, i + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < GRAN_PACK; ++j) {
                pack_tile(j, cb_out_bfp8);
            }
            tile_regs_release();
            cb_push_back(cb_out_bfp8, GRAN_PACK);
        }
        cb_pop_front(cb_gather, TILE_H);
    };

    // Prime group 0 Stage 1, then overlap Stage 1(gi) with Writer gather(gi-1) before Stage 2(gi-1).
    run_stage1();
    for (uint32_t gi = 1; gi < num_groups; ++gi) {
        run_stage1();
        run_stage2();
    }
    run_stage2();
}
