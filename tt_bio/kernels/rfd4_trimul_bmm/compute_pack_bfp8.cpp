// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul BFP8-output channel-move compute (tt_bio/rfd4/trimul_bmm_fused.py).
// Consumes dual-NOC split gathered halves: cb_gather0 (c_3, GATHER_SPLIT tiles) +
// cb_gather1 (c_4, 32 - GATHER_SPLIT tiles) -> repacks to Bfp8_b in cb_out_bfp8 (c_17).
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
    constexpr uint32_t GATHER_SPLIT = get_compile_time_arg_val(0);
    constexpr uint32_t cb_p = 0;
    constexpr uint32_t cb_g = 1;
#ifdef PACK_MASK
    constexpr uint32_t cb_mask = 2;
#endif
    constexpr uint32_t cb_gather0 = 3;
    constexpr uint32_t cb_gather1 = 4;
    constexpr uint32_t cb_mid = 16;
    constexpr uint32_t cb_out_bfp8 = 17;
    constexpr uint32_t TILE_H = 32;
    constexpr uint32_t SECOND_COUNT = TILE_H - GATHER_SPLIT;
#ifdef PACK_GATED
    constexpr uint32_t GRAN = 4;
#else
    constexpr uint32_t GRAN = 8;
#endif
    constexpr uint32_t GRAN_PACK = 8;

    const uint32_t num_groups = get_arg_val<uint32_t>(0);
    if (num_groups == 0) {
        return;
    }
#if defined(PACK_MASK) && defined(PACK_AB)
    const uint32_t first_group = get_arg_val<uint32_t>(1);
    const uint32_t group_stride = get_arg_val<uint32_t>(2);
    auto group_masked = [&](uint32_t gi) -> bool {
        return (((first_group + gi * group_stride) & 1u) == 0u);
    };
#elif defined(PACK_MASK)
    auto group_masked = [&](uint32_t) -> bool { return true; };
#else
    auto group_masked = [&](uint32_t) -> bool { return false; };
#endif

#ifdef PACK_MASK
    binary_op_init_common(cb_g, cb_mask, cb_mid);
#elif defined(PACK_GATED)
    unary_op_init_common(cb_g, cb_mid);
#else
    unary_op_init_common(cb_p, cb_mid);
#endif

    auto run_stage1 = [&]() {
        PACK((pack_reconfig_data_format(cb_mid)));
#ifdef PACK_GATED
        for (uint32_t i = 0; i < TILE_H; i += GRAN) {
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
        }
#else
        transpose_wh_init_short(cb_p);
        for (uint32_t i = 0; i < TILE_H; i += GRAN) {
            cb_wait_front(cb_p, GRAN);
            cb_reserve_back(cb_mid, GRAN);
            tile_regs_acquire();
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
        }
#endif
    };

    auto repack_part = [&](uint32_t cb_gth, uint32_t count, bool apply_mask) {
        cb_wait_front(cb_gth, count);
#ifdef PACK_MASK
        if (apply_mask) {
            mul_tiles_init(cb_gth, cb_mask);
            for (uint32_t i = 0; i < count; i += GRAN_PACK) {
                cb_reserve_back(cb_out_bfp8, GRAN_PACK);
                tile_regs_acquire();
                for (uint32_t j = 0; j < GRAN_PACK; ++j) {
                    mul_tiles(cb_gth, cb_mask, i + j, 0, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < GRAN_PACK; ++j) {
                    pack_tile(j, cb_out_bfp8);
                }
                tile_regs_release();
                cb_push_back(cb_out_bfp8, GRAN_PACK);
            }
            cb_pop_front(cb_gth, count);
            return;
        }
#else
        (void)apply_mask;
#endif
        copy_tile_to_dst_init_short(cb_gth);
        for (uint32_t i = 0; i < count; i += GRAN_PACK) {
            cb_reserve_back(cb_out_bfp8, GRAN_PACK);
            tile_regs_acquire();
            for (uint32_t j = 0; j < GRAN_PACK; ++j) {
                copy_tile(cb_gth, i + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < GRAN_PACK; ++j) {
                pack_tile(j, cb_out_bfp8);
            }
            tile_regs_release();
            cb_push_back(cb_out_bfp8, GRAN_PACK);
        }
        cb_pop_front(cb_gth, count);
    };

    auto run_stage2 = [&](bool apply_mask) {
        PACK((pack_reconfig_data_format(cb_out_bfp8)));
#ifdef PACK_MASK
        if (apply_mask) {
            cb_wait_front(cb_mask, 1);
        }
#endif
        if constexpr (GATHER_SPLIT > 0) {
            repack_part(cb_gather0, GATHER_SPLIT, apply_mask);
        }
        repack_part(cb_gather1, SECOND_COUNT, apply_mask);
#ifdef PACK_MASK
        if (apply_mask) {
            cb_pop_front(cb_mask, 1);
        }
#endif
    };

    if constexpr (GATHER_SPLIT == 0) {
        // Pure NCRISC gather: pipeline Stage 1(gi+1) with NCRISC gather(gi) + Stage 2(gi)!
        run_stage1();
        for (uint32_t gi = 1; gi < num_groups; ++gi) {
            run_stage1();
            run_stage2(group_masked(gi - 1));
        }
        run_stage2(group_masked(num_groups - 1));
    } else {
        for (uint32_t gi = 0; gi < num_groups; ++gi) {
            run_stage1();
            run_stage2(group_masked(gi));
        }
    }
}
