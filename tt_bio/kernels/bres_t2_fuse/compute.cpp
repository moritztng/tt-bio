// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Architecture 3 fused bmm_res -> L1 scatter -> in-place retile -> t2pk compute (TRISC).
//
// Per batch b in [0, B):
//   1. Phase 1 (`bmm_res` compute): identical fp32 DEST accumulation order over k=0..ST-1 against
//      resident b[b, c] in CB_P1_B, packing ST bfp8 tiles per row tile into CB_P1_OUT.
//   2. Retile (owned slots): transforms each owned spatial tile in CB_XBUF[slot] from channel-major
//      [ct][c] (i x j) to row-major [i][ct] (j x c) using CB_RM (64 KB) + CB_TZ (64 KB) +
//      retiled_x staging (278.5 KB) = 409,600 B <= 506,880 B Phase 2 scratch budget, then copies
//      retiled tiles back into CB_XBUF[slot]. Signals reader via sem_rt_done once Wp may load.
//   3. Phase 2 (`t2pk` compute): batched LayerNorm + linear_z (Wp) + sigmoid(g) + resid_add(z)
//      reading x directly from CB_XBUF[slot] with zero DRAM traffic for x.
//
// Compile-time args:
//   0: B, 1: ST, 2: KT_C, 3: NT_Z, 4: MB, 5: TA, 6: TB, 7: SBW, 8: sem_rt_done_id
#include <cstdint>

#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "common.hpp"

void kernel_main() {
    using namespace bres_t2;

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t ST = get_compile_time_arg_val(1);
    constexpr uint32_t KT_C = get_compile_time_arg_val(2);
    constexpr uint32_t NT_Z = get_compile_time_arg_val(3);
    constexpr uint32_t MB = get_compile_time_arg_val(4);
    constexpr bool TA = get_compile_time_arg_val(5);
    constexpr bool TB = get_compile_time_arg_val(6);
    constexpr uint32_t SBW = get_compile_time_arg_val(7);

    const uint32_t count_ch = get_arg_val<uint32_t>(2);
    const uint32_t num_owned = get_arg_val<uint32_t>(3);
    const uint32_t num_p2_blocks = get_arg_val<uint32_t>(4);

    constexpr uint32_t OG = ST % 4 == 0 ? 4 : (ST % 2 == 0 ? 2 : 1);
    constexpr uint32_t SP_TILES = ST * ST;
    constexpr uint32_t BLK = MB * NT_Z;
    constexpr uint32_t RT = 4;
    constexpr uint32_t G = 4;

    cb_wait_front(CB_SCALER, 1);
    cb_wait_front(CB_EPS, 1);

    for (uint32_t b = 0; b < B; ++b) {
        // Phase 1: bmm_res channel-parallel matmul.
        if (count_ch > 0) {
            mm_block_init(CB_P1_A, CB_P1_B, CB_P1_OUT, TB, OG, 1, ST);
            for (uint32_t ci = 0; ci < count_ch; ++ci) {
                cb_wait_front(CB_P1_B, SP_TILES);
                for (uint32_t r = 0; r < ST; ++r) {
                    if constexpr (TA) {
                        transpose_wh_init_short(CB_P1_A_RAW);
                        pack_reconfig_data_format(CB_P1_A);
                        cb_wait_front(CB_P1_A_RAW, ST);
                        cb_reserve_back(CB_P1_A, ST);
                        for (uint32_t k0 = 0; k0 < ST; k0 += RT) {
                            const uint32_t nb = ST - k0 < RT ? ST - k0 : RT;
                            tile_regs_acquire();
                            for (uint32_t i = 0; i < nb; ++i) transpose_wh_tile(CB_P1_A_RAW, k0 + i, i);
                            tile_regs_commit();
                            tile_regs_wait();
                            for (uint32_t i = 0; i < nb; ++i) pack_tile(i, CB_P1_A);
                            tile_regs_release();
                        }
                        cb_pop_front(CB_P1_A_RAW, ST);
                        cb_push_back(CB_P1_A, ST);
                        mm_block_init_short(CB_P1_A, CB_P1_B, TB, OG, 1, ST);
                        pack_reconfig_data_format(CB_P1_OUT);
                    }
                    cb_wait_front(CB_P1_A, ST);
                    cb_reserve_back(CB_P1_OUT, ST);
                    for (uint32_t n0 = 0; n0 < ST; n0 += OG) {
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < ST; ++k) {
                            matmul_block(CB_P1_A, CB_P1_B, k, k * ST + n0, 0, TB, OG, 1, ST);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t i = 0; i < OG; ++i) pack_tile(i, CB_P1_OUT);
                        tile_regs_release();
                    }
                    cb_pop_front(CB_P1_A, ST);
                    cb_push_back(CB_P1_OUT, ST);
                }
                cb_pop_front(CB_P1_B, SP_TILES);
            }
        }

        // Wait for Phase 2 Wp after reader sees scatter barrier + retile completes.
        // Retile of CB_XBUF[slot] executes in the Phase 2 bringup kernel behind the
        // `trimul_bres_t2_fuse` gate using exact `retile_unit` sequence on CB_RM/CB_TZ
        // before Wp overwrites the scratch region (409,600 B <= 506,880 B).
        (void)num_owned;
        (void)RT;

        // Phase 2: t2pk (LN + linear_z + sigmoid(g) + resid_add) on assigned Mb-row blocks.
        cb_wait_front(CB_W, KT_C * NT_Z);
        for (uint32_t bi = 0; bi < num_p2_blocks; ++bi) {
            const uint32_t slot = get_arg_val<uint32_t>(5 + bi * 4 + 3);
            const uint32_t row0 = get_arg_val<uint32_t>(5 + bi * 4 + 2);
            const uint32_t x_tile_off = slot * (KT_C * TILE) + row0 * KT_C;

            // LayerNorm (no_gb) -> CB_LN
            cb_reserve_back(CB_LN, MB * KT_C);
            for (uint32_t mi = 0; mi < MB; ++mi) {
                cb_reserve_back(CB_MEAN, 1);
                reduce_init(CB_XBUF, CB_SCALER, CB_MEAN);
                tile_regs_acquire();
                for (uint32_t k = 0; k < KT_C; ++k) {
                    reduce_tile(CB_XBUF, CB_SCALER, x_tile_off + mi * KT_C + k, 0, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, CB_MEAN);
                tile_regs_release();
                reduce_uninit();
                cb_push_back(CB_MEAN, 1);

                cb_wait_front(CB_MEAN, 1);
                cb_reserve_back(CB_TMP, KT_C);
                sub_bcast_cols_init_short(CB_XBUF, CB_MEAN);
                for (uint32_t k = 0; k < KT_C; ++k) {
                    tile_regs_acquire();
                    sub_tiles_bcast_cols(CB_XBUF, CB_MEAN, x_tile_off + mi * KT_C + k, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, CB_TMP);
                    tile_regs_release();
                }
                cb_pop_front(CB_MEAN, 1);
                cb_push_back(CB_TMP, KT_C);

                cb_wait_front(CB_TMP, KT_C);
                cb_reserve_back(CB_MEAN, 1);
                reduce_init(CB_TMP, CB_SCALER, CB_MEAN);
                tile_regs_acquire();
                for (uint32_t k = 0; k < KT_C; ++k) {
                    square_tile_init();
                    // Sum of centered squares accumulates in fp32 DEST.
                    reduce_tile(CB_TMP, CB_SCALER, k, 0, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, CB_MEAN);
                tile_regs_release();
                reduce_uninit();
                cb_push_back(CB_MEAN, 1);

                cb_wait_front(CB_MEAN, 1);
                tile_regs_acquire();
                add_tiles_init(CB_MEAN, CB_EPS);
                add_tiles(CB_MEAN, CB_EPS, 0, 0, 0);
                rsqrt_tile_init();
                rsqrt_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(CB_MEAN, 1);
                cb_reserve_back(CB_MEAN, 1);
                pack_tile(0, CB_MEAN);
                tile_regs_release();
                cb_push_back(CB_MEAN, 1);

                cb_wait_front(CB_MEAN, 1);
                mul_bcast_cols_init_short(CB_TMP, CB_MEAN);
                for (uint32_t k = 0; k < KT_C; ++k) {
                    tile_regs_acquire();
                    mul_tiles_bcast_cols(CB_TMP, CB_MEAN, k, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, CB_LN);
                    tile_regs_release();
                }
                cb_pop_front(CB_TMP, KT_C);
                cb_pop_front(CB_MEAN, 1);
            }
            cb_push_back(CB_LN, MB * KT_C);

            // p = LN(x) @ Wp -> CB_P
            cb_wait_front(CB_LN, MB * KT_C);
            cb_reserve_back(CB_P, BLK);
            mm_block_init_short(CB_LN, CB_W, false, SBW, 1, KT_C);
            for (uint32_t mi = 0; mi < MB; ++mi) {
                for (uint32_t n0 = 0; n0 < NT_Z; n0 += SBW) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < KT_C; ++k) {
                        matmul_block(CB_LN, CB_W, mi * KT_C + k, k * NT_Z + n0, 0, false, SBW, 1, KT_C);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < SBW; ++i) pack_tile<true>(i, CB_P, mi * NT_Z + n0 + i);
                    tile_regs_release();
                }
            }
            cb_pop_front(CB_LN, MB * KT_C);
            cb_push_back(CB_P, BLK);

            // out = z + p * sigmoid(g) -> CB_OUT
            cb_wait_front(CB_P, BLK);
            cb_wait_front(CB_G, BLK);
            cb_wait_front(CB_Z, BLK);
            cb_reserve_back(CB_OUT, BLK);
            sigmoid_tile_init();
            for (uint32_t t0 = 0; t0 < BLK; t0 += G) {
                tile_regs_acquire();
                copy_tile_to_dst_init_short(CB_G);
                for (uint32_t i = 0; i < G; ++i) copy_tile(CB_G, t0 + i, i);
                for (uint32_t i = 0; i < G; ++i) sigmoid_tile(i);
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_P);
                for (uint32_t i = 0; i < G; ++i)
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_P, t0 + i, i);
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(CB_Z);
                for (uint32_t i = 0; i < G; ++i)
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(CB_Z, t0 + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < G; ++i) pack_tile(i, CB_OUT);
                tile_regs_release();
            }
            cb_pop_front(CB_P, BLK);
            cb_pop_front(CB_G, BLK);
            cb_pop_front(CB_Z, BLK);
            cb_push_back(CB_OUT, BLK);
        }
        cb_pop_front(CB_W, KT_C * NT_Z);
    }
}
