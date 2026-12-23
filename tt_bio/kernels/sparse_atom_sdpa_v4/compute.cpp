// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_atom_sdpa_v4: TRISC compute with width-2 interleaved [K|V] untilize/tilize + packed [R_BLK, K] softmax.
//   - Init: untilize_block(cb_kv_in, 2, cb_kv_res) packs K_j (64B) and V_j (64B) into contiguous 128B [K_j|V_j].
//   - Phase A (per half-tile R_BLK=16):
//       tilize_block(cb_kv_rm_0, 2, cb_kv_t_0) -> [K0, V0, K1, V1] per query row (kept for Phase C!)
//       tilize_block(cb_kv_rm_1, 2, cb_kv_t_1) -> [K2, V2, K3, V3] per query row (kept for Phase C!)
//       Q_sc @ K^T -> cb_sc_row (BRISC copies row r_in into cb_sc_packed)
//   - Phase B (1x per R_BLK=16 rows -> 16x fewer softmax tiles than v3!):
//       scores + bias -> max -> sub+exp -> sum+recip -> attn -> cb_attn_packed (4 tiles!)
//   - Phase C (zero re-gather, zero re-tilize!):
//       cb_attn_packed @ V (from cb_kv_t_{0,1}) -> cb_o (row r_in valid directly!)
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/untilize.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(1);
    constexpr uint32_t BATCH = get_compile_time_arg_val(2);
    constexpr uint32_t R_BLK = get_compile_time_arg_val(3);
    constexpr uint32_t NT = get_compile_time_arg_val(4);
    constexpr uint32_t L = get_compile_time_arg_val(5);
    constexpr uint32_t DIAG = get_compile_time_arg_val(6);
    constexpr uint32_t EXP_APPROX = get_compile_time_arg_val(7);
    constexpr uint32_t N_LEADERS = get_compile_time_arg_val(8);

    const uint32_t nrt = get_arg_val<uint32_t>(2);
    if (nrt == 0) return;

    constexpr uint32_t cb_kv_res = 0;
    constexpr uint32_t cb_kv_in = 1;
    constexpr uint32_t cb_kv_rm_0 = 2;
    constexpr uint32_t cb_kv_rm_1 = 3;
    constexpr uint32_t cb_kv_t_0 = 4;
    constexpr uint32_t cb_kv_t_1 = 5;
    constexpr uint32_t cb_q_in = 6;
    constexpr uint32_t cb_q_sc = 7;
    constexpr uint32_t cb_b_in = 8;
    constexpr uint32_t cb_sc_row = 9;
    constexpr uint32_t cb_sc_packed = 10;
    constexpr uint32_t cb_sc2 = 11;
    constexpr uint32_t cb_max = 12;
    constexpr uint32_t cb_exp = 13;
    constexpr uint32_t cb_sum = 14;
    constexpr uint32_t cb_attn_packed = 15;
    constexpr uint32_t cb_o = 16;
    constexpr uint32_t cb_one = 18;

    static_assert(KT == 4, "sparse_atom_sdpa_v4 currently specializes KT == 4 (K == 128)");
    constexpr uint32_t KT_HALF = 2;
    constexpr uint32_t TILES_PER_HALF = 2 * KT_HALF;  // 4 tiles: [K0, V0, K1, V1]

    cb_wait_front(cb_one, 1);

    // Ensure full unpack/math/pack hardware state is initialized before untilize_init.
    compute_kernel_hw_startup(cb_kv_in, cb_kv_res);

    // Init: untilize [K_t, V_t] pairs (width 2 tiles) into contiguous 128B [K_j|V_j] rows in cb_kv_res.
    if constexpr (N_LEADERS == 0) {
        untilize_init(cb_kv_in);
        for (uint32_t t = 0; t < NT; ++t) {
            cb_wait_front(cb_kv_in, 2);
            cb_reserve_back(cb_kv_res, 2);
            untilize_block(cb_kv_in, 2, cb_kv_res);
            cb_push_back(cb_kv_res, 2);
            cb_pop_front(cb_kv_in, 2);
        }
        untilize_uninit(cb_kv_in);
    } else {
        const int32_t lid = static_cast<int32_t>(get_arg_val<uint32_t>(3));
        if (lid >= 0) {
            const uint32_t t0 = get_arg_val<uint32_t>(4);
            const uint32_t t1 = get_arg_val<uint32_t>(5);
            if (t0 > 0) {
                cb_reserve_back(cb_kv_res, 2 * t0);
                cb_push_back(cb_kv_res, 2 * t0);
            }
            untilize_init(cb_kv_in);
            for (uint32_t t = t0; t < t1; ++t) {
                cb_wait_front(cb_kv_in, 2);
                cb_reserve_back(cb_kv_res, 2);
                untilize_block(cb_kv_in, 2, cb_kv_res);
                cb_push_back(cb_kv_res, 2);
                cb_pop_front(cb_kv_in, 2);
            }
            untilize_uninit(cb_kv_in);
        }
    }
    if constexpr (DIAG == 4) {
        cb_pop_front(cb_one, 1);
        return;
    }

    for (uint32_t ti = 0; ti < nrt; ++ti) {
        const uint32_t rt = get_arg_val<uint32_t>(1) + ti;
        const uint32_t r_tile = rt << 5;
        if (r_tile >= L) break;
        const uint32_t r_cnt = (L - r_tile < 32u) ? (L - r_tile) : 32u;

        cb_wait_front(cb_q_in, 1);
        cb_wait_front(cb_b_in, KT);

        // Scale the whole 32-row Q tile ONCE (32x fewer mul_unary_tile calls).
        if constexpr (DIAG != 2) {
            cb_reserve_back(cb_q_sc, 1);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_q_in);
            copy_tile(cb_q_in, 0, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, SCALE_BITS);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_q_sc);
            tile_regs_release();
            cb_push_back(cb_q_sc, 1);
            cb_wait_front(cb_q_sc, 1);
        }

        for (uint32_t off_h = 0; off_h < r_cnt; off_h += R_BLK) {
            const uint32_t h_cnt = (r_cnt - off_h < R_BLK) ? (r_cnt - off_h) : R_BLK;

            // Phase A: tilize gathered RM -> cb_kv_t_{0,1} (kept for Phase C), compute Q_sc @ K^T -> cb_sc_row.
            for (uint32_t hb = 0; hb < h_cnt; hb += BATCH) {
                const uint32_t cur = (h_cnt - hb < BATCH) ? (h_cnt - hb) : BATCH;
                const uint32_t nt_half = cur * TILES_PER_HALF;

                cb_wait_front(cb_kv_rm_0, nt_half);
                cb_wait_front(cb_kv_rm_1, nt_half);

                if constexpr (DIAG != 2) {
                    cb_reserve_back(cb_kv_t_0, nt_half);
                    tilize_init(cb_kv_rm_0, 2, cb_kv_t_0);
                    for (uint32_t blk = 0; blk < cur * KT_HALF; ++blk) {
                        tilize_block(cb_kv_rm_0, 2, cb_kv_t_0);
                        cb_push_back(cb_kv_t_0, 2);
                        cb_pop_front(cb_kv_rm_0, 2);
                    }
                    tilize_uninit(cb_kv_rm_0, cb_kv_t_0);

                    cb_reserve_back(cb_kv_t_1, nt_half);
                    tilize_init(cb_kv_rm_1, 2, cb_kv_t_1);
                    for (uint32_t blk = 0; blk < cur * KT_HALF; ++blk) {
                        tilize_block(cb_kv_rm_1, 2, cb_kv_t_1);
                        cb_push_back(cb_kv_t_1, 2);
                        cb_pop_front(cb_kv_rm_1, 2);
                    }
                    tilize_uninit(cb_kv_rm_1, cb_kv_t_1);

                    const uint32_t total_so_far = (hb + cur) * TILES_PER_HALF;
                    cb_wait_front(cb_kv_t_0, total_so_far);
                    cb_wait_front(cb_kv_t_1, total_so_far);

                    cb_reserve_back(cb_sc_row, cur * KT);
                    mm_init(cb_q_sc, cb_kv_t_0, cb_sc_row, 1);
                    for (uint32_t b = 0; b < cur; ++b) {
                        const uint32_t base = (hb + b) * TILES_PER_HALF;
                        tile_regs_acquire();
                        matmul_tiles(cb_q_sc, cb_kv_t_0, 0, base + 0, 0);
                        matmul_tiles(cb_q_sc, cb_kv_t_0, 0, base + 2, 1);
                        matmul_tiles(cb_q_sc, cb_kv_t_1, 0, base + 0, 2);
                        matmul_tiles(cb_q_sc, cb_kv_t_1, 0, base + 2, 3);
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t kt = 0; kt < KT; ++kt) {
                            pack_tile(kt, cb_sc_row);
                        }
                        tile_regs_release();
                    }
                    cb_push_back(cb_sc_row, cur * KT);
                } else {
                    cb_pop_front(cb_kv_rm_0, nt_half);
                    cb_pop_front(cb_kv_rm_1, nt_half);
                }
            }

            if constexpr (DIAG == 2) {
                for (uint32_t hb = 0; hb < h_cnt; hb += BATCH) {
                    const uint32_t cur = (h_cnt - hb < BATCH) ? (h_cnt - hb) : BATCH;
                    cb_reserve_back(cb_o, cur);
                    cb_push_back(cb_o, cur);
                }
                continue;
            }

            // Phase B: packed [R_BLK, 128] bias add + softmax on JUST 4 tiles!
            cb_wait_front(cb_sc_packed, KT);
            if constexpr (DIAG == 3) {
                cb_pop_front(cb_sc_packed, KT);
                cb_reserve_back(cb_attn_packed, KT);
                cb_push_back(cb_attn_packed, KT);
            } else {
                // sc2 = sc_packed + bias (all 32 rows; unused rows ignored).
                cb_reserve_back(cb_sc2, KT);
                add_tiles_init(cb_sc_packed, cb_b_in);
                tile_regs_acquire();
                for (uint32_t kt = 0; kt < KT; ++kt) {
                    add_tiles(cb_sc_packed, cb_b_in, kt, kt, kt);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t kt = 0; kt < KT; ++kt) {
                    pack_tile(kt, cb_sc2);
                }
                tile_regs_release();
                cb_pop_front(cb_sc_packed, KT);
                cb_push_back(cb_sc2, KT);

                // Row-wise MAX across 4 tiles.
                cb_wait_front(cb_sc2, KT);
                cb_reserve_back(cb_max, 1);
                tile_regs_acquire();
                reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(cb_sc2, cb_one, cb_max);
                for (uint32_t kt = 0; kt < KT; ++kt) {
                    reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(cb_sc2, cb_one, kt, 0, 0);
                }
                reduce_uninit<true>(cb_sc2);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_max);
                tile_regs_release();
                cb_push_back(cb_max, 1);

                // exp(scores - max) -> cb_exp (4 tiles).
                cb_wait_front(cb_max, 1);
                cb_reserve_back(cb_exp, KT);
                sub_bcast_cols_init_short(cb_sc2, cb_max);
                exp_tile_init<EXP_APPROX != 0, false>();
                tile_regs_acquire();
                for (uint32_t kt = 0; kt < KT; ++kt) {
                    sub_tiles_bcast_cols(cb_sc2, cb_max, kt, 0, kt);
                }
                for (uint32_t kt = 0; kt < KT; ++kt) {
                    exp_tile<EXP_APPROX != 0, false>(kt);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t kt = 0; kt < KT; ++kt) {
                    pack_tile(kt, cb_exp);
                }
                tile_regs_release();
                cb_pop_front(cb_sc2, KT);
                cb_pop_front(cb_max, 1);
                cb_push_back(cb_exp, KT);

                // inv_sum = 1 / sum(exp) -> cb_sum (1 tile).
                cb_wait_front(cb_exp, KT);
                cb_reserve_back(cb_sum, 1);
                tile_regs_acquire();
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_exp, cb_one, cb_sum);
                for (uint32_t kt = 0; kt < KT; ++kt) {
                    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_exp, cb_one, kt, 0, 0);
                }
                reduce_uninit<true>(cb_exp);
                recip_tile_init<false>();
                recip_tile<false>(0, static_cast<int>(VectorMode::C));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_sum);
                tile_regs_release();
                cb_push_back(cb_sum, 1);

                // attn = exp * inv_sum -> cb_attn_packed (4 tiles).
                cb_wait_front(cb_sum, 1);
                cb_reserve_back(cb_attn_packed, KT);
                mul_bcast_cols_init_short(cb_exp, cb_sum);
                tile_regs_acquire();
                for (uint32_t kt = 0; kt < KT; ++kt) {
                    mul_tiles_bcast_cols(cb_exp, cb_sum, kt, 0, kt);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t kt = 0; kt < KT; ++kt) {
                    pack_tile(kt, cb_attn_packed);
                }
                tile_regs_release();
                cb_pop_front(cb_exp, KT);
                cb_pop_front(cb_sum, 1);
                cb_push_back(cb_attn_packed, KT);
            }

            // Phase C: attn_packed @ V (already tilized in cb_kv_t_{0,1}!).
            cb_wait_front(cb_attn_packed, KT);
            mm_init(cb_attn_packed, cb_kv_t_0, cb_o, 0);
            for (uint32_t hb = 0; hb < h_cnt; hb += BATCH) {
                const uint32_t cur = (h_cnt - hb < BATCH) ? (h_cnt - hb) : BATCH;
                cb_reserve_back(cb_o, cur);
                tile_regs_acquire();
                for (uint32_t b = 0; b < cur; ++b) {
                    const uint32_t base = (hb + b) * TILES_PER_HALF;
                    matmul_tiles(cb_attn_packed, cb_kv_t_0, 0, base + 1, b);
                    matmul_tiles(cb_attn_packed, cb_kv_t_0, 1, base + 3, b);
                    matmul_tiles(cb_attn_packed, cb_kv_t_1, 2, base + 1, b);
                    matmul_tiles(cb_attn_packed, cb_kv_t_1, 3, base + 3, b);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t b = 0; b < cur; ++b) {
                    pack_tile(b, cb_o);
                }
                tile_regs_release();
                cb_push_back(cb_o, cur);
            }
            cb_pop_front(cb_attn_packed, KT);
            cb_pop_front(cb_kv_t_0, h_cnt * TILES_PER_HALF);
            cb_pop_front(cb_kv_t_1, h_cnt * TILES_PER_HALF);
        }

        if constexpr (DIAG != 2) {
            cb_pop_front(cb_q_sc, 1);
        }
        cb_pop_front(cb_q_in, 1);
        cb_pop_front(cb_b_in, KT);
    }
    cb_pop_front(cb_one, 1);
}
