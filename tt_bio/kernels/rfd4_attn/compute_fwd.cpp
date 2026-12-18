// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_attn forward compute (tt_bio/rfd4/attn_fused.py):
// Computes O = softmax((Q @ K^T + bias) * scale) @ V with fp32 scores & softmax entirely in L1 SRAM.
// Uses exact 23-bit fp32 minimax-exp SFPU + systolic matmul_tiles row-sum reduction (filling all 32 cols).
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "attn_sfpu.hpp"

namespace {

template <uint32_t M, uint32_t N, uint32_t K, uint32_t SBH, uint32_t SBW, bool TRANSPOSE>
ALWI void mm_keep(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb) {
    mm_block_init_short(in0_cb, in1_cb, TRANSPOSE, SBW, SBH, K);
    reconfig_data_format(in1_cb, in0_cb);
    pack_reconfig_data_format(out_cb);
    cb_wait_front(in0_cb, M * K);
    cb_wait_front(in1_cb, K * N);
    cb_reserve_back(out_cb, M * N);
    for (uint32_t m = 0; m < M; m += SBH) {
        for (uint32_t n = 0; n < N; n += SBW) {
            tile_regs_acquire();
            uint32_t in0_idx = m * K;
            uint32_t in1_idx = n;
            for (uint32_t kk = 0; kk < K; ++kk) {
                matmul_block(in0_cb, in1_cb, in0_idx, in1_idx, 0, TRANSPOSE, SBW, SBH, K);
                in0_idx++;
                in1_idx += N;
            }
            tile_regs_commit();
            tile_regs_wait();
            uint32_t dst_idx = 0;
            for (uint32_t r = 0; r < SBH; ++r) {
                for (uint32_t c = 0; c < SBW; ++c) {
                    pack_tile<true>(dst_idx++, out_cb, (m + r) * N + n + c);
                }
            }
            tile_regs_release();
        }
    }
    cb_push_back(out_cb, M * N);
}

template <uint32_t M, uint32_t N, uint32_t K, uint32_t SBH>
ALWI void mm_keep_rhs_t(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb) {
    mm_block_init_short(in0_cb, in1_cb, 1 /*transpose*/, 1 /*ct_dim*/, SBH /*rt_dim*/, K /*kt_dim*/);
    reconfig_data_format(in1_cb, in0_cb);
    pack_reconfig_data_format(out_cb);
    cb_wait_front(in0_cb, M * K);
    cb_wait_front(in1_cb, N * K);
    cb_reserve_back(out_cb, M * N);
    for (uint32_t m = 0; m < M; m += SBH) {
        for (uint32_t n = 0; n < N; ++n) {
            tile_regs_acquire();
            uint32_t in0_idx = m * K;
            uint32_t in1_idx = n * K;
            for (uint32_t kk = 0; kk < K; ++kk) {
                matmul_block(in0_cb, in1_cb, in0_idx, in1_idx, 0, 1, 1, SBH, K);
                in0_idx++;
                in1_idx++;
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t r = 0; r < SBH; ++r) {
                pack_tile<true>(r, out_cb, (m + r) * N + n);
            }
            tile_regs_release();
        }
    }
    cb_push_back(out_cb, M * N);
}

template <uint32_t Nt>
ALWI void mm_row_sum(uint32_t in_cb, uint32_t scaler_cb, uint32_t row_off, uint32_t dst_idx) {
    reconfig_data_format(scaler_cb, in_cb);
    mm_init_short(in_cb, scaler_cb);
    for (uint32_t j = 0; j < Nt; ++j) {
        matmul_tiles(in_cb, scaler_cb, row_off + j, 0, dst_idx);
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t Dt = get_compile_time_arg_val(1);
    constexpr uint32_t Qt = get_compile_time_arg_val(2);
    constexpr uint32_t scale_bits = get_compile_time_arg_val(3);
    constexpr uint32_t sq_sbh = get_compile_time_arg_val(4);
    constexpr uint32_t sq_sbw = get_compile_time_arg_val(5);
    constexpr uint32_t o_sbh = get_compile_time_arg_val(6);
    constexpr uint32_t o_sbw = get_compile_time_arg_val(7);
    constexpr uint32_t blk_nt = get_compile_time_arg_val(8);
    constexpr uint32_t HAS_MASK = get_compile_time_arg_val(9);

    const uint32_t u_count = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_q = tt::CBIndex::c_0;
    constexpr uint32_t cb_k = tt::CBIndex::c_1;
    constexpr uint32_t cb_v = tt::CBIndex::c_2;
    constexpr uint32_t cb_bias = tt::CBIndex::c_3;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_4;
    constexpr uint32_t cb_s = tt::CBIndex::c_5;
    constexpr uint32_t cb_p = tt::CBIndex::c_6;
    constexpr uint32_t cb_row = tt::CBIndex::c_7;
    constexpr uint32_t cb_exp = tt::CBIndex::c_8;
    constexpr uint32_t cb_max = tt::CBIndex::c_9;
    constexpr uint32_t cb_sum = tt::CBIndex::c_10;
    constexpr uint32_t cb_mask = tt::CBIndex::c_11;
    constexpr uint32_t cb_bm = tt::CBIndex::c_12;
    constexpr uint32_t cb_o = tt::CBIndex::c_16;

    constexpr uint32_t score_tiles = Qt * Nt;
    constexpr uint32_t col_tiles = Nt * Dt;
    constexpr uint32_t qcol_tiles = Qt * Dt;

    mm_init(cb_q, cb_k, cb_s);
    cb_wait_front(cb_scaler, 1);
    if constexpr (HAS_MASK == 2) {
        cb_wait_front(cb_mask, 1);
    }

    for (uint32_t u = 0; u < u_count; ++u) {
        // 1. S0 = Q_chunk @ K^T -> cb_s (fp32)
        mm_keep_rhs_t<Qt, Nt, Dt, sq_sbh>(cb_q, cb_k, cb_s);
        cb_pop_front(cb_q, qcol_tiles);
        cb_pop_front(cb_k, col_tiles);

        // 2. Per query tile-row: S = (S0 + bias) * scale, then exact fp32 softmax -> cb_p (fp32)
        cb_wait_front(cb_s, score_tiles);
        cb_reserve_back(cb_p, score_tiles);

        for (uint32_t r = 0; r < Qt; ++r) {
            const uint32_t row_off = r * Nt;

            // 2a. cb_row = (cb_s[r] + (cb_bias [+ cb_mask])) * scale
            cb_wait_front(cb_bias, Nt);
            if constexpr (HAS_MASK == 2) {
                cb_reserve_back(cb_bm, 1);
                reconfig_data_format(cb_bias, cb_mask);
                pack_reconfig_data_format(cb_bm);
                add_tiles_init(cb_bias, cb_mask);
                tile_regs_acquire();
                add_tiles(cb_bias, cb_mask, Nt - 1, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_bm);
                tile_regs_release();
                cb_push_back(cb_bm, 1);
                cb_wait_front(cb_bm, 1);

                cb_reserve_back(cb_row, Nt);
                reconfig_data_format(cb_s, cb_bias);
                pack_reconfig_data_format(cb_row);
                add_tiles_init(cb_s, cb_bias);
                binop_with_scalar_tile_init();
                for (uint32_t j = 0; j + 1 < Nt; j += blk_nt) {
                    const uint32_t rem = (Nt - 1) - j;
                    const uint32_t m = (rem < blk_nt) ? rem : blk_nt;
                    tile_regs_acquire();
                    for (uint32_t t = 0; t < m; ++t) {
                        add_tiles(cb_s, cb_bias, row_off + j + t, j + t, t);
                    }
                    for (uint32_t t = 0; t < m; ++t) {
                        mul_unary_tile(t, scale_bits);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t t = 0; t < m; ++t) {
                        pack_tile(t, cb_row);
                    }
                    tile_regs_release();
                }
                reconfig_data_format(cb_s, cb_bm);
                add_tiles_init(cb_s, cb_bm);
                binop_with_scalar_tile_init();
                tile_regs_acquire();
                add_tiles(cb_s, cb_bm, row_off + Nt - 1, 0, 0);
                mul_unary_tile(0, scale_bits);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_row);
                tile_regs_release();
                cb_push_back(cb_row, Nt);
                cb_pop_front(cb_bias, Nt);
                cb_pop_front(cb_bm, 1);
            } else {
                if constexpr (HAS_MASK == 1) {
                    cb_wait_front(cb_mask, Nt);
                    cb_reserve_back(cb_bm, Nt);
                    reconfig_data_format(cb_bias, cb_mask);
                    pack_reconfig_data_format(cb_bm);
                    add_tiles_init(cb_bias, cb_mask);
                    for (uint32_t j = 0; j < Nt; j += blk_nt) {
                        const uint32_t m = (Nt - j < blk_nt) ? (Nt - j) : blk_nt;
                        tile_regs_acquire();
                        for (uint32_t t = 0; t < m; ++t) {
                            add_tiles(cb_bias, cb_mask, j + t, j + t, t);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t t = 0; t < m; ++t) {
                            pack_tile(t, cb_bm);
                        }
                        tile_regs_release();
                    }
                    cb_push_back(cb_bm, Nt);
                    cb_pop_front(cb_bias, Nt);
                    cb_pop_front(cb_mask, Nt);
                    cb_wait_front(cb_bm, Nt);
                }
                constexpr uint32_t cb_b = (HAS_MASK == 1) ? cb_bm : cb_bias;
                cb_reserve_back(cb_row, Nt);
                reconfig_data_format(cb_s, cb_b);
                pack_reconfig_data_format(cb_row);
                add_tiles_init(cb_s, cb_b);
                binop_with_scalar_tile_init();
                for (uint32_t j = 0; j < Nt; j += blk_nt) {
                    const uint32_t m = (Nt - j < blk_nt) ? (Nt - j) : blk_nt;
                    tile_regs_acquire();
                    for (uint32_t t = 0; t < m; ++t) {
                        add_tiles(cb_s, cb_b, row_off + j + t, j + t, t);
                    }
                    for (uint32_t t = 0; t < m; ++t) {
                        mul_unary_tile(t, scale_bits);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t t = 0; t < m; ++t) {
                        pack_tile(t, cb_row);
                    }
                    tile_regs_release();
                }
                cb_push_back(cb_row, Nt);
                cb_pop_front(cb_b, Nt);
            }

            // 2b. cb_max = max_j cb_row[j]
            cb_wait_front(cb_row, Nt);
            cb_reserve_back(cb_max, 1);
            reconfig_data_format(cb_row, cb_scaler);
            pack_reconfig_data_format(cb_max);
            tile_regs_acquire();
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(cb_row, cb_scaler, cb_max);
            for (uint32_t j = 0; j < Nt; ++j) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(cb_row, cb_scaler, j, 0, 0);
            }
            reduce_uninit<true>(cb_row);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_max);
            tile_regs_release();
            cb_push_back(cb_max, 1);

            // 2c. cb_exp = exp(cb_row - cb_max) via 2-row lockstep 23-bit minimax exp SFPU
            cb_wait_front(cb_max, 1);
            cb_reserve_back(cb_exp, Nt);
            reconfig_data_format(cb_row, cb_max);
            pack_reconfig_data_format(cb_exp);
            sub_bcast_cols_init_short(cb_row, cb_max);
            rfd4_attn_exp_init();
            for (uint32_t j = 0; j < Nt; j += blk_nt) {
                const uint32_t m = (Nt - j < blk_nt) ? (Nt - j) : blk_nt;
                tile_regs_acquire();
                for (uint32_t t = 0; t < m; ++t) {
                    sub_tiles_bcast_cols(cb_row, cb_max, j + t, 0, t);
                }
                for (uint32_t t = 0; t < m; ++t) {
                    rfd4_attn_exp_f32_tile(t);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < m; ++t) {
                    pack_tile(t, cb_exp);
                }
                tile_regs_release();
            }
            cb_push_back(cb_exp, Nt);
            cb_pop_front(cb_row, Nt);
            cb_pop_front(cb_max, 1);

            // 2d. cb_sum = 1 / sum_j cb_exp[j] via systolic matmul_tiles (all 32 cols filled!)
            cb_wait_front(cb_exp, Nt);
            cb_reserve_back(cb_sum, 1);
            tile_regs_acquire();
            mm_row_sum<Nt>(cb_exp, cb_scaler, 0, 0);
            recip_tile_init();
            recip_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_sum);
            pack_tile(0, cb_sum);
            tile_regs_release();
            cb_push_back(cb_sum, 1);

            // 2e. cb_p[r] = cb_exp * cb_sum (regular mul_tiles since all 32 cols of cb_sum are filled)
            cb_wait_front(cb_sum, 1);
            reconfig_data_format(cb_exp, cb_sum);
            pack_reconfig_data_format(cb_p);
            mul_tiles_init(cb_exp, cb_sum);
            for (uint32_t j = 0; j < Nt; j += blk_nt) {
                const uint32_t m = (Nt - j < blk_nt) ? (Nt - j) : blk_nt;
                tile_regs_acquire();
                for (uint32_t t = 0; t < m; ++t) {
                    mul_tiles(cb_exp, cb_sum, j + t, 0, t);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < m; ++t) {
                    pack_tile<true>(t, cb_p, row_off + j + t);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_exp, Nt);
            cb_pop_front(cb_sum, 1);
        }

        cb_push_back(cb_p, score_tiles);
        cb_pop_front(cb_s, score_tiles);

        // 3. O = P @ V -> cb_o (out_dtype)
        mm_keep<Qt, Dt, Nt, o_sbh, o_sbw, false>(cb_p, cb_v, cb_o);
        cb_pop_front(cb_p, score_tiles);
        cb_pop_front(cb_v, col_tiles);
    }
    if constexpr (HAS_MASK == 2) {
        cb_pop_front(cb_mask, 1);
    }
}
