// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_attn backward compute (tt_bio/rfd4/attn_fused.py):
// Recomputes P = softmax((Q @ K^T + bias) * scale) in fp32 L1 SRAM and computes
// (dV, d_bias, dQ, dK) with zero score-sized DRAM round-trips.
// Uses transposed dO^T / Q^T contractions so only Nt*Dt tiles are transposed instead of Nt*Nt.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_wh.h"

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
    // out_cb[M, N] = in0_cb[M, K] @ in1_cb[N, K]^T (in1 stored row-major as [N, K]).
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

template <uint32_t R, uint32_t C>
ALWI void transpose_block(uint32_t in_cb, uint32_t out_cb) {
    constexpr uint32_t total = R * C;
    transpose_wh_init_short(in_cb);
    reconfig_data_format_srca(in_cb);
    pack_reconfig_data_format(out_cb);
    cb_wait_front(in_cb, total);
    cb_reserve_back(out_cb, total);
    for (uint32_t idx = 0; idx < total; idx += 4) {
        const uint32_t cnt = (idx + 4 <= total) ? 4 : (total - idx);
        tile_regs_acquire();
        for (uint32_t t = 0; t < cnt; ++t) {
            const uint32_t k = idx + t;
            const uint32_t i = k / R;
            const uint32_t j = k - i * R;
            transpose_wh_tile(in_cb, j * C + i, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < cnt; ++t) {
            pack_tile<true>(t, out_cb, idx + t);
        }
        tile_regs_release();
    }
    cb_push_back(out_cb, total);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t Dt = get_compile_time_arg_val(1);
    constexpr uint32_t scale_bits = get_compile_time_arg_val(2);
    constexpr uint32_t sq_sbh = get_compile_time_arg_val(3);
    constexpr uint32_t sq_sbw = get_compile_time_arg_val(4);
    constexpr uint32_t col_sbh = get_compile_time_arg_val(5);
    constexpr uint32_t col_sbw = get_compile_time_arg_val(6);
    constexpr uint32_t row_sbh = get_compile_time_arg_val(7);
    constexpr uint32_t row_sbw = get_compile_time_arg_val(8);
    constexpr uint32_t blk_nt = get_compile_time_arg_val(9);

    const uint32_t u_count = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_q = tt::CBIndex::c_0;
    constexpr uint32_t cb_k = tt::CBIndex::c_1;
    constexpr uint32_t cb_v = tt::CBIndex::c_2;
    constexpr uint32_t cb_do = tt::CBIndex::c_3;
    constexpr uint32_t cb_bias = tt::CBIndex::c_4;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_5;
    constexpr uint32_t cb_p = tt::CBIndex::c_6;
    constexpr uint32_t cb_dp = tt::CBIndex::c_7;
    constexpr uint32_t cb_tr = tt::CBIndex::c_8;
    constexpr uint32_t cb_tmp = tt::CBIndex::c_9;
    constexpr uint32_t cb_row = tt::CBIndex::c_10;
    constexpr uint32_t cb_exp = tt::CBIndex::c_11;
    constexpr uint32_t cb_max = tt::CBIndex::c_12;
    constexpr uint32_t cb_sum = tt::CBIndex::c_13;
    constexpr uint32_t cb_dot = tt::CBIndex::c_14;
    constexpr uint32_t cb_out_qkv = tt::CBIndex::c_16;
    constexpr uint32_t cb_dbias = tt::CBIndex::c_17;

    constexpr uint32_t score_tiles = Nt * Nt;
    constexpr uint32_t col_tiles = Nt * Dt;

    mm_init(cb_q, cb_k, cb_dp);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t u = 0; u < u_count; ++u) {
        // 1. S0 = Q @ K^T -> cb_dp (fp32)
        mm_keep_rhs_t<Nt, Nt, Dt, sq_sbh>(cb_q, cb_k, cb_dp);

        // 2. Per query tile-row: S = (S0 + bias) * scale, exact fp32 softmax -> cb_p (fp32)
        cb_wait_front(cb_dp, score_tiles);
        cb_reserve_back(cb_p, score_tiles);

        for (uint32_t r = 0; r < Nt; ++r) {
            const uint32_t row_off = r * Nt;

            // 2a. cb_row = (S0[r] + bias[r]) * scale
            cb_wait_front(cb_bias, Nt);
            cb_reserve_back(cb_row, Nt);
            reconfig_data_format(cb_dp, cb_bias);
            pack_reconfig_data_format(cb_row);
            add_tiles_init(cb_dp, cb_bias);
            binop_with_scalar_tile_init();
            for (uint32_t j = 0; j < Nt; j += blk_nt) {
                tile_regs_acquire();
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    add_tiles(cb_dp, cb_bias, row_off + j + t, j + t, t);
                }
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    mul_unary_tile(t, scale_bits);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    pack_tile(t, cb_row);
                }
                tile_regs_release();
            }
            cb_push_back(cb_row, Nt);
            cb_pop_front(cb_bias, Nt);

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

            // 2c. cb_exp = exp(cb_row - cb_max)
            cb_wait_front(cb_max, 1);
            cb_reserve_back(cb_exp, Nt);
            reconfig_data_format(cb_row, cb_max);
            pack_reconfig_data_format(cb_exp);
            sub_bcast_cols_init_short(cb_row, cb_max);
            exp_tile_init<false>();
            for (uint32_t j = 0; j < Nt; j += blk_nt) {
                tile_regs_acquire();
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    sub_tiles_bcast_cols(cb_row, cb_max, j + t, 0, t);
                }
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    exp_tile<false>(t);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    pack_tile(t, cb_exp);
                }
                tile_regs_release();
            }
            cb_push_back(cb_exp, Nt);
            cb_pop_front(cb_row, Nt);
            cb_pop_front(cb_max, 1);

            // 2d. cb_sum = 1 / sum_j cb_exp[j]
            cb_wait_front(cb_exp, Nt);
            cb_reserve_back(cb_sum, 1);
            reconfig_data_format(cb_exp, cb_scaler);
            pack_reconfig_data_format(cb_sum);
            tile_regs_acquire();
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_exp, cb_scaler, cb_sum);
            for (uint32_t j = 0; j < Nt; ++j) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_exp, cb_scaler, j, 0, 0);
            }
            reduce_uninit<true>(cb_exp);
            recip_tile_init();
            recip_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sum);
            tile_regs_release();
            cb_push_back(cb_sum, 1);

            // 2e. cb_p[r] = cb_exp * cb_sum
            cb_wait_front(cb_sum, 1);
            reconfig_data_format(cb_exp, cb_sum);
            pack_reconfig_data_format(cb_p);
            mul_bcast_cols_init_short(cb_exp, cb_sum);
            for (uint32_t j = 0; j < Nt; j += blk_nt) {
                tile_regs_acquire();
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    mul_tiles_bcast<BroadcastType::COL>(cb_exp, cb_sum, j + t, 0, t);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    pack_tile<true>(t, cb_p, row_off + j + t);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_exp, Nt);
            cb_pop_front(cb_sum, 1);
        }

        cb_push_back(cb_p, score_tiles);
        cb_pop_front(cb_dp, score_tiles);

        // 3. dV = P^T @ dO via dV^T = dO^T @ P -> cb_out_qkv (writer drains dV)
        transpose_block<Nt, Dt>(cb_do, cb_tr);
        mm_keep<Dt, Nt, Nt, row_sbh, row_sbw, false>(cb_tr, cb_p, cb_tmp);
        cb_pop_front(cb_tr, col_tiles);
        transpose_block<Dt, Nt>(cb_tmp, cb_out_qkv);
        cb_pop_front(cb_tmp, col_tiles);

        // 4. dP = dO @ V^T -> cb_dp (fp32)
        mm_keep_rhs_t<Nt, Nt, Dt, sq_sbh>(cb_do, cb_v, cb_dp);
        cb_pop_front(cb_do, col_tiles);
        cb_pop_front(cb_v, col_tiles);

        // 5. Row-by-row softmax backward + scale:
        //    D = rowsum(P * dP) / rowsum(P)
        //    dS_scaled = P * (dP - D) * scale -> overwrite cb_dp (fp32) AND stream cb_dbias (bias_dtype)
        cb_wait_front(cb_p, score_tiles);
        cb_wait_front(cb_dp, score_tiles);

        for (uint32_t r = 0; r < Nt; ++r) {
            const uint32_t row_off = r * Nt;

            // 5a. cb_row = P[r] * dP[r]
            cb_reserve_back(cb_row, Nt);
            reconfig_data_format(cb_p, cb_dp);
            pack_reconfig_data_format(cb_row);
            mul_tiles_init(cb_p, cb_dp);
            for (uint32_t j = 0; j < Nt; j += blk_nt) {
                tile_regs_acquire();
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    mul_tiles(cb_p, cb_dp, row_off + j + t, row_off + j + t, t);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    pack_tile(t, cb_row);
                }
                tile_regs_release();
            }
            cb_push_back(cb_row, Nt);

            // 5b. cb_dot = sum_j (P[r] * dP[r])
            cb_wait_front(cb_row, Nt);
            cb_reserve_back(cb_dot, 1);
            reconfig_data_format(cb_row, cb_scaler);
            pack_reconfig_data_format(cb_dot);
            tile_regs_acquire();
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_row, cb_scaler, cb_dot);
            for (uint32_t j = 0; j < Nt; ++j) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_row, cb_scaler, j, 0, 0);
            }
            reduce_uninit<true>(cb_row);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_dot);
            tile_regs_release();
            cb_push_back(cb_dot, 1);
            cb_pop_front(cb_row, Nt);

            // 5c. cb_sum = 1 / sum_j P[r] (row-sum renorm eliminates bf16/tf32 amplification)
            cb_reserve_back(cb_sum, 1);
            reconfig_data_format(cb_p, cb_scaler);
            pack_reconfig_data_format(cb_sum);
            tile_regs_acquire();
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_p, cb_scaler, cb_sum);
            for (uint32_t j = 0; j < Nt; ++j) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_p, cb_scaler, row_off + j, 0, 0);
            }
            reduce_uninit<true>(cb_p);
            recip_tile_init();
            recip_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sum);
            tile_regs_release();
            cb_push_back(cb_sum, 1);

            // 5d. cb_max = D = cb_dot * cb_sum
            cb_wait_front(cb_dot, 1);
            cb_wait_front(cb_sum, 1);
            cb_reserve_back(cb_max, 1);
            reconfig_data_format(cb_dot, cb_sum);
            pack_reconfig_data_format(cb_max);
            mul_tiles_init(cb_dot, cb_sum);
            tile_regs_acquire();
            mul_tiles(cb_dot, cb_sum, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_max);
            tile_regs_release();
            cb_push_back(cb_max, 1);
            cb_pop_front(cb_dot, 1);
            cb_pop_front(cb_sum, 1);

            // 5e. cb_row = dP[r] - D
            cb_wait_front(cb_max, 1);
            cb_reserve_back(cb_row, Nt);
            reconfig_data_format(cb_dp, cb_max);
            pack_reconfig_data_format(cb_row);
            sub_bcast_cols_init_short(cb_dp, cb_max);
            for (uint32_t j = 0; j < Nt; j += blk_nt) {
                tile_regs_acquire();
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    sub_tiles_bcast_cols(cb_dp, cb_max, row_off + j + t, 0, t);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    pack_tile(t, cb_row);
                }
                tile_regs_release();
            }
            cb_push_back(cb_row, Nt);
            cb_pop_front(cb_max, 1);

            // 5f. dS_scaled = P[r] * cb_row * scale -> overwrite cb_dp[r] (fp32) & stream cb_dbias
            cb_wait_front(cb_row, Nt);
            cb_reserve_back(cb_dbias, Nt);
            reconfig_data_format(cb_p, cb_row);
            mul_tiles_init(cb_p, cb_row);
            binop_with_scalar_tile_init();
            for (uint32_t j = 0; j < Nt; j += blk_nt) {
                tile_regs_acquire();
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    mul_tiles(cb_p, cb_row, row_off + j + t, j + t, t);
                }
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    mul_unary_tile(t, scale_bits);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_dp);
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    pack_tile<true>(t, cb_dp, row_off + j + t);
                }
                pack_reconfig_data_format(cb_dbias);
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    pack_tile<true>(t, cb_dbias, j + t);
                }
                tile_regs_release();
            }
            cb_push_back(cb_dbias, Nt);
            cb_pop_front(cb_row, Nt);
        }

        cb_pop_front(cb_p, score_tiles);

        // 6. dQ = dS_scaled @ K -> cb_out_qkv (writer drains dQ)
        mm_keep<Nt, Dt, Nt, col_sbh, col_sbw, false>(cb_dp, cb_k, cb_out_qkv);
        cb_pop_front(cb_k, col_tiles);

        // 7. dK = dS_scaled^T @ Q via dK^T = Q^T @ dS_scaled -> cb_out_qkv (writer drains dK)
        transpose_block<Nt, Dt>(cb_q, cb_tr);
        cb_pop_front(cb_q, col_tiles);
        mm_keep<Dt, Nt, Nt, row_sbh, row_sbw, false>(cb_tr, cb_dp, cb_tmp);
        cb_pop_front(cb_tr, col_tiles);
        cb_pop_front(cb_dp, score_tiles);
        transpose_block<Dt, Nt>(cb_tmp, cb_out_qkv);
        cb_pop_front(cb_tmp, col_tiles);
    }
}
