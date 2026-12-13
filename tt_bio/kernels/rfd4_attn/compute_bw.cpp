// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_attn backward compute (tt_bio/rfd4/attn_fused.py):
// Recomputes P = softmax((Q @ K^T + bias) * scale) in fp32 L1 SRAM and computes
// (dV, d_bias, dQ, dK) with zero score-sized DRAM round-trips.
// Blackhole 12x10 v2 optimizations:
//   - P_WAYS-way query-row split across cores per head (Qt = Nt / P_WAYS -> 96 cores on mbs=4, 48 on mbs=1)
//     with fp32 L1-semaphore reduction of dV_part^T and dK_part^T onto leader core p=0.
//   - Exact 23-bit fp32 minimax-exp SFPU (2-row lockstep) replacing slow stock exp_tile.
//   - Systolic matmul_tiles row reductions replacing GAPOOL reduce_tile<SUM> (and filling all 32 cols).
//   - Fused Step 5b+5c+5d (single acquire for D = sum(P*dP)/sum(P)) and fused Step 5e+5f (zero cb_row spill).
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
#include "api/compute/transpose_wh.h"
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

template <uint32_t R, uint32_t C, uint32_t TBLK = 4>
ALWI void transpose_block(uint32_t in_cb, uint32_t out_cb) {
    constexpr uint32_t total = R * C;
    transpose_wh_init_short(in_cb);
    reconfig_data_format_srca(in_cb);
    pack_reconfig_data_format(out_cb);
    cb_wait_front(in_cb, total);
    cb_reserve_back(out_cb, total);
    for (uint32_t idx = 0; idx < total; idx += TBLK) {
        const uint32_t cnt = (idx + TBLK <= total) ? TBLK : (total - idx);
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

// Leader-only: sums tmp_cb[0..total-1] with peer_cb[q*total..(q+1)*total-1] for q=0..P_WAYS-2
// in full fp32 DEST (UnpackToDestFp32 on tmp_cb and peer_cb) and writes to out_cb (Default unpack).
template <uint32_t TOTAL, uint32_t P_WAYS>
ALWI void sum_peers_to_cb(uint32_t tmp_cb, uint32_t peer_cb, uint32_t out_cb) {
    cb_wait_front(tmp_cb, TOTAL);
    cb_wait_front(peer_cb, (P_WAYS - 1) * TOTAL);
    cb_reserve_back(out_cb, TOTAL);
    reconfig_data_format_srca(tmp_cb);
    copy_tile_to_dst_init_short(tmp_cb);
    pack_reconfig_data_format(out_cb);
    add_binary_tile_init();
    for (uint32_t idx = 0; idx < TOTAL; idx += 2) {
        const uint32_t cnt = (idx + 2 <= TOTAL) ? 2 : (TOTAL - idx);
        tile_regs_acquire();
        for (uint32_t t = 0; t < cnt; ++t) {
            copy_tile(tmp_cb, idx + t, t);
        }
        for (uint32_t q = 0; q < P_WAYS - 1; ++q) {
            for (uint32_t t = 0; t < cnt; ++t) {
                copy_tile(peer_cb, q * TOTAL + idx + t, 2 + t);
                add_binary_tile(t, 2 + t, t);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < cnt; ++t) {
            pack_tile<true>(t, out_cb, idx + t);
        }
        tile_regs_release();
    }
    cb_push_back(out_cb, TOTAL);
    cb_pop_front(tmp_cb, TOTAL);
    cb_pop_front(peer_cb, (P_WAYS - 1) * TOTAL);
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
    constexpr uint32_t P_WAYS = get_compile_time_arg_val(3);
    constexpr uint32_t scale_bits = get_compile_time_arg_val(4);
    constexpr uint32_t sq_sbh = get_compile_time_arg_val(5);
    constexpr uint32_t sq_sbw = get_compile_time_arg_val(6);
    constexpr uint32_t col_sbh = get_compile_time_arg_val(7);
    constexpr uint32_t col_sbw = get_compile_time_arg_val(8);
    constexpr uint32_t row_sbh = get_compile_time_arg_val(9);
    constexpr uint32_t row_sbw = get_compile_time_arg_val(10);
    constexpr uint32_t blk_nt = get_compile_time_arg_val(11);

    const uint32_t u_count = get_arg_val<uint32_t>(0);
    const uint32_t p_idx = get_arg_val<uint32_t>(1);
    constexpr uint32_t BIAS_IS_BF16 = get_compile_time_arg_val(12);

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
    constexpr uint32_t cb_out_qkv = tt::CBIndex::c_16;
    constexpr uint32_t cb_dbias = tt::CBIndex::c_17;
    constexpr uint32_t cb_peer_dv = tt::CBIndex::c_18;
    constexpr uint32_t cb_peer_dk = tt::CBIndex::c_19;
    constexpr uint32_t cb_send_part = tt::CBIndex::c_20;

    constexpr uint32_t score_tiles = Qt * Nt;
    constexpr uint32_t col_tiles = Nt * Dt;
    constexpr uint32_t qcol_tiles = Qt * Dt;
    constexpr uint32_t blk2 = (blk_nt >= 2 && (Nt % 2 == 0)) ? 2 : 1;

    mm_init(cb_q, cb_k, cb_dp);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t u = 0; u < u_count; ++u) {
        // 1. S0 = Q_chunk @ K^T -> cb_dp (fp32)
        mm_keep_rhs_t<Qt, Nt, Dt, sq_sbh>(cb_q, cb_k, cb_dp);

        // 2. Per query tile-row: S = (S0 + bias) * scale, exact fp32 softmax -> cb_p (fp32)
        cb_wait_front(cb_dp, score_tiles);
        cb_reserve_back(cb_p, score_tiles);

        for (uint32_t r = 0; r < Qt; ++r) {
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

            // 2c. cb_exp = exp(cb_row - cb_max) via 23-bit minimax exp SFPU
            cb_wait_front(cb_max, 1);
            cb_reserve_back(cb_exp, Nt);
            reconfig_data_format(cb_row, cb_max);
            pack_reconfig_data_format(cb_exp);
            sub_bcast_cols_init_short(cb_row, cb_max);
            rfd4_attn_exp_init();
            for (uint32_t j = 0; j < Nt; j += blk_nt) {
                tile_regs_acquire();
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    sub_tiles_bcast_cols(cb_row, cb_max, j + t, 0, t);
                }
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    rfd4_attn_exp_f32_tile(t);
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

            // 2d. cb_sum = 1 / sum_j cb_exp[j] via systolic matmul_tiles (all 32 cols filled)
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

            // 2e. cb_p[r] = cb_exp * cb_sum
            cb_wait_front(cb_sum, 1);
            reconfig_data_format(cb_exp, cb_sum);
            pack_reconfig_data_format(cb_p);
            mul_tiles_init(cb_exp, cb_sum);
            for (uint32_t j = 0; j < Nt; j += blk_nt) {
                tile_regs_acquire();
                for (uint32_t t = 0; t < blk_nt; ++t) {
                    mul_tiles(cb_exp, cb_sum, j + t, 0, t);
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

        // 3. dV = sum_p (P_p^T @ dO_p) via dV_part^T = dO_chunk^T @ P_chunk
        transpose_block<Qt, Dt>(cb_do, cb_tr);
        if constexpr (P_WAYS == 1) {
            mm_keep<Dt, Nt, Qt, row_sbh, row_sbw, false>(cb_tr, cb_p, cb_tmp);
            cb_pop_front(cb_tr, qcol_tiles);
            transpose_block<Dt, Nt>(cb_tmp, cb_out_qkv);
            cb_pop_front(cb_tmp, col_tiles);
        } else {
            if (p_idx > 0) {
                mm_keep<Dt, Nt, Qt, row_sbh, row_sbw, false>(cb_tr, cb_p, cb_send_part);
                cb_pop_front(cb_tr, qcol_tiles);
            } else {
                mm_keep<Dt, Nt, Qt, row_sbh, row_sbw, false>(cb_tr, cb_p, cb_tmp);
                cb_pop_front(cb_tr, qcol_tiles);
                sum_peers_to_cb<col_tiles, P_WAYS>(cb_tmp, cb_peer_dv, cb_tr);
                transpose_block<Dt, Nt>(cb_tr, cb_out_qkv);
                cb_pop_front(cb_tr, col_tiles);
            }
        }

        // 4. dP = dO_chunk @ V^T -> cb_dp (fp32)
        mm_keep_rhs_t<Qt, Nt, Dt, sq_sbh>(cb_do, cb_v, cb_dp);
        cb_pop_front(cb_do, qcol_tiles);
        cb_pop_front(cb_v, col_tiles);

        // 5. Row-by-row softmax backward + scale:
        //    D = rowsum(P * dP) / rowsum(P)
        //    dS_scaled = P * (dP - D) * scale -> overwrite cb_dp (fp32) AND stream cb_dbias
        cb_wait_front(cb_p, score_tiles);
        cb_wait_front(cb_dp, score_tiles);

        for (uint32_t r = 0; r < Qt; ++r) {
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

            // 5b+5c+5d fused in 1 acquire: D = sum_j(P*dP) / sum_j(P) via systolic mm_row_sum (all 32 cols!)
            cb_wait_front(cb_row, Nt);
            cb_reserve_back(cb_max, 1);
            tile_regs_acquire();
            mm_row_sum<Nt>(cb_row, cb_scaler, 0, 0);
            mm_row_sum<Nt>(cb_p, cb_scaler, row_off, 1);
            recip_tile_init();
            recip_tile(1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_max);
            pack_tile(0, cb_max);
            tile_regs_release();
            cb_push_back(cb_max, 1);
            cb_pop_front(cb_row, Nt);

            // 5e+5f fused (zero cb_row spill!): dS_scaled = P[r] * (dP[r] - D) * scale
            cb_wait_front(cb_max, 1);
            cb_reserve_back(cb_dbias, Nt);
            for (uint32_t j = 0; j < Nt; j += blk2) {
                tile_regs_acquire();
                reconfig_data_format(cb_dp, cb_max);
                sub_tiles_init(cb_dp, cb_max);
                for (uint32_t t = 0; t < blk2; ++t) {
                    sub_tiles(cb_dp, cb_max, row_off + j + t, 0, t);  // DST[0..blk2-1] = dP - D
                }
                reconfig_data_format_srca(cb_p);
                copy_tile_to_dst_init_short(cb_p);
                for (uint32_t t = 0; t < blk2; ++t) {
                    copy_tile(cb_p, row_off + j + t, blk2 + t);       // DST[blk2..2*blk2-1] = P
                }
                mul_binary_tile_init();
                for (uint32_t t = 0; t < blk2; ++t) {
                    mul_binary_tile(t, blk2 + t, t);                  // DST[0..blk2-1] = P * (dP - D)
                }
                binop_with_scalar_tile_init();
                for (uint32_t t = 0; t < blk2; ++t) {
                    mul_unary_tile(t, scale_bits);                    // DST[0..blk2-1] = dS_scaled
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_dp);
                for (uint32_t t = 0; t < blk2; ++t) {
                    pack_tile<true>(t, cb_dp, row_off + j + t);
                }
                if constexpr (BIAS_IS_BF16) {
                    pack_reconfig_data_format(cb_dbias);
                }
                for (uint32_t t = 0; t < blk2; ++t) {
                    pack_tile<true>(t, cb_dbias, j + t);
                }
                tile_regs_release();
            }
            cb_push_back(cb_dbias, Nt);
            cb_pop_front(cb_max, 1);
        }

        cb_pop_front(cb_p, score_tiles);

        // 6. dQ_chunk = dS_scaled_chunk @ K -> cb_out_qkv (each core writes its own Qt rows of dQ)
        mm_keep<Qt, Dt, Nt, col_sbh, col_sbw, false>(cb_dp, cb_k, cb_out_qkv);
        cb_pop_front(cb_k, col_tiles);

        // 7. dK = sum_p (dS_p^T @ Q_p) via dK_part^T = Q_chunk^T @ dS_scaled_chunk
        transpose_block<Qt, Dt>(cb_q, cb_tr);
        cb_pop_front(cb_q, qcol_tiles);
        if constexpr (P_WAYS == 1) {
            mm_keep<Dt, Nt, Qt, row_sbh, row_sbw, false>(cb_tr, cb_dp, cb_tmp);
            cb_pop_front(cb_tr, qcol_tiles);
            cb_pop_front(cb_dp, score_tiles);
            transpose_block<Dt, Nt>(cb_tmp, cb_out_qkv);
            cb_pop_front(cb_tmp, col_tiles);
        } else {
            if (p_idx > 0) {
                mm_keep<Dt, Nt, Qt, row_sbh, row_sbw, false>(cb_tr, cb_dp, cb_send_part);
                cb_pop_front(cb_tr, qcol_tiles);
                cb_pop_front(cb_dp, score_tiles);
            } else {
                mm_keep<Dt, Nt, Qt, row_sbh, row_sbw, false>(cb_tr, cb_dp, cb_tmp);
                cb_pop_front(cb_tr, qcol_tiles);
                cb_pop_front(cb_dp, score_tiles);
                sum_peers_to_cb<col_tiles, P_WAYS>(cb_tmp, cb_peer_dk, cb_tr);
                transpose_block<Dt, Nt>(cb_tr, cb_out_qkv);
                cb_pop_front(cb_tr, col_tiles);
            }
        }
    }
}
