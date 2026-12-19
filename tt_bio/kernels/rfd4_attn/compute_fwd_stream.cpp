// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_attn row-streamed fused forward compute (v2, tt_bio/rfd4/attn_fused.py):
// Computes O_r = ((exp((Q_r @ K^T + bias_r [+ mask]) * scale - max) @ V) * inv_sum) per query
// tile-row r = 0..q_len-1 with K and V resident in L1 across all rows:
//   - Fuses (Q_r @ K^T) + bias_r [+ mask] * scale in DEST -> cb_row (eliminates cb_s!)
//   - Commutes inv_sum past @ V: (cb_exp @ V) * cb_sum in DEST -> cb_o (eliminates cb_p and Step 2e!)
//   - Total L1 ~248 KB at N=352 -> Qt=Nt=11 fits in 1 round on 64 cores at 336 b4 (1x K/V read, 0 pad).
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

template <uint32_t Nt>
ALWI void mm_row_sum(uint32_t in_cb, uint32_t scaler_cb, uint32_t dst_idx) {
    reconfig_data_format(scaler_cb, in_cb);
    mm_init_short(in_cb, scaler_cb, 0);
    for (uint32_t j = 0; j < Nt; ++j) {
        matmul_tiles(in_cb, scaler_cb, j, 0, dst_idx);
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t Dt = get_compile_time_arg_val(1);
    constexpr uint32_t Qt = get_compile_time_arg_val(2);
    constexpr uint32_t scale_bits = get_compile_time_arg_val(3);
    constexpr uint32_t blk_nt = get_compile_time_arg_val(4);
    constexpr uint32_t HAS_MASK = get_compile_time_arg_val(5);

    const uint32_t u_start = get_arg_val<uint32_t>(0);
    const uint32_t u_count = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_q = tt::CBIndex::c_0;
    constexpr uint32_t cb_k = tt::CBIndex::c_1;
    constexpr uint32_t cb_v = tt::CBIndex::c_2;
    constexpr uint32_t cb_bias = tt::CBIndex::c_3;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_4;
    constexpr uint32_t cb_row = tt::CBIndex::c_7;
    constexpr uint32_t cb_exp = tt::CBIndex::c_8;
    constexpr uint32_t cb_max = tt::CBIndex::c_9;
    constexpr uint32_t cb_sum = tt::CBIndex::c_10;
    constexpr uint32_t cb_mask = tt::CBIndex::c_11;
    constexpr uint32_t cb_o = tt::CBIndex::c_16;

    constexpr uint32_t nq_chunks = (Nt + Qt - 1) / Qt;
    constexpr uint32_t col_tiles = Nt * Dt;
    constexpr uint32_t blk_dt = (Dt < 4) ? Dt : 4;

    mm_init(cb_q, cb_k, cb_row);
    cb_wait_front(cb_scaler, 1);
    if constexpr (HAS_MASK == 2) {
        cb_wait_front(cb_mask, 1);
    }

    for (uint32_t u = u_start; u < u_start + u_count; ++u) {
        const uint32_t qc = u % nq_chunks;
        const uint32_t r0 = qc * Qt;
        const uint32_t q_len = (r0 + Qt <= Nt) ? Qt : (Nt - r0);

        cb_wait_front(cb_k, col_tiles);

        for (uint32_t r = 0; r < q_len; ++r) {
            // 1. Fused cb_row[0..Nt-1] = ((Q_r @ K^T) + bias_r [+ mask]) * scale (no cb_s!).
            cb_wait_front(cb_q, Dt);
            cb_wait_front(cb_bias, Nt);
            if constexpr (HAS_MASK == 1) {
                cb_wait_front(cb_mask, Nt);
            }
            cb_reserve_back(cb_row, Nt);
            pack_reconfig_data_format(cb_row);

            for (uint32_t j = 0; j < Nt; j += blk_nt) {
                const uint32_t m = (Nt - j < blk_nt) ? (Nt - j) : blk_nt;
                tile_regs_acquire();
                reconfig_data_format(cb_k, cb_q);
                mm_init_short(cb_q, cb_k, 1 /*transpose*/);
                for (uint32_t t = 0; t < m; ++t) {
                    const uint32_t k_off = (j + t) * Dt;
                    for (uint32_t kk = 0; kk < Dt; ++kk) {
                        matmul_tiles(cb_q, cb_k, kk, k_off + kk, t);
                    }
                }
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_bias);
                reconfig_data_format_srcb(cb_bias);
                for (uint32_t t = 0; t < m; ++t) {
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                        cb_bias, j + t, t);
                }
                if constexpr (HAS_MASK == 1) {
                    binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                        cb_mask);
                    reconfig_data_format_srcb(cb_mask);
                    for (uint32_t t = 0; t < m; ++t) {
                        binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                            cb_mask, j + t, t);
                    }
                } else if constexpr (HAS_MASK == 2) {
                    if (j + m == Nt) {
                        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD,
                                                     EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_mask);
                        reconfig_data_format_srcb(cb_mask);
                        binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                            cb_mask, 0, m - 1);
                    }
                }
                binop_with_scalar_tile_init();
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
            cb_pop_front(cb_q, Dt);
            cb_pop_front(cb_bias, Nt);
            if constexpr (HAS_MASK == 1) {
                cb_pop_front(cb_mask, Nt);
            }

            // 2. cb_max = max_j cb_row[j]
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

            // 3. cb_exp = exp(cb_row - cb_max) via 23-bit minimax exp SFPU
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

            // 4. cb_sum = 1 / sum_j cb_exp[j] via systolic matmul_tiles (all 32 cols filled)
            cb_wait_front(cb_exp, Nt);
            cb_reserve_back(cb_sum, 1);
            tile_regs_acquire();
            mm_row_sum<Nt>(cb_exp, cb_scaler, 0);
            recip_tile_init();
            recip_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_sum);
            pack_tile(0, cb_sum);
            tile_regs_release();
            cb_push_back(cb_sum, 1);

            // 5. Fused O_r = (cb_exp @ V) * cb_sum -> cb_o (eliminates cb_p and Step 2e!)
            if (r == 0) {
                cb_wait_front(cb_v, col_tiles);
            }
            cb_wait_front(cb_sum, 1);
            cb_reserve_back(cb_o, Dt);
            pack_reconfig_data_format(cb_o);
            for (uint32_t d0 = 0; d0 < Dt; d0 += blk_dt) {
                const uint32_t dm = (Dt - d0 < blk_dt) ? (Dt - d0) : blk_dt;
                tile_regs_acquire();
                reconfig_data_format(cb_v, cb_exp);
                mm_block_init_short(cb_exp, cb_v, 0 /*transpose*/, dm /*ct_dim*/, 1 /*rt_dim*/, 1 /*kt_dim*/);
                for (uint32_t j = 0; j < Nt; ++j) {
                    matmul_block(cb_exp, cb_v, j, j * Dt + d0, 0, 0, dm, 1, 1);
                }
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_sum);
                reconfig_data_format_srcb(cb_sum);
                for (uint32_t d = 0; d < dm; ++d) {
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                        cb_sum, 0, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < dm; ++d) {
                    pack_tile(d, cb_o);
                }
                tile_regs_release();
            }
            cb_push_back(cb_o, Dt);
            cb_pop_front(cb_exp, Nt);
            cb_pop_front(cb_sum, 1);
        }

        cb_pop_front(cb_k, col_tiles);
        cb_pop_front(cb_v, col_tiles);
    }
    if constexpr (HAS_MASK == 2) {
        cb_pop_front(cb_mask, 1);
    }
}
