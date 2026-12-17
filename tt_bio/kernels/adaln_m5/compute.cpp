// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// adaln_m5 compute (tt_bio/adaln_m5.py): FPU-fused AdaLN (`shift + LN(x, eps) * scale`) over fp32
// inputs with scale and shift kept resident in L1 across all M_LOOP samples of each token row tile.
//   1. mean = reduce_row(x, 1.0) * (1/K) in fp32 DEST
//   2. xc = x - mean, tmp = xc^2 in one DEST pass (2 tiles per acquire)
//   3. rstd = rsqrt(reduce_row(tmp, 1.0) * (1/K) + eps) in fp32 DEST
//   4. out = round_bf16_rne((xc * rstd) * scale + shift) in-DEST via binary_dest_reuse_tiles (BLK=4)
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "../trimul_gin_moved/sigmoid_poly.hpp"

constexpr uint32_t KT = get_compile_time_arg_val(0);
constexpr uint32_t INV_K = get_compile_time_arg_val(1);     // fp32 bits of 1 / (KT * 32)
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(2);  // fp32 bits of eps
constexpr uint32_t OUT_BF16 = get_compile_time_arg_val(3);
constexpr uint32_t M_LOOP = get_compile_time_arg_val(4);
constexpr uint32_t BLK = get_compile_time_arg_val(5);

constexpr uint32_t cb_x = tt::CBIndex::c_0;
constexpr uint32_t cb_g = tt::CBIndex::c_1;
constexpr uint32_t cb_b = tt::CBIndex::c_2;
constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
constexpr uint32_t cb_mean = tt::CBIndex::c_5;
constexpr uint32_t cb_rstd = tt::CBIndex::c_7;
constexpr uint32_t cb_out = tt::CBIndex::c_16;
constexpr uint32_t cb_xc = tt::CBIndex::c_24;
constexpr uint32_t cb_tmp = tt::CBIndex::c_25;

void kernel_main() {
    const uint32_t nr = get_arg_val<uint32_t>(0);
    binary_op_init_common(cb_x, cb_scaler, cb_mean);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t r = 0; r < nr; ++r) {
        for (uint32_t s = 0; s < M_LOOP; ++s) {
            // 1. Row mean: reduce_tile with exact 1.0 scaler, then exact fp32 * (1/K).
            cb_wait_front(cb_x, KT);
            reconfig_data_format(cb_x, cb_scaler);
            pack_reconfig_data_format(cb_mean);
            cb_reserve_back(cb_mean, 1);
            tile_regs_acquire();
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_x, cb_scaler, cb_mean);
            for (uint32_t k = 0; k < KT; ++k) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_x, cb_scaler, k, 0, 0);
            }
            reduce_uninit<true>(cb_x);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, INV_K);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_mean);
            tile_regs_release();
            cb_push_back(cb_mean, 1);

            // 2. Center and square in one pass (2 tiles -> 4 fp32 DEST slots per acquire).
            cb_wait_front(cb_mean, 1);
            reconfig_data_format(cb_x, cb_mean);
            pack_reconfig_data_format(cb_xc);
            cb_reserve_back(cb_xc, KT);
            cb_reserve_back(cb_tmp, KT);
            for (uint32_t i0 = 0; i0 < KT; i0 += 2) {
                const uint32_t n = (KT - i0 < 2) ? (KT - i0) : 2;
                tile_regs_acquire();
                sub_bcast_cols_init_short(cb_x, cb_mean);
                for (uint32_t j = 0; j < n; ++j) {
                    sub_tiles_bcast_cols(cb_x, cb_mean, i0 + j, 0, j);
                    sub_tiles_bcast_cols(cb_x, cb_mean, i0 + j, 0, 2 + j);
                }
                square_tile_init();
                for (uint32_t j = 0; j < n; ++j) {
                    square_tile(2 + j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_xc);
                for (uint32_t j = 0; j < n; ++j) pack_tile(2 + j, cb_tmp);
                tile_regs_release();
            }
            cb_push_back(cb_xc, KT);
            cb_push_back(cb_tmp, KT);
            cb_pop_front(cb_x, KT);
            cb_pop_front(cb_mean, 1);

            // 3. Variance + rstd in one DEST acquire (no cb_var round-trip).
            cb_wait_front(cb_tmp, KT);
            reconfig_data_format(cb_tmp, cb_scaler);
            pack_reconfig_data_format(cb_rstd);
            cb_reserve_back(cb_rstd, 1);
            tile_regs_acquire();
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_scaler, cb_rstd);
            for (uint32_t k = 0; k < KT; ++k) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_scaler, k, 0, 0);
            }
            reduce_uninit<true>(cb_tmp);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, INV_K);
            add_unary_tile(0, EPS_BITS);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_rstd);
            tile_regs_release();
            cb_push_back(cb_rstd, 1);
            cb_pop_front(cb_tmp, KT);

            // 4. Fused modulate + pack in DEST: ((xc * rstd) * scale + shift) -> cb_out.
            if (s == 0) {
                cb_wait_front(cb_g, KT);
                cb_wait_front(cb_b, KT);
            }
            cb_wait_front(cb_xc, KT);
            cb_wait_front(cb_rstd, 1);
            pack_reconfig_data_format(cb_out);
            for (uint32_t i0 = 0; i0 < KT; i0 += BLK) {
                const uint32_t n = (KT - i0 < BLK) ? (KT - i0) : BLK;
                cb_reserve_back(cb_out, n);
                tile_regs_acquire();
                reconfig_data_format(cb_xc, cb_rstd);
                mul_bcast_cols_init_short(cb_xc, cb_rstd);
                for (uint32_t j = 0; j < n; ++j) {
                    mul_tiles_bcast_cols(cb_xc, cb_rstd, i0 + j, 0, j);
                }
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g);
                reconfig_data_format_srcb(cb_g);
                for (uint32_t j = 0; j < n; ++j) {
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                        cb_g, i0 + j, j);
                }
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_b);
                reconfig_data_format_srcb(cb_b);
                for (uint32_t j = 0; j < n; ++j) {
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                        cb_b, i0 + j, j);
                }
                if constexpr (OUT_BF16) {
                    for (uint32_t j = 0; j < n; ++j) round_bf16_rne_tile(j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, n);
            }
            cb_pop_front(cb_xc, KT);
            cb_pop_front(cb_rstd, 1);
            if (s + 1 == M_LOOP) {
                cb_pop_front(cb_g, KT);
                cb_pop_front(cb_b, KT);
            }
        }
    }
}
