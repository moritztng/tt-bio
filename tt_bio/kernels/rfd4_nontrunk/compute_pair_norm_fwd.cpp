// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused RFD4 PairBuilder double-RMSNorm + AdaLN forward compute
// (tt_bio/rfd4/nontrunk_fused.py):
//   r1 = rsqrt(mean(x^2) + e1);  n1 = x * r1;  a = n1 * lnw
//   r2 = rsqrt(mean(a^2) + e2);  bb = a * r2;  z = bb * gamma + beta
#include <cstdint>

#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

#include "../common/rne_bf16.hpp"

constexpr uint32_t Wt = get_compile_time_arg_val(0);
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(1);
constexpr uint32_t EPS1_BITS = get_compile_time_arg_val(2);
constexpr uint32_t EPS2_BITS = get_compile_time_arg_val(3);
constexpr uint32_t OUT_BF16 = get_compile_time_arg_val(4);

constexpr uint32_t CH4 = (Wt % 4 == 0) ? 4 : ((Wt % 2 == 0) ? 2 : 1);

constexpr uint32_t cb_x = tt::CBIndex::c_0;
constexpr uint32_t cb_lnw = tt::CBIndex::c_1;
constexpr uint32_t cb_gam = tt::CBIndex::c_2;
constexpr uint32_t cb_bet = tt::CBIndex::c_3;
constexpr uint32_t cb_scaler = tt::CBIndex::c_4;
constexpr uint32_t cb_sq = tt::CBIndex::c_5;
constexpr uint32_t cb_stat = tt::CBIndex::c_6;
constexpr uint32_t cb_tmp = tt::CBIndex::c_7;
constexpr uint32_t cb_a = tt::CBIndex::c_8;
constexpr uint32_t cb_out = tt::CBIndex::c_16;

enum Op { MUL, MUL_COL, MUL_ROW, ADD_ROW };

template <Op OP, bool RNE_OUT = false>
ALWI void stage(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    pack_reconfig_data_format(out);
    if constexpr (OP == MUL) mul_tiles_init(a, b);
    if constexpr (OP == MUL_COL) mul_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_ROW) mul_bcast_rows_init_short(a, b);
    if constexpr (OP == ADD_ROW) add_bcast_rows_init_short(a, b);
    cb_reserve_back(out, Wt);
    for (uint32_t i = 0; i < Wt; i += CH4) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < CH4; ++k) {
            if constexpr (OP == MUL) mul_tiles(a, b, i + k, i + k, k);
            if constexpr (OP == MUL_COL) mul_tiles_bcast_cols(a, b, i + k, 0, k);
            if constexpr (OP == MUL_ROW) mul_tiles_bcast_rows(a, b, i + k, i + k, k);
            if constexpr (OP == ADD_ROW) add_tiles_bcast_rows(a, b, i + k, i + k, k);
        }
        if constexpr (RNE_OUT) {
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
            for (uint32_t k = 0; k < CH4; ++k) {
                MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                    ckernel::sfpu::rne_bf16_in_place<false>, k, static_cast<int>(VectorMode::RC))));
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH4; ++k) {
            pack_tile(k, out);
        }
        tile_regs_release();
    }
    cb_push_back(out, Wt);
}

template <uint32_t EPS_BITS>
ALWI void row_mean_rsqrt(uint32_t in, uint32_t out) {
    reconfig_data_format(in, cb_scaler);
    pack_reconfig_data_format(out);
    cb_wait_front(in, Wt);
    cb_reserve_back(out, 1);
    tile_regs_acquire();
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(in, cb_scaler, out);
    for (uint32_t i = 0; i < Wt; ++i) {
        reduce_tile<REDUCE_OP, REDUCE_DIM, true>(in, cb_scaler, i, 0, 0);
    }
    reduce_uninit<true>();
    binop_with_scalar_tile_init();
    if constexpr (MEAN_FIX != 0) {
        mul_unary_tile(0, MEAN_FIX);
    }
    add_unary_tile(0, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    cb_push_back(out, 1);
    cb_pop_front(in, Wt);
}

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    if (num_rows == 0) {
        return;
    }

    binary_op_init_common(cb_x, cb_x, cb_sq);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_lnw, Wt);
    cb_wait_front(cb_gam, Wt);
    cb_wait_front(cb_bet, Wt);

    for (uint32_t r = 0; r < num_rows; ++r) {
        cb_wait_front(cb_x, Wt);

        // RMSNorm 1: r1 = rsqrt(mean(x^2) + e1), n1 = x * r1, a = n1 * lnw
        stage<MUL>(cb_x, cb_x, cb_sq);
        row_mean_rsqrt<EPS1_BITS>(cb_sq, cb_stat);
        cb_wait_front(cb_stat, 1);
        stage<MUL_COL>(cb_x, cb_stat, cb_tmp);
        cb_pop_front(cb_x, Wt);
        cb_pop_front(cb_stat, 1);

        cb_wait_front(cb_tmp, Wt);
        stage<MUL_ROW>(cb_tmp, cb_lnw, cb_a);
        cb_pop_front(cb_tmp, Wt);

        // RMSNorm 2: r2 = rsqrt(mean(a^2) + e2), bb = a * r2, z = bb * gamma + beta
        cb_wait_front(cb_a, Wt);
        stage<MUL>(cb_a, cb_a, cb_sq);
        row_mean_rsqrt<EPS2_BITS>(cb_sq, cb_stat);
        cb_wait_front(cb_stat, 1);
        stage<MUL_COL>(cb_a, cb_stat, cb_tmp);
        cb_pop_front(cb_a, Wt);
        cb_pop_front(cb_stat, 1);

        cb_wait_front(cb_tmp, Wt);
        stage<MUL_ROW>(cb_tmp, cb_gam, cb_a);
        cb_pop_front(cb_tmp, Wt);

        cb_wait_front(cb_a, Wt);
        stage<ADD_ROW, (OUT_BF16 != 0)>(cb_a, cb_bet, cb_out);
        cb_pop_front(cb_a, Wt);
    }

    cb_pop_front(cb_lnw, Wt);
    cb_pop_front(cb_gam, Wt);
    cb_pop_front(cb_bet, Wt);
    cb_pop_front(cb_scaler, 1);
}
