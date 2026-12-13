// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused LayerNorm (+ optional Residual Add) forward compute
// (tt_bio/rfd4/pair_trans_fused.py):
//   if DO_RES:    z_new = z + res (optionally written to cb_out_res for residual stream)
//   zn = ((z_new - mean) * rsqrt(var + eps)) * gamma + beta
// Two-pass exact fp32 statistics with CH4 4-tile DEST batching.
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

constexpr uint32_t Wt = get_compile_time_arg_val(0);
constexpr uint32_t DO_RES = get_compile_time_arg_val(1);
constexpr uint32_t WRITE_RES = get_compile_time_arg_val(2);
constexpr uint32_t DO_GAMMA = get_compile_time_arg_val(3);
constexpr uint32_t DO_BETA = get_compile_time_arg_val(4);
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(5);

constexpr uint32_t CH4 = (Wt % 4 == 0) ? 4 : ((Wt % 2 == 0) ? 2 : 1);

constexpr uint32_t cb_z = tt::CBIndex::c_0;
constexpr uint32_t cb_res = tt::CBIndex::c_1;
constexpr uint32_t cb_gamma = tt::CBIndex::c_2;
constexpr uint32_t cb_beta = tt::CBIndex::c_3;
constexpr uint32_t cb_scaler = tt::CBIndex::c_4;
constexpr uint32_t cb_eps = tt::CBIndex::c_5;
constexpr uint32_t cb_xbuf = tt::CBIndex::c_6;
constexpr uint32_t cb_mean = tt::CBIndex::c_7;
constexpr uint32_t cb_xc = tt::CBIndex::c_8;
constexpr uint32_t cb_tmp = tt::CBIndex::c_9;
constexpr uint32_t cb_var = tt::CBIndex::c_10;
constexpr uint32_t cb_rstd = tt::CBIndex::c_11;
constexpr uint32_t cb_out = tt::CBIndex::c_16;
constexpr uint32_t cb_out_res = tt::CBIndex::c_17;

ALWI void row_mean(uint32_t in, uint32_t out, bool pop) {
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
    if constexpr (MEAN_FIX != 0) {
        binop_with_scalar_tile_init();
        mul_unary_tile(0, MEAN_FIX);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    cb_push_back(out, 1);
    if (pop) {
        cb_pop_front(in, Wt);
    }
}

enum Op { SUB_COL, MUL_COL, MUL_ROW, ADD_ROW, MUL };

template <Op OP>
ALWI void stage(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    pack_reconfig_data_format(out);
    if constexpr (OP == SUB_COL) sub_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_COL) mul_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_ROW) mul_bcast_rows_init_short(a, b);
    if constexpr (OP == ADD_ROW) add_bcast_rows_init_short(a, b);
    if constexpr (OP == MUL) mul_tiles_init(a, b);
    cb_reserve_back(out, Wt);
    for (uint32_t i = 0; i < Wt; i += CH4) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < CH4; ++k) {
            if constexpr (OP == SUB_COL) sub_tiles_bcast_cols(a, b, i + k, 0, k);
            if constexpr (OP == MUL_COL) mul_tiles_bcast_cols(a, b, i + k, 0, k);
            if constexpr (OP == MUL_ROW) mul_tiles_bcast_rows(a, b, i + k, i + k, k);
            if constexpr (OP == ADD_ROW) add_tiles_bcast_rows(a, b, i + k, i + k, k);
            if constexpr (OP == MUL) mul_tiles(a, b, i + k, i + k, k);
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

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    binary_op_init_common(cb_z, cb_scaler, cb_var);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);
    if constexpr (DO_GAMMA) cb_wait_front(cb_gamma, Wt);
    if constexpr (DO_BETA) cb_wait_front(cb_beta, Wt);

    constexpr uint32_t cb_in = DO_RES ? cb_xbuf : cb_z;

    for (uint32_t r = 0; r < num_rows; ++r) {
        if constexpr (DO_RES) {
            cb_wait_front(cb_z, Wt);
            cb_wait_front(cb_res, Wt);
            reconfig_data_format(cb_z, cb_res);
            add_tiles_init(cb_z, cb_res);
            cb_reserve_back(cb_xbuf, Wt);
            if constexpr (WRITE_RES) {
                cb_reserve_back(cb_out_res, Wt);
                pack_reconfig_data_format(cb_out_res);
            } else {
                pack_reconfig_data_format(cb_xbuf);
            }
            for (uint32_t i = 0; i < Wt; i += CH4) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < CH4; ++k) {
                    add_tiles(cb_z, cb_res, i + k, i + k, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (WRITE_RES) {
                    // Both cb_out_res and cb_xbuf share output dtype (bf16/fp32), so LN
                    // normalizes the exact z_new saved for backward.
                    for (uint32_t k = 0; k < CH4; ++k) {
                        pack_tile(k, cb_out_res);
                        pack_tile(k, cb_xbuf);
                    }
                } else {
                    for (uint32_t k = 0; k < CH4; ++k) {
                        pack_tile(k, cb_xbuf);
                    }
                }
                tile_regs_release();
            }
            cb_pop_front(cb_z, Wt);
            cb_pop_front(cb_res, Wt);
            cb_push_back(cb_xbuf, Wt);
            if constexpr (WRITE_RES) {
                cb_push_back(cb_out_res, Wt);
            }
        }

        // Two-pass fp32 mean & variance
        row_mean(cb_in, cb_mean, false);
        cb_wait_front(cb_mean, 1);
        stage<SUB_COL>(cb_in, cb_mean, cb_xc);
        cb_pop_front(cb_in, Wt);
        cb_pop_front(cb_mean, 1);

        cb_wait_front(cb_xc, Wt);
        stage<MUL>(cb_xc, cb_xc, cb_tmp);
        row_mean(cb_tmp, cb_var, true);

        // rstd = rsqrt(var + eps)
        cb_wait_front(cb_var, 1);
        reconfig_data_format(cb_var, cb_eps);
        pack_reconfig_data_format(cb_rstd);
        add_tiles_init(cb_var, cb_eps);
        cb_reserve_back(cb_rstd, 1);
        tile_regs_acquire();
        add_tiles(cb_var, cb_eps, 0, 0, 0);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rstd);
        tile_regs_release();
        cb_push_back(cb_rstd, 1);
        cb_pop_front(cb_var, 1);

        // Affine normalization epilogue -> cb_out
        cb_wait_front(cb_rstd, 1);
        if constexpr (DO_GAMMA && DO_BETA) {
            stage<MUL_COL>(cb_xc, cb_rstd, cb_tmp);
            cb_pop_front(cb_xc, Wt);
            cb_pop_front(cb_rstd, 1);
            cb_wait_front(cb_tmp, Wt);
            stage<MUL_ROW>(cb_tmp, cb_gamma, cb_xc);
            cb_pop_front(cb_tmp, Wt);
            cb_wait_front(cb_xc, Wt);
            stage<ADD_ROW>(cb_xc, cb_beta, cb_out);
            cb_pop_front(cb_xc, Wt);
        } else if constexpr (DO_GAMMA) {
            stage<MUL_COL>(cb_xc, cb_rstd, cb_tmp);
            cb_pop_front(cb_xc, Wt);
            cb_pop_front(cb_rstd, 1);
            cb_wait_front(cb_tmp, Wt);
            stage<MUL_ROW>(cb_tmp, cb_gamma, cb_out);
            cb_pop_front(cb_tmp, Wt);
        } else if constexpr (DO_BETA) {
            stage<MUL_COL>(cb_xc, cb_rstd, cb_tmp);
            cb_pop_front(cb_xc, Wt);
            cb_pop_front(cb_rstd, 1);
            cb_wait_front(cb_tmp, Wt);
            stage<ADD_ROW>(cb_tmp, cb_beta, cb_out);
            cb_pop_front(cb_tmp, Wt);
        } else {
            stage<MUL_COL>(cb_xc, cb_rstd, cb_out);
            cb_pop_front(cb_xc, Wt);
            cb_pop_front(cb_rstd, 1);
        }
    }
}
