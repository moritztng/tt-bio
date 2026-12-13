// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication fused (out_norm_bw + move_fwd) compute.
// Exact fp32 LayerNorm backward running all stages at CH4 on the FPU matrix engine via
// binary_dest_reuse_tiles (zero SFPU binary ops, no cb_ones, no UnpackToDestFp32 needed).
// At exit (DO_W=1), performs local col_sum followed by 0/1/2 cross-core tree col_sum stages.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t Ct = get_compile_time_arg_val(0);
constexpr uint32_t DO_W = get_compile_time_arg_val(1);
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(2);
constexpr uint32_t P2_BITS = get_compile_time_arg_val(3);
constexpr uint32_t CH4 = (Ct % 4 == 0) ? 4 : ((Ct % 2 == 0) ? 2 : 1);

// cb_norm (10) is reused as cb_x before norm is computed (strictly disjoint lifetimes).
constexpr uint32_t cb_in = 0, cb_g = 1, cb_gamma = 2, cb_scaler = 3, cb_eps = 4,
                   cb_mean = 5, cb_xc = 6, cb_tmp = 7, cb_var = 8, cb_rstd = 9,
                   cb_norm = 10, cb_x = 10, cb_a = 12, cb_b = 13,
                   cb_dx = 15, cb_out = 16, cb_acc_gn = 17, cb_acc_b = 18, cb_wo_gn = 20;

ALWI void row_mean_fp32(uint32_t in, uint32_t out, bool pop) {
    reconfig_data_format(in, cb_scaler);
    pack_reconfig_data_format(out);
    cb_wait_front(in, Ct);
    cb_reserve_back(out, 1);
    tile_regs_acquire();
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(in, cb_scaler, out);
    for (uint32_t i = 0; i < Ct; ++i) reduce_tile<REDUCE_OP, REDUCE_DIM, true>(in, cb_scaler, i, 0, 0);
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
    if (pop) cb_pop_front(in, Ct);
}

enum Op { SUB_COL, MUL_COL, MUL_ROW, MUL, ADD, COPY };

template <Op OP, bool RECONFIG = true>
ALWI void stage(uint32_t a, uint32_t b, uint32_t out) {
    if constexpr (RECONFIG) {
        reconfig_data_format(a, b);
        pack_reconfig_data_format(out);
    }
    if constexpr (OP == SUB_COL) sub_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_COL) mul_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_ROW) mul_bcast_rows_init_short(a, b);
    if constexpr (OP == MUL) mul_tiles_init(a, b);
    if constexpr (OP == ADD) add_tiles_init(a, b);
    if constexpr (OP == COPY) copy_tile_to_dst_init_short(a);
    cb_reserve_back(out, Ct);
    for (uint32_t i = 0; i < Ct; i += CH4) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < CH4; ++k) {
            if constexpr (OP == SUB_COL) sub_tiles_bcast_cols(a, b, i + k, 0, k);
            if constexpr (OP == MUL_COL) mul_tiles_bcast_cols(a, b, i + k, 0, k);
            if constexpr (OP == MUL_ROW) mul_tiles_bcast_rows(a, b, i + k, i + k, k);
            if constexpr (OP == MUL) mul_tiles(a, b, i + k, i + k, k);
            if constexpr (OP == ADD) add_tiles(a, b, i + k, i + k, k);
            if constexpr (OP == COPY) copy_tile(a, i + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH4; ++k) pack_tile(k, out);
        tile_regs_release();
    }
    cb_push_back(out, Ct);
}

ALWI void fuse_acc_gn_ch4() {
    pack_reconfig_data_format(cb_acc_gn);
    cb_reserve_back(cb_acc_gn, Ct);
    for (uint32_t i = 0; i < Ct; i += CH4) {
        tile_regs_acquire();
        reconfig_data_format(cb_g, cb_norm);
        mul_tiles_init(cb_g, cb_norm);
        for (uint32_t k = 0; k < CH4; ++k) mul_tiles(cb_g, cb_norm, i + k, i + k, k);
        reconfig_data_format_srca(cb_acc_gn);
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_acc_gn);
        for (uint32_t k = 0; k < CH4; ++k) {
            binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_acc_gn, i + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH4; ++k) pack_tile(k, cb_acc_gn);
        tile_regs_release();
    }
    cb_push_back(cb_acc_gn, Ct);
}

ALWI void col_sum(uint32_t in, uint32_t out) {
    reconfig_data_format(in, cb_scaler);
    pack_reconfig_data_format(out);
    cb_reserve_back(out, Ct);
    for (uint32_t i = 0; i < Ct; i += CH4) {
        tile_regs_acquire();
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(in, cb_scaler, out);
        for (uint32_t k = 0; k < CH4; ++k) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(in, cb_scaler, i + k, 0, k);
        }
        reduce_uninit<true>();
        binop_with_scalar_tile_init();
        for (uint32_t k = 0; k < CH4; ++k) mul_unary_tile(k, P2_BITS);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH4; ++k) pack_tile(k, out);
        tile_regs_release();
    }
    cb_push_back(out, Ct);
}

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    const uint32_t num_red_stages = DO_W ? get_arg_val<uint32_t>(1) : 0u;
    if (num_rows == 0) {
        return;
    }

    binary_op_init_common(cb_x, cb_scaler, cb_var);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);
    cb_wait_front(cb_gamma, Ct);

    for (uint32_t r = 0; r < num_rows; ++r) {
        // 1. x = transpose_wh(cb_in [bf16]) -> fp32 cb_x
        cb_wait_front(cb_in, Ct);
        reconfig_data_format_srca(cb_in);
        pack_reconfig_data_format(cb_x);
        transpose_wh_init_short(cb_in);
        cb_reserve_back(cb_x, Ct);
        for (uint32_t i = 0; i < Ct; i += CH4) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < CH4; ++k) transpose_wh_tile(cb_in, i + k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < CH4; ++k) pack_tile(k, cb_x);
            tile_regs_release();
        }
        cb_push_back(cb_x, Ct);
        cb_pop_front(cb_in, Ct);

        // 2. mean = row_mean(x)
        row_mean_fp32(cb_x, cb_mean, false);

        // 3. CH4 FPU: xc = x - mean -> cb_xc; sq = xc * xc -> cb_tmp
        cb_wait_front(cb_mean, 1);
        stage<SUB_COL>(cb_x, cb_mean, cb_xc);
        cb_pop_front(cb_x, Ct);
        cb_pop_front(cb_mean, 1);
        cb_wait_front(cb_xc, Ct);
        stage<MUL, false>(cb_xc, cb_xc, cb_tmp);

        // 4. var = row_mean(sq), rstd = rsqrt(var + eps)
        row_mean_fp32(cb_tmp, cb_var, true);
        cb_wait_front(cb_var, 1);
        reconfig_data_format(cb_var, cb_eps);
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

        // 5. norm = xc * rstd -> cb_norm (reusing freed cb_x slot)
        cb_wait_front(cb_rstd, 1);
        stage<MUL_COL, false>(cb_xc, cb_rstd, cb_norm);
        cb_pop_front(cb_xc, Ct);

        // 6. Optional dgamma/dbeta accumulation (CH4 FPU) + dn = g * gamma -> cb_xc
        cb_wait_front(cb_g, Ct);
        if constexpr (DO_W) {
            cb_wait_front(cb_norm, Ct);
            if (r == 0) {
                stage<MUL>(cb_g, cb_norm, cb_acc_gn);
                stage<COPY>(cb_g, cb_g, cb_acc_b);
            } else {
                cb_wait_front(cb_acc_gn, Ct);
                fuse_acc_gn_ch4();
                cb_pop_front(cb_acc_gn, Ct);
                cb_wait_front(cb_acc_b, Ct);
                stage<ADD>(cb_acc_b, cb_g, cb_acc_b);
                cb_pop_front(cb_acc_b, Ct);
            }
        }
        stage<MUL_ROW>(cb_g, cb_gamma, cb_xc);
        cb_pop_front(cb_g, Ct);

        // 7. a = row_mean(dn), b = row_mean(dn * norm)
        row_mean_fp32(cb_xc, cb_a, false);
        cb_wait_front(cb_norm, Ct);
        reconfig_data_format(cb_xc, cb_norm);
        stage<MUL, false>(cb_xc, cb_norm, cb_tmp);
        row_mean_fp32(cb_tmp, cb_b, true);

        // 8. CH4 FPU: dx = ((dn - a) - norm * b) * rstd -> bf16 cb_dx
        cb_wait_front(cb_a, 1);
        cb_wait_front(cb_b, 1);
        reconfig_data_format(cb_norm, cb_b);
        stage<MUL_COL, false>(cb_norm, cb_b, cb_tmp);
        cb_pop_front(cb_norm, Ct);
        cb_pop_front(cb_b, 1);

        cb_wait_front(cb_tmp, Ct);
        cb_reserve_back(cb_norm, Ct);
        for (uint32_t i = 0; i < Ct; i += CH4) {
            tile_regs_acquire();
            sub_bcast_cols_init_short(cb_xc, cb_a);
            for (uint32_t k = 0; k < CH4; ++k) sub_tiles_bcast_cols(cb_xc, cb_a, i + k, 0, k);
            binary_dest_reuse_tiles_init<ELWSUB, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_tmp);
            for (uint32_t k = 0; k < CH4; ++k) {
                binary_dest_reuse_tiles<ELWSUB, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_tmp, i + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < CH4; ++k) pack_tile(k, cb_norm);
            tile_regs_release();
        }
        cb_push_back(cb_norm, Ct);
        cb_pop_front(cb_xc, Ct);
        cb_pop_front(cb_a, 1);
        cb_pop_front(cb_tmp, Ct);

        cb_wait_front(cb_norm, Ct);
        pack_reconfig_data_format(cb_dx);
        stage<MUL_COL, false>(cb_norm, cb_rstd, cb_dx);
        cb_pop_front(cb_norm, Ct);
        cb_pop_front(cb_rstd, 1);

        // 9. Emit transpose_wh(dx) -> bf16 cb_out
        cb_wait_front(cb_dx, Ct);
        reconfig_data_format_srca(cb_dx);
        transpose_wh_init_short(cb_dx);
        cb_reserve_back(cb_out, Ct);
        for (uint32_t i = 0; i < Ct; i += CH4) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < CH4; ++k) transpose_wh_tile(cb_dx, i + k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < CH4; ++k) pack_tile(k, cb_out);
            tile_regs_release();
        }
        cb_push_back(cb_out, Ct);
        cb_pop_front(cb_dx, Ct);
    }

    if constexpr (DO_W) {
        cb_wait_front(cb_acc_gn, Ct);
        col_sum(cb_acc_gn, cb_wo_gn);
        cb_pop_front(cb_acc_gn, Ct);
        cb_wait_front(cb_acc_b, Ct);
        col_sum(cb_acc_b, cb_wo_gn);
        cb_pop_front(cb_acc_b, Ct);
        for (uint32_t s = 0; s < num_red_stages; ++s) {
            cb_wait_front(cb_xc, Ct);
            col_sum(cb_xc, cb_wo_gn);
            cb_pop_front(cb_xc, Ct);
            cb_wait_front(cb_tmp, Ct);
            col_sum(cb_tmp, cb_wo_gn);
            cb_pop_front(cb_tmp, Ct);
        }
    }
}
