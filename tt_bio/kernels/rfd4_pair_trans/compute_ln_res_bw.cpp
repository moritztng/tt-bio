// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused LayerNorm + Residual-Grad backward compute with CH2 fused acc_gn / dx_numer
// and in-kernel cross-core hardware REDUCE_COL (tt_bio/rfd4/pair_trans_fused.py):
//   dx = (dn - mean(dn) - norm * mean(dn * norm)) * rstd
//   if DO_RES: out = dx + g_res (fused in fp32 DEST, eliminating separate ttnn.add DRAM pass!)
//   if DO_W:   accumulates exact fp32 dgamma/dbeta and reduces across cores in-kernel.
#include <cstdint>

#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t Wt = get_compile_time_arg_val(0);
constexpr uint32_t DO_GAMMA = get_compile_time_arg_val(1);
constexpr uint32_t DO_W = get_compile_time_arg_val(2);
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(3);
constexpr uint32_t DO_BETA = get_compile_time_arg_val(4);
constexpr uint32_t P2_BITS = get_compile_time_arg_val(5);
constexpr uint32_t DO_RES = get_compile_time_arg_val(6);
constexpr uint32_t IN_KERNEL_RED = get_compile_time_arg_val(7);
constexpr uint32_t N_RED_CORES = get_compile_time_arg_val(8);
constexpr uint32_t N_RED_TILES = get_compile_time_arg_val(9);
constexpr uint32_t ROUNDS = get_compile_time_arg_val(10);

constexpr uint32_t CH4 = (Wt % 4 == 0) ? 4 : ((Wt % 2 == 0) ? 2 : 1);
constexpr uint32_t CH2 = (Wt % 2 == 0) ? 2 : 1;

constexpr uint32_t cb_x = tt::CBIndex::c_0;
constexpr uint32_t cb_g = tt::CBIndex::c_1;
constexpr uint32_t cb_gamma = tt::CBIndex::c_2;
constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
constexpr uint32_t cb_eps = tt::CBIndex::c_4;
constexpr uint32_t cb_mean = tt::CBIndex::c_5;
constexpr uint32_t cb_xc = tt::CBIndex::c_6;
constexpr uint32_t cb_tmp = tt::CBIndex::c_7;
constexpr uint32_t cb_var = tt::CBIndex::c_8;
constexpr uint32_t cb_rstd = tt::CBIndex::c_9;
constexpr uint32_t cb_norm = tt::CBIndex::c_10;
constexpr uint32_t cb_gres = tt::CBIndex::c_11;
constexpr uint32_t cb_a = tt::CBIndex::c_12;
constexpr uint32_t cb_b = tt::CBIndex::c_13;
constexpr uint32_t cb_t = tt::CBIndex::c_14;
constexpr uint32_t cb_out = tt::CBIndex::c_16;
constexpr uint32_t cb_acc_gn = tt::CBIndex::c_17;
constexpr uint32_t cb_acc_b = tt::CBIndex::c_18;
constexpr uint32_t cb_wo_gn = tt::CBIndex::c_20;
constexpr uint32_t cb_red_gn = tt::CBIndex::c_21;
constexpr uint32_t cb_red_b = tt::CBIndex::c_22;
constexpr uint32_t cb_red_out = tt::CBIndex::c_23;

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

enum Op { SUB_COL, MUL_COL, MUL_ROW, MUL, ADD, COPY, SUB };

template <Op OP>
ALWI void stage(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    pack_reconfig_data_format(out);
    if constexpr (OP == SUB_COL) sub_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_COL) mul_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_ROW) mul_bcast_rows_init_short(a, b);
    if constexpr (OP == MUL) mul_tiles_init(a, b);
    if constexpr (OP == ADD) add_tiles_init(a, b);
    if constexpr (OP == SUB) sub_tiles_init(a, b);
    if constexpr (OP == COPY) copy_tile_to_dst_init_short(a);
    cb_reserve_back(out, Wt);
    for (uint32_t i = 0; i < Wt; i += CH4) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < CH4; ++k) {
            if constexpr (OP == SUB_COL) sub_tiles_bcast_cols(a, b, i + k, 0, k);
            if constexpr (OP == MUL_COL) mul_tiles_bcast_cols(a, b, i + k, 0, k);
            if constexpr (OP == MUL_ROW) mul_tiles_bcast_rows(a, b, i + k, i + k, k);
            if constexpr (OP == MUL) mul_tiles(a, b, i + k, i + k, k);
            if constexpr (OP == ADD) add_tiles(a, b, i + k, i + k, k);
            if constexpr (OP == SUB) sub_tiles(a, b, i + k, i + k, k);
            if constexpr (OP == COPY) copy_tile(a, i + k, k);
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

ALWI void fuse_acc_gn() {
    pack_reconfig_data_format(cb_acc_gn);
    cb_reserve_back(cb_acc_gn, Wt);
    for (uint32_t i = 0; i < Wt; i += CH2) {
        tile_regs_acquire();
        reconfig_data_format(cb_g, cb_norm);
        mul_tiles_init(cb_g, cb_norm);
        for (uint32_t k = 0; k < CH2; ++k) {
            mul_tiles(cb_g, cb_norm, i + k, i + k, k);
        }
        reconfig_data_format_srca(cb_acc_gn);
        copy_tile_to_dst_init_short(cb_acc_gn);
        for (uint32_t k = 0; k < CH2; ++k) {
            copy_tile(cb_acc_gn, i + k, CH2 + k);
        }
        add_binary_tile_init();
        for (uint32_t k = 0; k < CH2; ++k) {
            add_binary_tile(k, CH2 + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH2; ++k) {
            pack_tile(k, cb_acc_gn);
        }
        tile_regs_release();
    }
    cb_push_back(cb_acc_gn, Wt);
}

template <uint32_t dn_id, uint32_t out_cb>
ALWI void fuse_dx_numer() {
    pack_reconfig_data_format(out_cb);
    cb_reserve_back(out_cb, Wt);
    for (uint32_t i = 0; i < Wt; i += CH2) {
        tile_regs_acquire();
        reconfig_data_format(dn_id, cb_a);
        sub_bcast_cols_init_short(dn_id, cb_a);
        for (uint32_t k = 0; k < CH2; ++k) {
            sub_tiles_bcast_cols(dn_id, cb_a, i + k, 0, k);
        }
        reconfig_data_format(cb_norm, cb_b);
        mul_bcast_cols_init_short(cb_norm, cb_b);
        for (uint32_t k = 0; k < CH2; ++k) {
            mul_tiles_bcast_cols(cb_norm, cb_b, i + k, 0, CH2 + k);
        }
        sub_binary_tile_init();
        for (uint32_t k = 0; k < CH2; ++k) {
            sub_binary_tile(k, CH2 + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH2; ++k) {
            pack_tile(k, out_cb);
        }
        tile_regs_release();
    }
    cb_push_back(out_cb, Wt);
}

ALWI void col_sum(uint32_t in, uint32_t out) {
    reconfig_data_format(in, cb_scaler);
    pack_reconfig_data_format(out);
    cb_reserve_back(out, Wt);
    for (uint32_t i = 0; i < Wt; i += CH4) {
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
    cb_push_back(out, Wt);
}

ALWI void reduce_core_partials(uint32_t in_cb, uint32_t core) {
    cb_wait_front(in_cb, ROUNDS * N_RED_TILES);
    reconfig_data_format(in_cb, cb_scaler);
    pack_reconfig_data_format(cb_red_out);
    for (uint32_t slot = 0; slot < ROUNDS; ++slot) {
        const uint32_t j = core + slot * N_RED_CORES;
        if (j < Wt) {
            cb_reserve_back(cb_red_out, 1);
            tile_regs_acquire();
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(in_cb, cb_scaler, cb_red_out);
            const uint32_t base = slot * N_RED_TILES;
            for (uint32_t t = 0; t < N_RED_TILES; ++t) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(in_cb, cb_scaler, base + t, 0, 0);
            }
            reduce_uninit<true>();
            binop_with_scalar_tile_init();
            mul_unary_tile(0, P2_BITS);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_red_out);
            tile_regs_release();
            cb_push_back(cb_red_out, 1);
        }
    }
    cb_pop_front(in_cb, ROUNDS * N_RED_TILES);
}

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    const uint32_t core = (DO_W && IN_KERNEL_RED) ? get_arg_val<uint32_t>(1) : 0;
    binary_op_init_common(cb_x, cb_scaler, cb_var);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);
    if constexpr (DO_GAMMA) cb_wait_front(cb_gamma, Wt);

    for (uint32_t r = 0; r < num_rows; ++r) {
        row_mean(cb_x, cb_mean, false);
        cb_wait_front(cb_mean, 1);
        stage<SUB_COL>(cb_x, cb_mean, cb_xc);
        cb_pop_front(cb_x, Wt);
        cb_pop_front(cb_mean, 1);
        cb_wait_front(cb_xc, Wt);
        stage<MUL>(cb_xc, cb_xc, cb_tmp);
        row_mean(cb_tmp, cb_var, true);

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

        cb_wait_front(cb_rstd, 1);
        stage<MUL_COL>(cb_xc, cb_rstd, cb_norm);
        cb_pop_front(cb_xc, Wt);

        cb_wait_front(cb_g, Wt);
        if constexpr (DO_W) {
            cb_wait_front(cb_norm, Wt);
            if (r == 0) {
                stage<MUL>(cb_g, cb_norm, cb_acc_gn);
                if constexpr (DO_BETA) stage<COPY>(cb_g, cb_g, cb_acc_b);
            } else {
                cb_wait_front(cb_acc_gn, Wt);
                fuse_acc_gn();
                cb_pop_front(cb_acc_gn, Wt);
                if constexpr (DO_BETA) {
                    cb_wait_front(cb_acc_b, Wt);
                    stage<ADD>(cb_acc_b, cb_g, cb_acc_b);
                    cb_pop_front(cb_acc_b, Wt);
                }
            }
        }

        constexpr uint32_t dn = DO_GAMMA ? cb_xc : cb_g;
        if constexpr (DO_GAMMA) {
            stage<MUL_ROW>(cb_g, cb_gamma, cb_xc);
            cb_pop_front(cb_g, Wt);
        }
        row_mean(dn, cb_a, false);
        cb_wait_front(cb_norm, Wt);
        stage<MUL>(dn, cb_norm, cb_tmp);
        row_mean(cb_tmp, cb_b, true);
        cb_wait_front(cb_a, 1);
        cb_wait_front(cb_b, 1);

        constexpr uint32_t numer_cb = DO_GAMMA ? cb_t : cb_xc;
        fuse_dx_numer<dn, numer_cb>();
        cb_pop_front(dn, Wt);
        cb_pop_front(cb_a, 1);
        cb_pop_front(cb_norm, Wt);
        cb_pop_front(cb_b, 1);

        cb_wait_front(numer_cb, Wt);
        if constexpr (DO_RES) {
            // Fused dx * rstd + g_res in CH2 fp32 DEST (eliminates cb_tmp L1 round-trip).
            cb_wait_front(cb_gres, Wt);
            pack_reconfig_data_format(cb_out);
            cb_reserve_back(cb_out, Wt);
            for (uint32_t i = 0; i < Wt; i += CH2) {
                tile_regs_acquire();
                reconfig_data_format(numer_cb, cb_rstd);
                mul_bcast_cols_init_short(numer_cb, cb_rstd);
                for (uint32_t k = 0; k < CH2; ++k) {
                    mul_tiles_bcast_cols(numer_cb, cb_rstd, i + k, 0, k);
                }
                reconfig_data_format_srca(cb_gres);
                copy_tile_to_dst_init_short(cb_gres);
                for (uint32_t k = 0; k < CH2; ++k) {
                    copy_tile(cb_gres, i + k, CH2 + k);
                }
                add_binary_tile_init();
                for (uint32_t k = 0; k < CH2; ++k) {
                    add_binary_tile(k, CH2 + k, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < CH2; ++k) {
                    pack_tile(k, cb_out);
                }
                tile_regs_release();
            }
            cb_push_back(cb_out, Wt);
            cb_pop_front(numer_cb, Wt);
            cb_pop_front(cb_rstd, 1);
            cb_pop_front(cb_gres, Wt);
        } else {
            stage<MUL_COL>(numer_cb, cb_rstd, cb_out);
            cb_pop_front(numer_cb, Wt);
            cb_pop_front(cb_rstd, 1);
        }
    }

    if constexpr (DO_W) {
        if (num_rows > 0) {
            cb_wait_front(cb_acc_gn, Wt);
            stage<COPY>(cb_acc_gn, cb_acc_gn, cb_tmp);
            cb_pop_front(cb_acc_gn, Wt);
            cb_wait_front(cb_tmp, Wt);
            col_sum(cb_tmp, cb_wo_gn);
            cb_pop_front(cb_tmp, Wt);
            if constexpr (DO_BETA) {
                cb_wait_front(cb_acc_b, Wt);
                col_sum(cb_acc_b, cb_wo_gn);
                cb_pop_front(cb_acc_b, Wt);
            }
        }
        if constexpr (IN_KERNEL_RED) {
            if (core < N_RED_CORES) {
                reduce_core_partials(cb_red_gn, core);
                if constexpr (DO_BETA) {
                    reduce_core_partials(cb_red_b, core);
                }
            }
        }
    }
}
