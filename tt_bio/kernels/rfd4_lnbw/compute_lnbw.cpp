// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// High-throughput Blackhole LayerNorm / RMSNorm backward compute (tt_bio/lnbw.py):
// - Pure FPU CH4 acc_to_dest=true for exact fp32 dgamma accumulation (UnpackToDestFp32 on cb_acc_gn).
// - Pure FPU CH4 acc_to_dest=true for fused dx numerator (dn - a - norm * b) with negated b.
// - In-kernel hardware Tensix REDUCE_COL on reducer cores (0..N_RED_CORES-1) over <=4 packed
//   partial tiles, producing final [1, K] fp32 dgamma/dbeta with zero lead_sum dispatches.
#include <cstdint>

#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t Wt = get_compile_time_arg_val(0);
constexpr uint32_t DO_GAMMA = get_compile_time_arg_val(1);
constexpr uint32_t DO_W = get_compile_time_arg_val(2);
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(3);
constexpr uint32_t CENTER = get_compile_time_arg_val(4);
constexpr uint32_t DO_BETA = get_compile_time_arg_val(5);
constexpr uint32_t P2_BITS = get_compile_time_arg_val(6);
constexpr uint32_t IN_KERNEL_RED = get_compile_time_arg_val(7);
constexpr uint32_t N_RED_CORES = get_compile_time_arg_val(8);
constexpr uint32_t N_RED_TILES = get_compile_time_arg_val(9);
constexpr uint32_t ROUNDS = get_compile_time_arg_val(10);

constexpr uint32_t CH4 = (Wt % 4 == 0) ? 4 : ((Wt % 2 == 0) ? 2 : 1);
constexpr uint32_t CH2 = (Wt % 2 == 0) ? 2 : 1;

constexpr uint32_t cb_x = 0;
constexpr uint32_t cb_g = 1;
constexpr uint32_t cb_gamma = 2;
constexpr uint32_t cb_scaler = 3;
constexpr uint32_t cb_eps = 4;
constexpr uint32_t cb_mean = 5;
constexpr uint32_t cb_xc = 6;
constexpr uint32_t cb_tmp = 7;
constexpr uint32_t cb_var = 8;
constexpr uint32_t cb_rstd = 9;
constexpr uint32_t cb_norm = 10;
constexpr uint32_t cb_dn = 11;
constexpr uint32_t cb_a = 12;
constexpr uint32_t cb_b = 13;
constexpr uint32_t cb_t = 14;
constexpr uint32_t cb_out = 16;
constexpr uint32_t cb_acc_gn = 17;
constexpr uint32_t cb_acc_b = 18;
constexpr uint32_t cb_wo_gn = 20;
constexpr uint32_t cb_red_gn = 21;
constexpr uint32_t cb_red_b = 22;
constexpr uint32_t cb_red_out = 23;

template <bool NEGATE = false>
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
    if constexpr (NEGATE) {
        negative_tile_init();
        negative_tile(0);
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

enum Op { SUB_COL, MUL_COL, MUL_ROW, MUL, SUB, ADD, COPY };

template <Op OP>
ALWI void stage(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    pack_reconfig_data_format(out);
    if constexpr (OP == SUB_COL) sub_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_COL) mul_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_ROW) mul_bcast_rows_init_short(a, b);
    if constexpr (OP == MUL) mul_tiles_init(a, b);
    if constexpr (OP == SUB) sub_tiles_init(a, b);
    if constexpr (OP == ADD) add_tiles_init(a, b);
    if constexpr (OP == COPY) copy_tile_to_dst_init_short(a);
    cb_reserve_back(out, Wt);
    for (uint32_t i = 0; i < Wt; i += CH4) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < CH4; ++k) {
            if constexpr (OP == SUB_COL) sub_tiles_bcast_cols(a, b, i + k, 0, k);
            if constexpr (OP == MUL_COL) mul_tiles_bcast_cols(a, b, i + k, 0, k);
            if constexpr (OP == MUL_ROW) mul_tiles_bcast_rows(a, b, i + k, i + k, k);
            if constexpr (OP == MUL) mul_tiles(a, b, i + k, i + k, k);
            if constexpr (OP == SUB) sub_tiles(a, b, i + k, i + k, k);
            if constexpr (OP == ADD) add_tiles(a, b, i + k, i + k, k);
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

// Fused acc_gn += g * norm in fp32 DEST via pure FPU CH4 acc_to_dest=true (zero SFPU).
ALWI void fuse_acc_gn_ch4() {
    pack_reconfig_data_format(cb_acc_gn);
    cb_reserve_back(cb_acc_gn, Wt);
    for (uint32_t i = 0; i < Wt; i += CH4) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_acc_gn);
        copy_tile_to_dst_init_short(cb_acc_gn);
        for (uint32_t k = 0; k < CH4; ++k) {
            copy_tile(cb_acc_gn, i + k, k);
        }
        reconfig_data_format(cb_g, cb_norm);
        binary_tiles_init<true, ELWMUL>(cb_g, cb_norm, true);
        for (uint32_t k = 0; k < CH4; ++k) {
            mul_tiles(cb_g, cb_norm, i + k, i + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH4; ++k) {
            pack_tile(k, cb_acc_gn);
        }
        tile_regs_release();
    }
    cb_push_back(cb_acc_gn, Wt);
}

// Fused RMSNorm dx straight to cb_out: dn * rstd - src2 * scale2 -> cb_out in one CH2 pass.
template <uint32_t dn_id, uint32_t src2_id>
ALWI void fuse_rms_dx_out(uint32_t scale2_cb) {
    pack_reconfig_data_format(cb_out);
    cb_reserve_back(cb_out, Wt);
    for (uint32_t i = 0; i < Wt; i += CH2) {
        tile_regs_acquire();
        reconfig_data_format(dn_id, cb_rstd);
        mul_bcast_cols_init_short(dn_id, cb_rstd);
        for (uint32_t k = 0; k < CH2; ++k) {
            mul_tiles_bcast_cols(dn_id, cb_rstd, i + k, 0, k);
        }
        reconfig_data_format(src2_id, scale2_cb);
        mul_bcast_cols_init_short(src2_id, scale2_cb);
        for (uint32_t k = 0; k < CH2; ++k) {
            mul_tiles_bcast_cols(src2_id, scale2_cb, i + k, 0, CH2 + k);
        }
        sub_binary_tile_init();
        for (uint32_t k = 0; k < CH2; ++k) {
            sub_binary_tile(k, CH2 + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH2; ++k) {
            pack_tile(k, cb_out);
        }
        tile_regs_release();
    }
    cb_push_back(cb_out, Wt);
}

// Fused LayerNorm dx numerator: (dn - a) - norm * b -> out_cb in CH2 DEST blocks.
template <uint32_t dn_id, uint32_t out_cb>
ALWI void fuse_dx_numer_ch4() {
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
        for (uint32_t k = 0; k < CH4; ++k) {
            mul_unary_tile(k, P2_BITS);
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

// Exact 24-bit IEEE-754 fp32 elementwise sum of N_RED_TILES (UnpackToDestFp32) into 1 tile;
// writer then folds the 32 rows into row 0 in exact fp32 (zero TF32 truncation).
ALWI void reduce_core_partials(uint32_t in_cb, uint32_t core) {
    cb_wait_front(in_cb, ROUNDS * N_RED_TILES);
    reconfig_data_format_srca(in_cb);
    pack_reconfig_data_format(cb_red_out);
    for (uint32_t slot = 0; slot < ROUNDS; ++slot) {
        const uint32_t j = core + slot * N_RED_CORES;
        if (j < Wt) {
            cb_reserve_back(cb_red_out, 1);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(in_cb);
            const uint32_t base = slot * N_RED_TILES;
            copy_tile(in_cb, base, 0);
            if constexpr (N_RED_TILES > 1) {
                add_binary_tile_init();
                for (uint32_t t = 1; t < N_RED_TILES; ++t) {
                    copy_tile(in_cb, base + t, 1);
                    add_binary_tile(0, 1, 0);
                }
            }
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
    if constexpr (DO_GAMMA) {
        cb_wait_front(cb_gamma, Wt);
    }

    for (uint32_t r = 0; r < num_rows; ++r) {
        if constexpr (CENTER) {
            row_mean<false>(cb_x, cb_mean, false);
            cb_wait_front(cb_mean, 1);
            stage<SUB_COL>(cb_x, cb_mean, cb_xc);
            cb_pop_front(cb_x, Wt);
            cb_pop_front(cb_mean, 1);
            cb_wait_front(cb_xc, Wt);
            stage<MUL>(cb_xc, cb_xc, cb_tmp);
        } else {
            cb_wait_front(cb_x, Wt);
            stage<MUL>(cb_x, cb_x, cb_tmp);
        }
        row_mean<false>(cb_tmp, cb_var, true);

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
        if constexpr (CENTER) {
            stage<MUL_COL>(cb_xc, cb_rstd, cb_norm);
            cb_pop_front(cb_xc, Wt);
        } else if constexpr (DO_W) {
            stage<MUL_COL>(cb_x, cb_rstd, cb_norm);
            cb_pop_front(cb_x, Wt);
        }

        cb_wait_front(cb_g, Wt);
        if constexpr (DO_W) {
            cb_wait_front(cb_norm, Wt);
            if (r == 0) {
                stage<MUL>(cb_g, cb_norm, cb_acc_gn);
                if constexpr (DO_BETA) {
                    stage<COPY>(cb_g, cb_g, cb_acc_b);
                }
            } else {
                cb_wait_front(cb_acc_gn, Wt);
                fuse_acc_gn_ch4();
                cb_pop_front(cb_acc_gn, Wt);
                if constexpr (DO_BETA) {
                    cb_wait_front(cb_acc_b, Wt);
                    stage<ADD>(cb_acc_b, cb_g, cb_acc_b);
                    cb_pop_front(cb_acc_b, Wt);
                }
            }
        }

        constexpr uint32_t dn_cb = CENTER ? cb_xc : cb_dn;
        if constexpr (DO_GAMMA) {
            stage<MUL_ROW>(cb_g, cb_gamma, dn_cb);
            cb_pop_front(cb_g, Wt);
        }
        constexpr uint32_t dn = DO_GAMMA ? dn_cb : cb_g;
        if constexpr (CENTER) {
            row_mean<false>(dn, cb_a, false);
            cb_wait_front(cb_norm, Wt);
            stage<MUL>(dn, cb_norm, cb_tmp);
            row_mean<false>(cb_tmp, cb_b, true);
            cb_wait_front(cb_a, 1);
            cb_wait_front(cb_b, 1);

            constexpr uint32_t numer_cb = DO_GAMMA ? cb_t : cb_xc;
            fuse_dx_numer_ch4<dn, numer_cb>();
            cb_pop_front(dn, Wt);
            cb_pop_front(cb_a, 1);
            cb_pop_front(cb_norm, Wt);
            cb_pop_front(cb_b, 1);

            cb_wait_front(numer_cb, Wt);
            stage<MUL_COL>(numer_cb, cb_rstd, cb_out);
            cb_pop_front(numer_cb, Wt);
            cb_pop_front(cb_rstd, 1);
        } else if constexpr (DO_W) {
            if constexpr (DO_GAMMA) {
                cb_wait_front(dn_cb, Wt);
            }
            cb_wait_front(cb_norm, Wt);
            stage<MUL>(dn, cb_norm, cb_tmp);
            row_mean<false>(cb_tmp, cb_b, true);
            cb_wait_front(cb_b, 1);

            // cb_var = b * rstd (1 scalar tile) -> single-pass dx = dn * rstd - norm * (b * rstd).
            reconfig_data_format(cb_b, cb_rstd);
            pack_reconfig_data_format(cb_var);
            mul_tiles_init(cb_b, cb_rstd);
            cb_reserve_back(cb_var, 1);
            tile_regs_acquire();
            mul_tiles(cb_b, cb_rstd, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_var);
            tile_regs_release();
            cb_push_back(cb_var, 1);
            cb_pop_front(cb_b, 1);

            cb_wait_front(cb_var, 1);
            fuse_rms_dx_out<dn, cb_norm>(cb_var);
            cb_pop_front(dn, Wt);
            cb_pop_front(cb_norm, Wt);
            cb_pop_front(cb_var, 1);
            cb_pop_front(cb_rstd, 1);
        } else {
            // RMSNorm x-only (DO_W == 0): skip cb_norm = x * rstd entirely!
            // b = mean(dn * x); cb_var = (b * rstd) * (rstd * rstd); dx = dn * rstd - x * cb_var.
            if constexpr (DO_GAMMA) {
                cb_wait_front(dn_cb, Wt);
            }
            stage<MUL>(dn, cb_x, cb_tmp);
            row_mean<false>(cb_tmp, cb_b, true);
            cb_wait_front(cb_b, 1);

            pack_reconfig_data_format(cb_var);
            cb_reserve_back(cb_var, 1);
            tile_regs_acquire();
            reconfig_data_format(cb_rstd, cb_rstd);
            mul_tiles_init(cb_rstd, cb_rstd);
            mul_tiles(cb_rstd, cb_rstd, 0, 0, 0);
            reconfig_data_format(cb_b, cb_rstd);
            mul_tiles_init(cb_b, cb_rstd);
            mul_tiles(cb_b, cb_rstd, 0, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_var);
            tile_regs_release();
            cb_push_back(cb_var, 1);
            cb_pop_front(cb_b, 1);

            cb_wait_front(cb_var, 1);
            fuse_rms_dx_out<dn, cb_x>(cb_var);
            cb_pop_front(dn, Wt);
            cb_pop_front(cb_x, Wt);
            cb_pop_front(cb_var, 1);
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
