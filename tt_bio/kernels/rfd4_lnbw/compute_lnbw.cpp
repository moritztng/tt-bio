// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// High-throughput Blackhole HiFi4 LayerNorm / RMSNorm backward compute (tt_bio/lnbw.py):
// - Hardware REDUCE_ROW row reductions (two-pass fp32 statistics matching float64 reference).
// - Single-pass pure-FPU CH4 dx epilogue straight into cb_out (`dn*rstd + norm*(-b*rstd) + (-a*rstd)`),
//   eliminating intermediate cb_t on LayerNorm and cb_tmp+cb_xc on RMSNorm.
// - Per-core fp32 dgamma/dbeta accumulation (UnpackToDestFp32 on cb_acc_gn) + in-kernel
//   cross-core L1 semaphore reduction (hardware REDUCE_COL for bf16, exact fp32 fold for fp32).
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
constexpr uint32_t EXACT_RED = get_compile_time_arg_val(11);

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
constexpr uint32_t cb_zero = 15;
constexpr uint32_t cb_out = 16;
constexpr uint32_t cb_acc_gn = 17;    // UnpackToDestFp32
constexpr uint32_t cb_acc_b = 18;
constexpr uint32_t cb_wo_gn = 20;
constexpr uint32_t cb_red_gn = 21;
constexpr uint32_t cb_red_b = 22;
constexpr uint32_t cb_red_out = 23;

ALWI void row_mean(uint32_t in_cb, uint32_t out_cb, bool pop) {
    reconfig_data_format(in_cb, cb_scaler);
    pack_reconfig_data_format(out_cb);
    cb_wait_front(in_cb, Wt);
    cb_reserve_back(out_cb, 1);
    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(in_cb, cb_scaler, out_cb);
    for (uint32_t i = 0; i < Wt; ++i) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(in_cb, cb_scaler, i, 0, 0);
    }
    reduce_uninit<true>();
    if constexpr (MEAN_FIX != 0) {
        binop_with_scalar_tile_init();
        mul_unary_tile(0, MEAN_FIX);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out_cb);
    tile_regs_release();
    cb_push_back(out_cb, 1);
    if (pop) {
        cb_pop_front(in_cb, Wt);
    }
}

enum Op { SUB_COL, MUL_COL, MUL_ROW, MUL, ADD, COPY };

template <Op OP>
ALWI void stage(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    pack_reconfig_data_format(out);
    if constexpr (OP == SUB_COL) sub_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_COL) mul_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_ROW) mul_bcast_rows_init_short(a, b);
    if constexpr (OP == MUL) mul_tiles_init(a, b);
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

ALWI void fuse_acc_gn() {
    pack_reconfig_data_format(cb_acc_gn);
    cb_reserve_back(cb_acc_gn, Wt);
    if constexpr (CENTER) {
        // LayerNorm: CH2 SFPU keeps BH GDDR6 read/write pipelined at ~408 GB/s (1.49 ms).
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
    } else {
        // RMSNorm: CH4 FPU acc_to_dest cuts PAIR384 rms_w to 1.72 ms (-0.27 ms vs stock).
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
    }
    cb_push_back(cb_acc_gn, Wt);
}

template <uint32_t dn_id, uint32_t src2_id, bool SAME_FMT_ALL>
ALWI void fuse_dx_out_ch4() {
    pack_reconfig_data_format(cb_out);
    if constexpr (SAME_FMT_ALL) {
        reconfig_data_format(dn_id, cb_rstd);
    }
    cb_reserve_back(cb_out, Wt);
    for (uint32_t i = 0; i < Wt; i += CH4) {
        tile_regs_acquire();
        if constexpr (!SAME_FMT_ALL) {
            reconfig_data_format(dn_id, cb_rstd);
        }
        mul_tiles_init(dn_id, cb_rstd);
        for (uint32_t k = 0; k < CH4; ++k) {
            mul_tiles(dn_id, cb_rstd, i + k, 0, k);
        }
        if constexpr (!SAME_FMT_ALL) {
            reconfig_data_format(src2_id, cb_b);
        }
        binary_tiles_init<true, ELWMUL>(src2_id, cb_b, true);
        for (uint32_t k = 0; k < CH4; ++k) {
            mul_tiles(src2_id, cb_b, i + k, 0, k);
        }
        if constexpr (CENTER) {
            if constexpr (!SAME_FMT_ALL) {
                reconfig_data_format(cb_zero, cb_a);
            }
            add_tiles_init(cb_zero, cb_a, true);
            for (uint32_t k = 0; k < CH4; ++k) {
                add_tiles(cb_zero, cb_a, 0, 0, k);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH4; ++k) {
            pack_tile(k, cb_out);
        }
        tile_regs_release();
    }
    cb_push_back(cb_out, Wt);
}

ALWI void col_sum(uint32_t in_cb, uint32_t out_cb) {
    reconfig_data_format(in_cb, cb_scaler);
    pack_reconfig_data_format(out_cb);
    cb_reserve_back(out_cb, Wt);
    for (uint32_t i = 0; i < Wt; i += CH4) {
        tile_regs_acquire();
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(in_cb, cb_scaler, out_cb);
        for (uint32_t k = 0; k < CH4; ++k) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(in_cb, cb_scaler, i + k, 0, k);
        }
        reduce_uninit<true>();
        binop_with_scalar_tile_init();
        for (uint32_t k = 0; k < CH4; ++k) {
            mul_unary_tile(k, P2_BITS);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH4; ++k) {
            pack_tile(k, out_cb);
        }
        tile_regs_release();
    }
    cb_push_back(out_cb, Wt);
}

ALWI void reduce_core_partials(uint32_t in_cb, uint32_t core) {
    cb_wait_front(in_cb, ROUNDS * N_RED_TILES);
    pack_reconfig_data_format(cb_red_out);
    if constexpr (EXACT_RED) {
        reconfig_data_format_srca(in_cb);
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
    } else {
        reconfig_data_format(in_cb, cb_scaler);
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
    }
    cb_pop_front(in_cb, ROUNDS * N_RED_TILES);
}

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    const uint32_t core = (DO_W && IN_KERNEL_RED) ? get_arg_val<uint32_t>(1) : 0;
    if (num_rows == 0) {
        return;
    }

    binary_op_init_common(cb_x, cb_scaler, cb_var);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);
    cb_wait_front(cb_zero, 1);
    if constexpr (DO_GAMMA) {
        cb_wait_front(cb_gamma, Wt);
    }

    for (uint32_t r = 0; r < num_rows; ++r) {
        if constexpr (CENTER) {
            row_mean(cb_x, cb_mean, false);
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

        // Broadcast rstd col0 -> all 32 cols in cb_rstd (1 tile) for direct FPU mul_tiles.
        cb_wait_front(cb_rstd, 1);
        cb_reserve_back(cb_rstd, 1);
        reconfig_data_format(cb_zero, cb_rstd);
        add_bcast_cols_init_short(cb_zero, cb_rstd);
        tile_regs_acquire();
        add_tiles_bcast_cols(cb_zero, cb_rstd, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rstd);
        tile_regs_release();
        cb_push_back(cb_rstd, 1);
        cb_pop_front(cb_rstd, 1);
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
                fuse_acc_gn();
                cb_pop_front(cb_acc_gn, Wt);
                if constexpr (DO_BETA) {
                    cb_wait_front(cb_acc_b, Wt);
                    pack_reconfig_data_format(cb_acc_b);
                    cb_reserve_back(cb_acc_b, Wt);
                    for (uint32_t i = 0; i < Wt; i += CH2) {
                        tile_regs_acquire();
                        reconfig_data_format_srca(cb_acc_b);
                        copy_tile_to_dst_init_short(cb_acc_b);
                        for (uint32_t k = 0; k < CH2; ++k) {
                            copy_tile(cb_acc_b, i + k, k);
                        }
                        reconfig_data_format_srca(cb_g);
                        copy_tile_to_dst_init_short(cb_g);
                        for (uint32_t k = 0; k < CH2; ++k) {
                            copy_tile(cb_g, i + k, CH2 + k);
                        }
                        add_binary_tile_init();
                        for (uint32_t k = 0; k < CH2; ++k) {
                            add_binary_tile(k, CH2 + k, k);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t k = 0; k < CH2; ++k) {
                            pack_tile(k, cb_acc_b);
                        }
                        tile_regs_release();
                    }
                    cb_push_back(cb_acc_b, Wt);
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
            row_mean(dn, cb_a, false);
            cb_wait_front(cb_norm, Wt);
            stage<MUL>(dn, cb_norm, cb_tmp);
            row_mean(cb_tmp, cb_b, true);

            cb_wait_front(cb_a, 1);
            cb_wait_front(cb_b, 1);
            cb_reserve_back(cb_a, 1);
            cb_reserve_back(cb_b, 1);
            reconfig_data_format(cb_rstd, cb_a);
            pack_reconfig_data_format(cb_a);
            mul_bcast_cols_init_short(cb_rstd, cb_a);
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_rstd, cb_a, 0, 0, 0);
            mul_tiles_bcast_cols(cb_rstd, cb_b, 0, 0, 1);
            negative_tile_init();
            negative_tile(0);
            negative_tile(1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_a);
            pack_tile(1, cb_b);
            tile_regs_release();
            cb_push_back(cb_a, 1);
            cb_push_back(cb_b, 1);
            cb_pop_front(cb_a, 1);
            cb_pop_front(cb_b, 1);

            cb_wait_front(cb_a, 1);
            cb_wait_front(cb_b, 1);
            fuse_dx_out_ch4<dn, cb_norm, (DO_GAMMA != 0)>();
            cb_pop_front(dn, Wt);
            cb_pop_front(cb_norm, Wt);
            cb_pop_front(cb_a, 1);
            cb_pop_front(cb_b, 1);
            cb_pop_front(cb_rstd, 1);
        } else if constexpr (DO_W) {
            if constexpr (DO_GAMMA) {
                cb_wait_front(dn_cb, Wt);
            }
            cb_wait_front(cb_norm, Wt);
            stage<MUL>(dn, cb_norm, cb_tmp);
            row_mean(cb_tmp, cb_b, true);

            cb_wait_front(cb_b, 1);
            cb_reserve_back(cb_b, 1);
            reconfig_data_format(cb_rstd, cb_b);
            pack_reconfig_data_format(cb_b);
            mul_bcast_cols_init_short(cb_rstd, cb_b);
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_rstd, cb_b, 0, 0, 0);
            negative_tile_init();
            negative_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_b);
            tile_regs_release();
            cb_push_back(cb_b, 1);
            cb_pop_front(cb_b, 1);

            cb_wait_front(cb_b, 1);
            fuse_dx_out_ch4<dn, cb_norm, (DO_GAMMA != 0)>();
            cb_pop_front(dn, Wt);
            cb_pop_front(cb_norm, Wt);
            cb_pop_front(cb_b, 1);
            cb_pop_front(cb_rstd, 1);
        } else {
            if constexpr (DO_GAMMA) {
                cb_wait_front(dn_cb, Wt);
            }
            stage<MUL>(dn, cb_x, cb_tmp);
            row_mean(cb_tmp, cb_b, true);

            cb_wait_front(cb_b, 1);
            cb_reserve_back(cb_b, 1);
            reconfig_data_format(cb_rstd, cb_b);
            pack_reconfig_data_format(cb_b);
            tile_regs_acquire();
            mul_tiles_init(cb_rstd, cb_rstd);
            mul_tiles(cb_rstd, cb_rstd, 0, 0, 0);
            mul_bcast_cols_init_short(cb_rstd, cb_b);
            mul_tiles_bcast_cols(cb_rstd, cb_b, 0, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            negative_tile_init();
            negative_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_b);
            tile_regs_release();
            cb_push_back(cb_b, 1);
            cb_pop_front(cb_b, 1);

            cb_wait_front(cb_b, 1);
            fuse_dx_out_ch4<dn, cb_x, false>();
            cb_pop_front(dn, Wt);
            cb_pop_front(cb_x, Wt);
            cb_pop_front(cb_b, 1);
            cb_pop_front(cb_rstd, 1);
        }
    }

    if constexpr (DO_W) {
        cb_wait_front(cb_acc_gn, Wt);
        stage<COPY>(cb_acc_gn, cb_acc_gn, cb_tmp);
        cb_pop_front(cb_acc_gn, Wt);
        cb_wait_front(cb_tmp, Wt);
        col_sum(cb_tmp, cb_wo_gn);
        cb_pop_front(cb_tmp, Wt);
        if constexpr (DO_BETA) {
            cb_wait_front(cb_acc_b, Wt);
            stage<COPY>(cb_acc_b, cb_acc_b, cb_tmp);
            cb_pop_front(cb_acc_b, Wt);
            cb_wait_front(cb_tmp, Wt);
            col_sum(cb_tmp, cb_wo_gn);
            cb_pop_front(cb_tmp, Wt);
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
