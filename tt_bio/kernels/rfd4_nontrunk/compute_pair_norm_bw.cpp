// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused RFD4 PairBuilder double-RMSNorm + AdaLN backward compute
// (tt_bio/rfd4/nontrunk_fused.py):
//   Recomputes (r1, n1, a, r2, bb) in L1 from saved x_w (saves 402 MB DRAM),
//   accumulates per-core exact fp32 partials (dBl, dGl, d_lnw) via UnpackToDestFp32,
//   and emits 2-part RNE bf16 (dx_hi, dx_lo) directly from fp32 DEST.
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

#include "../common/rne_bf16.hpp"

constexpr uint32_t Wt = get_compile_time_arg_val(0);
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(1);
constexpr uint32_t P2_BITS = get_compile_time_arg_val(2);
constexpr uint32_t EPS1_BITS = get_compile_time_arg_val(3);
constexpr uint32_t EPS2_BITS = get_compile_time_arg_val(4);
constexpr uint32_t DO_BL = get_compile_time_arg_val(5);
constexpr uint32_t DO_GL = get_compile_time_arg_val(6);
constexpr uint32_t DO_LNW = get_compile_time_arg_val(7);
constexpr uint32_t DO_DX = get_compile_time_arg_val(8);

constexpr uint32_t CH4 = (Wt % 4 == 0) ? 4 : ((Wt % 2 == 0) ? 2 : 1);
constexpr uint32_t CH2 = (Wt % 2 == 0) ? 2 : 1;

constexpr uint32_t cb_x = tt::CBIndex::c_0;
constexpr uint32_t cb_g = tt::CBIndex::c_1;
constexpr uint32_t cb_lnw = tt::CBIndex::c_2;
constexpr uint32_t cb_gam = tt::CBIndex::c_3;
constexpr uint32_t cb_scaler = tt::CBIndex::c_4;
constexpr uint32_t cb_n1 = tt::CBIndex::c_5;
constexpr uint32_t cb_bb = tt::CBIndex::c_6;
constexpr uint32_t cb_r1 = tt::CBIndex::c_7;
constexpr uint32_t cb_r2 = tt::CBIndex::c_8;
constexpr uint32_t cb_work1 = tt::CBIndex::c_9;
constexpr uint32_t cb_work2 = tt::CBIndex::c_10;
constexpr uint32_t cb_acc_bl = tt::CBIndex::c_11;   // UnpackToDestFp32, 2*Wt
constexpr uint32_t cb_acc_gl = tt::CBIndex::c_12;   // UnpackToDestFp32, 2*Wt
constexpr uint32_t cb_acc_lnw = tt::CBIndex::c_13;  // UnpackToDestFp32, 2*Wt
constexpr uint32_t cb_stat = tt::CBIndex::c_15;
constexpr uint32_t cb_dx_hi = tt::CBIndex::c_16;    // bf16, 2*Wt
constexpr uint32_t cb_dx_lo = tt::CBIndex::c_17;    // bf16, 2*Wt
constexpr uint32_t cb_wo = tt::CBIndex::c_20;       // fp32, Wt (shared partial writer CB)

enum Op { MUL, MUL_COL, MUL_ROW, SUB };

template <Op OP>
ALWI void stage(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    pack_reconfig_data_format(out);
    if constexpr (OP == MUL) mul_tiles_init(a, b);
    if constexpr (OP == MUL_COL) mul_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_ROW) mul_bcast_rows_init_short(a, b);
    if constexpr (OP == SUB) sub_tiles_init(a, b);
    cb_reserve_back(out, Wt);
    for (uint32_t i = 0; i < Wt; i += CH4) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < CH4; ++k) {
            if constexpr (OP == MUL) mul_tiles(a, b, i + k, i + k, k);
            if constexpr (OP == MUL_COL) mul_tiles_bcast_cols(a, b, i + k, 0, k);
            if constexpr (OP == MUL_ROW) mul_tiles_bcast_rows(a, b, i + k, i + k, k);
            if constexpr (OP == SUB) sub_tiles(a, b, i + k, i + k, k);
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

template <bool DO_RSQRT, uint32_t EPS_BITS = 0>
ALWI void row_mean_op(uint32_t in, uint32_t out) {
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
    if constexpr (MEAN_FIX != 0 || DO_RSQRT) {
        binop_with_scalar_tile_init();
        if constexpr (MEAN_FIX != 0) {
            mul_unary_tile(0, MEAN_FIX);
        }
        if constexpr (DO_RSQRT) {
            add_unary_tile(0, EPS_BITS);
            rsqrt_tile_init();
            rsqrt_tile(0);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    cb_push_back(out, 1);
    cb_pop_front(in, Wt);
}

// Exact fp32 SFPU accumulation: acc_cb (UnpackToDestFp32) += val_cb.
ALWI void acc_add(uint32_t acc_cb, uint32_t val_cb, bool first) {
    pack_reconfig_data_format(acc_cb);
    if (first) {
        reconfig_data_format_srca(val_cb);
        copy_tile_to_dst_init_short(val_cb);
        cb_reserve_back(acc_cb, Wt);
        for (uint32_t i = 0; i < Wt; i += CH4) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < CH4; ++k) {
                copy_tile(val_cb, i + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < CH4; ++k) {
                pack_tile(k, acc_cb);
            }
            tile_regs_release();
        }
        cb_push_back(acc_cb, Wt);
    } else {
        cb_wait_front(acc_cb, Wt);
        cb_reserve_back(acc_cb, Wt);
        for (uint32_t i = 0; i < Wt; i += CH2) {
            tile_regs_acquire();
            reconfig_data_format_srca(acc_cb);
            copy_tile_to_dst_init_short(acc_cb);
            for (uint32_t k = 0; k < CH2; ++k) {
                copy_tile(acc_cb, i + k, k);
            }
            reconfig_data_format_srca(val_cb);
            copy_tile_to_dst_init_short(val_cb);
            for (uint32_t k = 0; k < CH2; ++k) {
                copy_tile(val_cb, i + k, CH2 + k);
            }
            add_binary_tile_init();
            for (uint32_t k = 0; k < CH2; ++k) {
                add_binary_tile(k, CH2 + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < CH2; ++k) {
                pack_tile(k, acc_cb);
            }
            tile_regs_release();
        }
        cb_pop_front(acc_cb, Wt);
        cb_push_back(acc_cb, Wt);
    }
}

// Exact IEEE fp32 column sum directly from UnpackToDestFp32 acc_cb -> cb_wo (zero TF32 loss).
ALWI void flush_acc_col_sum(uint32_t acc_cb) {
    cb_wait_front(acc_cb, Wt);
    reconfig_data_format_srca(acc_cb);
    pack_reconfig_data_format(cb_wo);
    copy_tile_to_dst_init_short(acc_cb);
    cb_reserve_back(cb_wo, Wt);
    for (uint32_t i = 0; i < Wt; i += CH4) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < CH4; ++k) {
            copy_tile(acc_cb, i + k, k);
        }
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        for (uint32_t k = 0; k < CH4; ++k) {
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH4; ++k) {
            pack_tile(k, cb_wo);
        }
        tile_regs_release();
    }
    cb_push_back(cb_wo, Wt);
    cb_pop_front(acc_cb, Wt);
}

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    if (num_rows == 0) {
        return;
    }

    binary_op_init_common(cb_x, cb_x, cb_work1);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_lnw, Wt);
    cb_wait_front(cb_gam, Wt);

    for (uint32_t r = 0; r < num_rows; ++r) {
        const bool first = (r == 0);
        cb_wait_front(cb_x, Wt);

        // 1. Recompute r1, n1, a, r2, bb
        stage<MUL>(cb_x, cb_x, cb_work1);
        row_mean_op<true, EPS1_BITS>(cb_work1, cb_r1);
        cb_wait_front(cb_r1, 1);
        stage<MUL_COL>(cb_x, cb_r1, cb_n1);
        cb_pop_front(cb_x, Wt);

        cb_wait_front(cb_n1, Wt);
        stage<MUL_ROW>(cb_n1, cb_lnw, cb_work1);  // a
        cb_wait_front(cb_work1, Wt);
        stage<MUL>(cb_work1, cb_work1, cb_work2);  // a^2
        row_mean_op<true, EPS2_BITS>(cb_work2, cb_r2);
        cb_wait_front(cb_r2, 1);
        stage<MUL_COL>(cb_work1, cb_r2, cb_bb);  // bb
        cb_pop_front(cb_work1, Wt);

        // 2. Accumulate dBl += g and dGl += g * bb
        cb_wait_front(cb_g, Wt);
        cb_wait_front(cb_bb, Wt);
        if constexpr (DO_BL) {
            acc_add(cb_acc_bl, cb_g, first);
        }
        if constexpr (DO_GL) {
            stage<MUL>(cb_g, cb_bb, cb_work1);
            cb_wait_front(cb_work1, Wt);
            acc_add(cb_acc_gl, cb_work1, first);
            cb_pop_front(cb_work1, Wt);
        }

        // 3. RMSNorm 2 backward: db = g * gamma, da = (db - bb * mean(db * bb)) * r2
        stage<MUL_ROW>(cb_g, cb_gam, cb_work1);  // db
        cb_pop_front(cb_g, Wt);
        cb_wait_front(cb_work1, Wt);
        stage<MUL>(cb_work1, cb_bb, cb_work2);  // db * bb
        row_mean_op<false>(cb_work2, cb_stat);  // mdbb
        cb_wait_front(cb_stat, 1);
        stage<MUL_COL>(cb_bb, cb_stat, cb_work2);  // bb * mdbb
        cb_pop_front(cb_bb, Wt);
        cb_pop_front(cb_stat, 1);
        cb_wait_front(cb_work2, Wt);
        stage<SUB>(cb_work1, cb_work2, cb_bb);  // db - bb * mdbb (reuse cb_bb)
        cb_pop_front(cb_work1, Wt);
        cb_pop_front(cb_work2, Wt);
        cb_wait_front(cb_bb, Wt);
        stage<MUL_COL>(cb_bb, cb_r2, cb_work1);  // da
        cb_pop_front(cb_bb, Wt);
        cb_pop_front(cb_r2, 1);

        // 4. Accumulate d_lnw += da * n1
        cb_wait_front(cb_work1, Wt);
        if constexpr (DO_LNW) {
            stage<MUL>(cb_work1, cb_n1, cb_work2);
            cb_wait_front(cb_work2, Wt);
            acc_add(cb_acc_lnw, cb_work2, first);
            cb_pop_front(cb_work2, Wt);
        }

        // 5. RMSNorm 1 backward + fused 2-part RNE bf16 split (dx_hi, dx_lo)
        if constexpr (DO_DX) {
            stage<MUL_ROW>(cb_work1, cb_lnw, cb_bb);  // dn1 (reuse cb_bb)
            cb_pop_front(cb_work1, Wt);
            cb_wait_front(cb_bb, Wt);
            stage<MUL>(cb_bb, cb_n1, cb_work2);  // dn1 * n1
            row_mean_op<false>(cb_work2, cb_stat);  // mdn
            cb_wait_front(cb_stat, 1);
            stage<MUL_COL>(cb_n1, cb_stat, cb_work1);  // n1 * mdn
            cb_pop_front(cb_n1, Wt);
            cb_pop_front(cb_stat, 1);
            cb_wait_front(cb_work1, Wt);
            stage<SUB>(cb_bb, cb_work1, cb_work2);  // dn1 - n1 * mdn
            cb_pop_front(cb_bb, Wt);
            cb_pop_front(cb_work1, Wt);

            cb_wait_front(cb_work2, Wt);
            cb_reserve_back(cb_dx_hi, Wt);
            cb_reserve_back(cb_dx_lo, Wt);
            for (uint32_t i = 0; i < Wt; i += CH2) {
                tile_regs_acquire();
                reconfig_data_format(cb_work2, cb_r1);
                mul_bcast_cols_init_short(cb_work2, cb_r1);
                for (uint32_t k = 0; k < CH2; ++k) {
                    mul_tiles_bcast_cols(cb_work2, cb_r1, i + k, 0, k);
                    mul_tiles_bcast_cols(cb_work2, cb_r1, i + k, 0, CH2 + k);
                }
                // Slot CH2+k -> dx_hi (RNE bf16 in fp32 DEST)
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
                for (uint32_t k = 0; k < CH2; ++k) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                        ckernel::sfpu::rne_bf16_in_place<false>, CH2 + k, static_cast<int>(VectorMode::RC))));
                }
                // Slot k -> dx - dx_hi -> RNE bf16 (dx_lo)
                sub_binary_tile_init();
                for (uint32_t k = 0; k < CH2; ++k) {
                    sub_binary_tile(k, CH2 + k, k);
                }
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
                for (uint32_t k = 0; k < CH2; ++k) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                        ckernel::sfpu::rne_bf16_in_place<false>, k, static_cast<int>(VectorMode::RC))));
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_dx_hi);
                for (uint32_t k = 0; k < CH2; ++k) {
                    pack_tile(CH2 + k, cb_dx_hi);
                }
                pack_reconfig_data_format(cb_dx_lo);
                for (uint32_t k = 0; k < CH2; ++k) {
                    pack_tile(k, cb_dx_lo);
                }
                tile_regs_release();
            }
            cb_push_back(cb_dx_hi, Wt);
            cb_push_back(cb_dx_lo, Wt);
            cb_pop_front(cb_work2, Wt);
            cb_pop_front(cb_r1, 1);
        } else {
            cb_pop_front(cb_work1, Wt);
            cb_pop_front(cb_n1, Wt);
            cb_pop_front(cb_r1, 1);
        }
    }

    // Epilogue: flush per-core exact fp32 partials sequentially into cb_wo
    if constexpr (DO_BL) {
        flush_acc_col_sum(cb_acc_bl);
    }
    if constexpr (DO_GL) {
        flush_acc_col_sum(cb_acc_gl);
    }
    if constexpr (DO_LNW) {
        flush_acc_col_sum(cb_acc_lnw);
    }

    cb_pop_front(cb_lnw, Wt);
    cb_pop_front(cb_gam, Wt);
    cb_pop_front(cb_scaler, 1);
}
