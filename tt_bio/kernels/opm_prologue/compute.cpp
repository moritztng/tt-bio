// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// opm_prologue compute (tt_bio/opm_prologue.py):
//   Per (sb, it) unit:
//     1. For s_local = 0 .. valid_s - 1:
//          - LN(x[s, it]) without gamma/beta (folded into W_ab + bias_ab) -> cb_xn
//          - [a_tile, b_tile] = bias_ab + cb_xn @ W_ab
//          - apply optional mask (scalar or col broadcast) and scale to a_tile
//          - push a_tile -> cb_a_raw, b_tile -> cb_b_raw (writer scatters rows into cb_{a,b}_stage)
//     2. Wait cb_a_stage (32 tiles [32(s), 32(c)]), transpose_wh -> cb_out (32 tiles [32(c), 32(s)])
//        Wait cb_b_stage (32 tiles [32(s), 32(d)]), transpose_wh -> cb_out (32 tiles [32(d), 32(s)])
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#define LN_NO_GB 1
#define LN_FAST_MEAN 1
#define LN_FAST_VAR 1
#ifndef LN_BLK_VAL
#define LN_BLK_VAL 2
#endif
#define LN_BLK LN_BLK_VAL

#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/transpose_wh.h"
#include "../common/ln_prologue.hpp"

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t MASK_MODE = get_compile_time_arg_val(1);  // 0=none, 1=(Sc,1,1), 2=(Sc,I,1)

constexpr uint32_t cb_w = tt::CBIndex::c_0;
constexpr uint32_t cb_bias = tt::CBIndex::c_1;
constexpr uint32_t cb_scaler = tt::CBIndex::c_2;
constexpr uint32_t cb_eps = tt::CBIndex::c_3;
constexpr uint32_t cb_x = tt::CBIndex::c_4;
constexpr uint32_t cb_mask = tt::CBIndex::c_5;
constexpr uint32_t cb_mean = tt::CBIndex::c_6;
constexpr uint32_t cb_var = tt::CBIndex::c_7;
constexpr uint32_t cb_rstd = tt::CBIndex::c_8;
constexpr uint32_t cb_xc = tt::CBIndex::c_9;
constexpr uint32_t cb_tmp = tt::CBIndex::c_10;
constexpr uint32_t cb_xn = tt::CBIndex::c_11;
constexpr uint32_t cb_a_pre = tt::CBIndex::c_12;
constexpr uint32_t cb_a_raw = tt::CBIndex::c_13;
constexpr uint32_t cb_b_raw = tt::CBIndex::c_14;
constexpr uint32_t cb_a_stage = tt::CBIndex::c_15;
constexpr uint32_t cb_out = tt::CBIndex::c_16;
constexpr uint32_t cb_b_stage = tt::CBIndex::c_24;

struct LnCbs {
    static constexpr uint32_t Kt = ::Kt;
    static constexpr uint32_t x = cb_x;
    static constexpr uint32_t gamma = cb_w;   // unused under LN_NO_GB
    static constexpr uint32_t beta = cb_w;    // unused under LN_NO_GB
    static constexpr uint32_t scaler = cb_scaler;
    static constexpr uint32_t eps = cb_eps;
    static constexpr uint32_t mean = cb_mean;
    static constexpr uint32_t var = cb_var;
    static constexpr uint32_t rstd = cb_rstd;
    static constexpr uint32_t xc = cb_xc;
    static constexpr uint32_t tmp = cb_tmp;
};

ALWI void transpose_stage(uint32_t stage_cb) {
    cb_wait_front(stage_cb, 32);
    reconfig_data_format_srca(stage_cb);
    pack_reconfig_data_format(cb_out);
    transpose_wh_init_short(stage_cb);
    for (uint32_t i0 = 0; i0 < 32; i0 += 4) {
        cb_reserve_back(cb_out, 4);
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; ++d) {
            transpose_wh_tile(stage_cb, i0 + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) {
            pack_tile(d, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, 4);
    }
    cb_pop_front(stage_cb, 32);
}

void kernel_main() {
    const uint32_t scale_bits = get_common_arg_val<uint32_t>(0);
    const uint32_t Sc = get_common_arg_val<uint32_t>(1);
    const uint32_t It = get_common_arg_val<uint32_t>(2);
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    const bool do_scale = (scale_bits != 0x3F800000u);

    if (nu == 0) {
        return;
    }

    mm_init(cb_xn, cb_w, cb_a_raw, 0);
    cb_wait_front(cb_w, Kt * 2);
    cb_wait_front(cb_bias, 2);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t idx = 0; idx < nu; ++idx) {
        const uint32_t u = u0 + idx;
        const uint32_t sb = u / It;
        const uint32_t s_start = sb * 32;
        const uint32_t valid_s = (Sc - s_start < 32) ? (Sc - s_start) : 32;

        for (uint32_t sl = 0; sl < valid_s; ++sl) {
            // 1. LayerNorm (without gamma/beta) -> cb_xn
            cb_reserve_back(cb_xn, Kt);
            ln_prologue::layer_norm_row<LnCbs>(cb_xn, [](uint32_t) {});
            cb_push_back(cb_xn, Kt);

            // 2. [a_tile, b_tile] = bias_ab + cb_xn @ W_ab
            cb_wait_front(cb_xn, Kt);
            reconfig_data_format(cb_w, cb_xn);
            pack_reconfig_data_format(cb_b_raw);
            copy_tile_to_dst_init_short(cb_bias);
            tile_regs_acquire();
            copy_tile(cb_bias, 0, 0);
            copy_tile(cb_bias, 1, 1);
            mm_block_init_short(cb_xn, cb_w, false, 2, 1, Kt);
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_block(cb_xn, cb_w, k, k * 2, 0, false, 2, 1, Kt);
            }

            if constexpr (MASK_MODE == 0) {
                if (do_scale) {
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0, scale_bits);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_a_raw, 1);
                cb_reserve_back(cb_b_raw, 1);
                pack_tile(0, cb_a_raw);
                pack_tile(1, cb_b_raw);
                tile_regs_release();
                cb_push_back(cb_a_raw, 1);
                cb_push_back(cb_b_raw, 1);
                cb_pop_front(cb_xn, Kt);
            } else {
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_a_pre, 1);
                cb_reserve_back(cb_b_raw, 1);
                pack_tile(0, cb_a_pre);
                pack_tile(1, cb_b_raw);
                tile_regs_release();
                cb_push_back(cb_a_pre, 1);
                cb_push_back(cb_b_raw, 1);
                cb_pop_front(cb_xn, Kt);

                cb_wait_front(cb_a_pre, 1);
                cb_wait_front(cb_mask, 1);
                reconfig_data_format(cb_a_pre, cb_mask);
                pack_reconfig_data_format(cb_a_raw);
                if constexpr (MASK_MODE == 1) {
                    mul_tiles_bcast_scalar_init_short(cb_a_pre, cb_mask);
                } else {
                    mul_bcast_cols_init_short(cb_a_pre, cb_mask);
                }
                tile_regs_acquire();
                if constexpr (MASK_MODE == 1) {
                    mul_tiles_bcast_scalar(cb_a_pre, cb_mask, 0, 0, 0);
                } else {
                    mul_tiles_bcast_cols(cb_a_pre, cb_mask, 0, 0, 0);
                }
                if (do_scale) {
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0, scale_bits);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_a_raw, 1);
                pack_tile(0, cb_a_raw);
                tile_regs_release();
                cb_push_back(cb_a_raw, 1);
                cb_pop_front(cb_a_pre, 1);
                cb_pop_front(cb_mask, 1);
            }
        }

        // 3. Transpose shuffled 32-tile stages [s, c] -> [c, s] for a and b
        transpose_stage(cb_a_stage);
        transpose_stage(cb_b_stage);
    }
}
