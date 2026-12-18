// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln forward compute (tt_bio/rms_adaln.py):
// Computes `out = rms_norm(x, eps) * sigmoid(g_pre) + beta` in fp32 DEST (full-sync 8 DST regs):
//   1. x^2 -> cb_sq (BLK=4)
//   2. Systolic matmul row reduction (`matmul_tiles(cb_sq, cb_scaler)` -> fills all 32 cols!)
//      + optional P-way cross-core sum on leader -> rstd
//   3. Single-pass fused epilogue in 8-reg fp32 DEST using rms_adaln_fwd_sfpu_tile (2 tiles/acquire,
//      32-instr minimax-exp sigmoid + FMA + RNE bf16, zero cb_s/cb_prod L1 spills).
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "rms_adaln_sfpu.hpp"

constexpr uint32_t KT_LOCAL = get_compile_time_arg_val(0);
constexpr uint32_t P_WAYS = get_compile_time_arg_val(1);
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(2);  // fp32 bits of p2/C, or 0 if power-of-2
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(3);  // fp32 bits of eps
constexpr uint32_t BLK = get_compile_time_arg_val(4);
constexpr uint32_t BLK2 = get_compile_time_arg_val(5);

constexpr uint32_t cb_x = tt::CBIndex::c_0;
constexpr uint32_t cb_g = tt::CBIndex::c_1;
constexpr uint32_t cb_b = tt::CBIndex::c_2;
constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
constexpr uint32_t cb_sq = tt::CBIndex::c_4;
constexpr uint32_t cb_rstd = tt::CBIndex::c_5;
constexpr uint32_t cb_partial = tt::CBIndex::c_6;
constexpr uint32_t cb_peer_in = tt::CBIndex::c_7;
constexpr uint32_t cb_bcast_out = tt::CBIndex::c_8;
constexpr uint32_t cb_out = tt::CBIndex::c_16;

ALWI void mm_row_reduce(uint32_t in_cb) {
    reconfig_data_format(cb_scaler, in_cb);
    mm_init_short(in_cb, cb_scaler);
    for (uint32_t k = 0; k < KT_LOCAL; ++k) {
        matmul_tiles(in_cb, cb_scaler, k, 0, 0);
    }
}

void kernel_main() {
    const uint32_t nr = get_arg_val<uint32_t>(0);
    const uint32_t p_idx = get_arg_val<uint32_t>(1);

    binary_op_init_common(cb_scaler, cb_x, cb_rstd);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t r = 0; r < nr; ++r) {
        // 1. x^2 -> cb_sq (fp32)
        cb_wait_front(cb_x, KT_LOCAL);
        reconfig_data_format(cb_x, cb_x);
        pack_reconfig_data_format(cb_sq);
        mul_tiles_init(cb_x, cb_x);
        cb_reserve_back(cb_sq, KT_LOCAL);
        for (uint32_t k0 = 0; k0 < KT_LOCAL; k0 += BLK) {
            const uint32_t n = (KT_LOCAL - k0 < BLK) ? (KT_LOCAL - k0) : BLK;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles(cb_x, cb_x, k0 + j, k0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_sq);
            }
            tile_regs_release();
        }
        cb_push_back(cb_sq, KT_LOCAL);

        // 2. Systolic row reduction -> rstd (with optional P-way cross-core reduce)
        cb_wait_front(cb_sq, KT_LOCAL);
        if constexpr (P_WAYS == 1) {
            cb_reserve_back(cb_rstd, 1);
            tile_regs_acquire();
            mm_row_reduce(cb_sq);
            binop_with_scalar_tile_init();
            if constexpr (MEAN_FIX != 0) {
                mul_unary_tile(0, MEAN_FIX);
            }
            add_unary_tile(0, EPS_BITS);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_rstd);
            pack_tile(0, cb_rstd);
            tile_regs_release();
            cb_push_back(cb_rstd, 1);
            cb_pop_front(cb_sq, KT_LOCAL);
        } else {
            cb_reserve_back(cb_partial, 1);
            tile_regs_acquire();
            mm_row_reduce(cb_sq);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_partial);
            pack_tile(0, cb_partial);
            tile_regs_release();
            cb_push_back(cb_partial, 1);
            cb_pop_front(cb_sq, KT_LOCAL);

            if (p_idx == 0) {
                cb_wait_front(cb_partial, 1);
                cb_wait_front(cb_peer_in, P_WAYS - 1);
                cb_reserve_back(cb_rstd, 1);
                cb_reserve_back(cb_bcast_out, 1);
                tile_regs_acquire();
                reconfig_data_format_srca(cb_partial);
                copy_tile_to_dst_init_short(cb_partial);
                copy_tile(cb_partial, 0, 0);
                add_binary_tile_init();
                for (uint32_t q = 0; q < P_WAYS - 1; ++q) {
                    copy_tile(cb_peer_in, q, 1);
                    add_binary_tile(0, 1, 0);
                }
                binop_with_scalar_tile_init();
                if constexpr (MEAN_FIX != 0) {
                    mul_unary_tile(0, MEAN_FIX);
                }
                add_unary_tile(0, EPS_BITS);
                rsqrt_tile_init();
                rsqrt_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_rstd);
                pack_tile(0, cb_rstd);
                pack_tile(0, cb_bcast_out);
                tile_regs_release();
                cb_pop_front(cb_partial, 1);
                cb_pop_front(cb_peer_in, P_WAYS - 1);
                cb_push_back(cb_rstd, 1);
                cb_push_back(cb_bcast_out, 1);
            }
        }

        // 3. Single-pass fused epilogue: out = (x * rstd) * phi(g) + beta -> cb_out (bf16)
        cb_wait_front(cb_rstd, 1);
        cb_wait_front(cb_g, KT_LOCAL);
        cb_wait_front(cb_b, KT_LOCAL);
        pack_reconfig_data_format(cb_out);
#ifdef RMS_ADALN_PRE_SIGMOID
        constexpr bool kPreSigmoid = true;
#else
        constexpr bool kPreSigmoid = false;
        rms_adaln_sfpu_init();
#endif
        for (uint32_t k0 = 0; k0 < KT_LOCAL; k0 += BLK2) {
            const uint32_t m = (KT_LOCAL - k0 < BLK2) ? (KT_LOCAL - k0) : BLK2;
            cb_reserve_back(cb_out, m);
            tile_regs_acquire();
            reconfig_data_format(cb_x, cb_rstd);
            mul_tiles_init(cb_x, cb_rstd);
            for (uint32_t j = 0; j < m; ++j) {
                mul_tiles(cb_x, cb_rstd, k0 + j, 0, 3 * j);  // DST[0], DST[3] = xn
            }
            reconfig_data_format_srca(cb_g);
            copy_tile_to_dst_init_short(cb_g);
            for (uint32_t j = 0; j < m; ++j) {
                copy_tile(cb_g, k0 + j, 3 * j + 1);  // DST[1], DST[4] = g (or sigmoid(g))
                copy_tile(cb_b, k0 + j, 3 * j + 2);  // DST[2], DST[5] = beta
            }
            for (uint32_t j = 0; j < m; ++j) {
                rms_adaln_fwd_sfpu_tile<kPreSigmoid>(3 * j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < m; ++j) {
                pack_tile(3 * j, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, m);
        }
        cb_pop_front(cb_x, KT_LOCAL);
        cb_pop_front(cb_rstd, 1);
        cb_pop_front(cb_g, KT_LOCAL);
        cb_pop_front(cb_b, KT_LOCAL);
    }
}
