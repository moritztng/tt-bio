// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln backward compute (tt_bio/rms_adaln.py):
// Given (x, d, g_pre), computes:
//   rstd     = rsqrt(mean(x^2) + eps)
//   xn       = x * rstd,  s = sigmoid(g_pre),  dxn = d * s
//   dg_pre   = dxn * xn * (1 - s)
//   dot_rstd = mean(dxn * xn) * rstd
//   dx       = dxn * rstd - xn * dot_rstd
// Uses systolic matmul row reductions, P-way cross-core L1 reduction, 8-reg full-sync fp32 DEST,
// and single-pass minimax-exp SFPU (rms_adaln_bw_sfpu_tile).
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
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(2);  // fp32 bits of p2/C, or 0
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(3);  // fp32 bits of eps
constexpr uint32_t BLK = get_compile_time_arg_val(4);
constexpr uint32_t BLK2 = get_compile_time_arg_val(5);
constexpr uint32_t D_IS_FP32 = get_compile_time_arg_val(6);
constexpr uint32_t BLK4 = get_compile_time_arg_val(7);

constexpr uint32_t cb_x = tt::CBIndex::c_0;
constexpr uint32_t cb_d = tt::CBIndex::c_1;
constexpr uint32_t cb_g = tt::CBIndex::c_2;
constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
constexpr uint32_t cb_rstd = tt::CBIndex::c_4;
constexpr uint32_t cb_dot = tt::CBIndex::c_5;
constexpr uint32_t cb_norm = tt::CBIndex::c_6;
constexpr uint32_t cb_dxn = tt::CBIndex::c_7;
constexpr uint32_t cb_tmp = tt::CBIndex::c_8;
constexpr uint32_t cb_partial = tt::CBIndex::c_9;
constexpr uint32_t cb_peer_in1 = tt::CBIndex::c_10;
constexpr uint32_t cb_peer_in2 = tt::CBIndex::c_11;
constexpr uint32_t cb_bcast_out = tt::CBIndex::c_12;
constexpr uint32_t cb_dx = tt::CBIndex::c_16;
constexpr uint32_t cb_dg = tt::CBIndex::c_17;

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
        // 1. x^2 -> cb_tmp (fp32), systolic row reduction -> rstd
        cb_wait_front(cb_x, KT_LOCAL);
        reconfig_data_format(cb_x, cb_x);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_x, cb_x);
        cb_reserve_back(cb_tmp, KT_LOCAL);
        for (uint32_t k0 = 0; k0 < KT_LOCAL; k0 += BLK) {
            const uint32_t n = (KT_LOCAL - k0 < BLK) ? (KT_LOCAL - k0) : BLK;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles(cb_x, cb_x, k0 + j, k0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_tmp);
            }
            tile_regs_release();
        }
        cb_push_back(cb_tmp, KT_LOCAL);

        cb_wait_front(cb_tmp, KT_LOCAL);
        if constexpr (P_WAYS == 1) {
            cb_reserve_back(cb_rstd, 1);
            tile_regs_acquire();
            mm_row_reduce(cb_tmp);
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
            cb_pop_front(cb_tmp, KT_LOCAL);
        } else {
            cb_reserve_back(cb_partial, 1);
            tile_regs_acquire();
            mm_row_reduce(cb_tmp);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_partial);
            pack_tile(0, cb_partial);
            tile_regs_release();
            cb_push_back(cb_partial, 1);
            cb_pop_front(cb_tmp, KT_LOCAL);

            if (p_idx == 0) {
                cb_wait_front(cb_partial, 1);
                cb_wait_front(cb_peer_in1, P_WAYS - 1);
                cb_reserve_back(cb_rstd, 1);
                cb_reserve_back(cb_bcast_out, 1);
                tile_regs_acquire();
                reconfig_data_format_srca(cb_partial);
                copy_tile_to_dst_init_short(cb_partial);
                copy_tile(cb_partial, 0, 0);
                add_binary_tile_init();
                for (uint32_t q = 0; q < P_WAYS - 1; ++q) {
                    copy_tile(cb_peer_in1, q, 1);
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
                cb_pop_front(cb_peer_in1, P_WAYS - 1);
                cb_push_back(cb_rstd, 1);
                cb_push_back(cb_bcast_out, 1);
            }
        }

        // 2. Single fused pass: xn, dxn=d*s, dg=dxn*xn*(1-s), tmp=dxn*xn in 8-reg fp32 DEST
        cb_wait_front(cb_rstd, 1);
        cb_wait_front(cb_g, KT_LOCAL);
        cb_wait_front(cb_d, KT_LOCAL);
        cb_reserve_back(cb_norm, KT_LOCAL);
        cb_reserve_back(cb_dxn, KT_LOCAL);
        cb_reserve_back(cb_tmp, KT_LOCAL);
        rms_adaln_sfpu_init();
        for (uint32_t k0 = 0; k0 < KT_LOCAL; k0 += BLK2) {
            const uint32_t m = (KT_LOCAL - k0 < BLK2) ? (KT_LOCAL - k0) : BLK2;
            cb_reserve_back(cb_dg, m);
            tile_regs_acquire();
            reconfig_data_format(cb_x, cb_rstd);
            mul_tiles_init(cb_x, cb_rstd);
            for (uint32_t j = 0; j < m; ++j) {
                mul_tiles(cb_x, cb_rstd, k0 + j, 0, 4 * j);  // DST[0], DST[4] = xn
            }
            reconfig_data_format_srca(cb_g);
            copy_tile_to_dst_init_short(cb_g);
            for (uint32_t j = 0; j < m; ++j) {
                copy_tile(cb_g, k0 + j, 4 * j + 2);  // DST[2], DST[6] = g
            }
            if constexpr (D_IS_FP32) {
                reconfig_data_format_srca(cb_d);
                copy_tile_to_dst_init_short(cb_d);
            }
            for (uint32_t j = 0; j < m; ++j) {
                copy_tile(cb_d, k0 + j, 4 * j + 1);  // DST[1], DST[5] = d
            }
            for (uint32_t j = 0; j < m; ++j) {
                rms_adaln_bw_sfpu_tile(4 * j);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_dg);
            for (uint32_t j = 0; j < m; ++j) {
                pack_tile(4 * j + 2, cb_dg);
            }
            pack_reconfig_data_format(cb_norm);
            for (uint32_t j = 0; j < m; ++j) {
                pack_tile(4 * j + 0, cb_norm);
                pack_tile(4 * j + 1, cb_dxn);
                pack_tile(4 * j + 3, cb_tmp);
            }
            tile_regs_release();
            cb_push_back(cb_dg, m);
        }
        cb_push_back(cb_norm, KT_LOCAL);
        cb_push_back(cb_dxn, KT_LOCAL);
        cb_push_back(cb_tmp, KT_LOCAL);
        cb_pop_front(cb_x, KT_LOCAL);
        cb_pop_front(cb_g, KT_LOCAL);
        cb_pop_front(cb_d, KT_LOCAL);

        // 3. dot_rstd = mean(dxn * xn) * rstd via systolic row reduction (+ optional P-way reduce)
        cb_wait_front(cb_tmp, KT_LOCAL);
        if constexpr (P_WAYS == 1) {
            cb_reserve_back(cb_dot, 1);
            tile_regs_acquire();
            mm_row_reduce(cb_tmp);
            if constexpr (MEAN_FIX != 0) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, MEAN_FIX);
            }
            reconfig_data_format_srca(cb_rstd);
            copy_tile_to_dst_init_short(cb_rstd);
            copy_tile(cb_rstd, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_dot);
            pack_tile(0, cb_dot);
            tile_regs_release();
            cb_push_back(cb_dot, 1);
            cb_pop_front(cb_tmp, KT_LOCAL);
        } else {
            cb_reserve_back(cb_partial, 1);
            tile_regs_acquire();
            mm_row_reduce(cb_tmp);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_partial);
            pack_tile(0, cb_partial);
            tile_regs_release();
            cb_push_back(cb_partial, 1);
            cb_pop_front(cb_tmp, KT_LOCAL);

            if (p_idx == 0) {
                cb_wait_front(cb_partial, 1);
                cb_wait_front(cb_peer_in2, P_WAYS - 1);
                cb_reserve_back(cb_dot, 1);
                cb_reserve_back(cb_bcast_out, 1);
                tile_regs_acquire();
                reconfig_data_format_srca(cb_partial);
                copy_tile_to_dst_init_short(cb_partial);
                copy_tile(cb_partial, 0, 0);
                add_binary_tile_init();
                for (uint32_t q = 0; q < P_WAYS - 1; ++q) {
                    copy_tile(cb_peer_in2, q, 1);
                    add_binary_tile(0, 1, 0);
                }
                if constexpr (MEAN_FIX != 0) {
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0, MEAN_FIX);
                }
                reconfig_data_format_srca(cb_rstd);
                copy_tile_to_dst_init_short(cb_rstd);
                copy_tile(cb_rstd, 0, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_dot);
                pack_tile(0, cb_dot);
                pack_tile(0, cb_bcast_out);
                tile_regs_release();
                cb_pop_front(cb_partial, 1);
                cb_pop_front(cb_peer_in2, P_WAYS - 1);
                cb_push_back(cb_dot, 1);
                cb_push_back(cb_bcast_out, 1);
            }
        }

        // 4. Single fused pass: dx = dxn * rstd - xn * dot_rstd -> cb_dx (bf16, BLK4=2 double-buffered)
        cb_wait_front(cb_dot, 1);
        cb_wait_front(cb_norm, KT_LOCAL);
        cb_wait_front(cb_dxn, KT_LOCAL);
        reconfig_data_format(cb_dxn, cb_rstd);
        mul_tiles_init(cb_dxn, cb_rstd);
        pack_reconfig_data_format(cb_dx);
        for (uint32_t k0 = 0; k0 < KT_LOCAL; k0 += BLK4) {
            const uint32_t n = (KT_LOCAL - k0 < BLK4) ? (KT_LOCAL - k0) : BLK4;
            cb_reserve_back(cb_dx, n);
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles(cb_dxn, cb_rstd, k0 + j, 0, j);         // DST[0..n-1] = dxn * rstd
            }
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles(cb_norm, cb_dot, k0 + j, 0, BLK4 + j);  // DST[BLK4..BLK4+n-1] = xn * dot_rstd
            }
            sub_binary_tile_init();
            for (uint32_t j = 0; j < n; ++j) {
                sub_binary_tile(j, BLK4 + j, j);                  // DST[0..n-1] = dx
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_dx);
            }
            tile_regs_release();
            cb_push_back(cb_dx, n);
        }
        cb_pop_front(cb_norm, KT_LOCAL);
        cb_pop_front(cb_dxn, KT_LOCAL);
        cb_pop_front(cb_dot, 1);
        cb_pop_front(cb_rstd, 1);
    }
}
