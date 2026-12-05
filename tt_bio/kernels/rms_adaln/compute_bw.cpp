// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln backward compute (tt_bio/rms_adaln.py):
// Given (x, d, g_pre), computes:
//   rstd   = rsqrt(mean(x^2) + eps)
//   xn     = x * rstd
//   s      = sigmoid(g_pre)
//   dxn    = d * s
//   dg_pre = dxn * xn * (1 - s)
//   dx     = (dxn - xn * mean(dxn * xn)) * rstd
// All intermediates are fp32 in L1/DEST; dx and dg_pre are packed to bf16.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t KT = get_compile_time_arg_val(0);
constexpr uint32_t INV_K = get_compile_time_arg_val(1);     // fp32 bits of 1 / (KT * 32)
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(2);  // fp32 bits of eps
constexpr uint32_t BLK = get_compile_time_arg_val(3);

constexpr uint32_t cb_x = tt::CBIndex::c_0;
constexpr uint32_t cb_d = tt::CBIndex::c_1;
constexpr uint32_t cb_g = tt::CBIndex::c_2;
constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
constexpr uint32_t cb_rstd = tt::CBIndex::c_4;
constexpr uint32_t cb_dot = tt::CBIndex::c_5;
constexpr uint32_t cb_norm = tt::CBIndex::c_6;
constexpr uint32_t cb_dxn = tt::CBIndex::c_7;
constexpr uint32_t cb_tmp = tt::CBIndex::c_8;
constexpr uint32_t cb_dx = tt::CBIndex::c_16;
constexpr uint32_t cb_dg = tt::CBIndex::c_17;

void kernel_main() {
    const uint32_t nr = get_arg_val<uint32_t>(0);
    binary_op_init_common(cb_x, cb_scaler, cb_rstd);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t r = 0; r < nr; ++r) {
        // 1. x^2 -> cb_tmp (fp32), rstd = rsqrt(mean(x^2) + eps) -> cb_rstd (fp32)
        cb_wait_front(cb_x, KT);
        reconfig_data_format(cb_x, cb_x);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_x, cb_x);
        cb_reserve_back(cb_tmp, KT);
        for (uint32_t k0 = 0; k0 < KT; k0 += BLK) {
            const uint32_t n = (KT - k0 < BLK) ? (KT - k0) : BLK;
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
        cb_push_back(cb_tmp, KT);

        cb_wait_front(cb_tmp, KT);
        reconfig_data_format(cb_tmp, cb_scaler);
        pack_reconfig_data_format(cb_rstd);
        cb_reserve_back(cb_rstd, 1);
        tile_regs_acquire();
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_scaler, cb_rstd);
        for (uint32_t k = 0; k < KT; ++k) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_scaler, k, 0, 0);
        }
        reduce_uninit<true>(cb_tmp);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_K);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rstd);
        tile_regs_release();
        cb_push_back(cb_rstd, 1);
        cb_pop_front(cb_tmp, KT);

        // 2. xn = x * rstd -> cb_norm (fp32), pop cb_x
        cb_wait_front(cb_rstd, 1);
        reconfig_data_format(cb_x, cb_rstd);
        pack_reconfig_data_format(cb_norm);
        mul_bcast_cols_init_short(cb_x, cb_rstd);
        cb_reserve_back(cb_norm, KT);
        for (uint32_t k0 = 0; k0 < KT; k0 += BLK) {
            const uint32_t n = (KT - k0 < BLK) ? (KT - k0) : BLK;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles_bcast_cols(cb_x, cb_rstd, k0 + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_norm);
            }
            tile_regs_release();
        }
        cb_push_back(cb_norm, KT);
        cb_pop_front(cb_x, KT);

        // 3. Per tile: dxn = d * s -> cb_dxn, dxn * xn -> cb_tmp, dg = dxn * xn * (1 - s) -> cb_dg
        cb_wait_front(cb_d, KT);
        cb_wait_front(cb_g, KT);
        cb_wait_front(cb_norm, KT);
        cb_reserve_back(cb_dxn, KT);
        cb_reserve_back(cb_tmp, KT);
        for (uint32_t k0 = 0; k0 < KT; k0 += BLK) {
            const uint32_t n = (KT - k0 < BLK) ? (KT - k0) : BLK;
            cb_reserve_back(cb_dg, n);
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t k = k0 + j;
                tile_regs_acquire();
                reconfig_data_format_srca(cb_d);
                copy_tile_to_dst_init_short(cb_d);
                copy_tile(cb_d, k, 3);  // DST 3 = d
                reconfig_data_format_srca(cb_g);
                copy_tile_to_dst_init_short(cb_g);
                copy_tile(cb_g, k, 1);  // DST 1 = g
                reconfig_data_format_srca(cb_norm);
                copy_tile_to_dst_init_short(cb_norm);
                copy_tile(cb_norm, k, 2);  // DST 2 = xn
                sigmoid_tile_init();
                sigmoid_tile(1);  // DST 1 = s
                mul_binary_tile_init();
                mul_binary_tile(3, 1, 3);  // DST 3 = dxn = d * s
                mul_binary_tile(3, 2, 0);  // DST 0 = dxn * xn
                mul_binary_tile(0, 1, 2);  // DST 2 = dxn * xn * s
                sub_binary_tile_init();
                sub_binary_tile(0, 2, 2);  // DST 2 = dxn * xn * (1 - s) = dg
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_dxn);
                pack_tile(3, cb_dxn);
                pack_reconfig_data_format(cb_tmp);
                pack_tile(0, cb_tmp);
                pack_reconfig_data_format(cb_dg);
                pack_tile(2, cb_dg);
                tile_regs_release();
            }
            cb_push_back(cb_dg, n);
        }
        cb_push_back(cb_dxn, KT);
        cb_push_back(cb_tmp, KT);
        cb_pop_front(cb_d, KT);
        cb_pop_front(cb_g, KT);

        // 4. dot_rstd = mean(dxn * xn) * rstd -> cb_dot (fp32)
        cb_wait_front(cb_tmp, KT);
        reconfig_data_format(cb_tmp, cb_scaler);
        pack_reconfig_data_format(cb_dot);
        cb_reserve_back(cb_dot, 1);
        tile_regs_acquire();
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_scaler, cb_dot);
        for (uint32_t k = 0; k < KT; ++k) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_scaler, k, 0, 0);
        }
        reduce_uninit<true>(cb_tmp);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_K);  // DST 0 = mean(dxn * xn)
        reconfig_data_format_srca(cb_rstd);
        copy_tile_to_dst_init_short(cb_rstd);
        copy_tile(cb_rstd, 0, 1);  // DST 1 = rstd
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);  // DST 0 = dot * rstd
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_dot);
        tile_regs_release();
        cb_push_back(cb_dot, 1);
        cb_pop_front(cb_tmp, KT);

        // 5. dx = dxn * rstd - xn * (dot * rstd) -> cb_dx (bf16), 2 tiles per DEST acquire
        cb_wait_front(cb_dot, 1);
        cb_wait_front(cb_dxn, KT);
        pack_reconfig_data_format(cb_dx);
        for (uint32_t k0 = 0; k0 < KT; k0 += BLK) {
            const uint32_t n = (KT - k0 < BLK) ? (KT - k0) : BLK;
            cb_reserve_back(cb_dx, n);
            for (uint32_t j = 0; j < n; j += 2) {
                const uint32_t m = (n - j >= 2) ? 2 : 1;
                tile_regs_acquire();
                reconfig_data_format(cb_dxn, cb_rstd);
                mul_bcast_cols_init_short(cb_dxn, cb_rstd);
                for (uint32_t t = 0; t < m; ++t) {
                    mul_tiles_bcast_cols(cb_dxn, cb_rstd, k0 + j + t, 0, t);
                }
                reconfig_data_format(cb_norm, cb_dot);
                mul_bcast_cols_init_short(cb_norm, cb_dot);
                for (uint32_t t = 0; t < m; ++t) {
                    mul_tiles_bcast_cols(cb_norm, cb_dot, k0 + j + t, 0, 2 + t);
                }
                sub_binary_tile_init();
                for (uint32_t t = 0; t < m; ++t) {
                    sub_binary_tile(t, 2 + t, t);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < m; ++t) {
                    pack_tile(t, cb_dx);
                }
                tile_regs_release();
            }
            cb_push_back(cb_dx, n);
        }
        cb_pop_front(cb_norm, KT);
        cb_pop_front(cb_dxn, KT);
        cb_pop_front(cb_rstd, 1);
        cb_pop_front(cb_dot, 1);
    }
}
