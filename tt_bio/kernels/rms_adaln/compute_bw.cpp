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
// Uses BLK-tile (4-tile) DEST batching and FPU binary ops with zero inner-loop reconfigs.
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
constexpr uint32_t cb_s = tt::CBIndex::c_9;
constexpr uint32_t cb_prod = tt::CBIndex::c_10;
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

        // 3a. s = sigmoid(g_pre) -> cb_s (fp32), pop cb_g
        cb_wait_front(cb_g, KT);
        reconfig_data_format_srca(cb_g);
        copy_tile_to_dst_init_short(cb_g);
        sigmoid_tile_init();
        pack_reconfig_data_format(cb_s);
        cb_reserve_back(cb_s, KT);
        for (uint32_t k0 = 0; k0 < KT; k0 += BLK) {
            const uint32_t n = (KT - k0 < BLK) ? (KT - k0) : BLK;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                copy_tile(cb_g, k0 + j, j);
                sigmoid_tile(j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_s);
            }
            tile_regs_release();
        }
        cb_push_back(cb_s, KT);
        cb_pop_front(cb_g, KT);

        // 3b. dxn = d * s -> cb_dxn (fp32), pop cb_d
        cb_wait_front(cb_d, KT);
        cb_wait_front(cb_s, KT);
        reconfig_data_format(cb_d, cb_s);
        mul_tiles_init(cb_d, cb_s);
        pack_reconfig_data_format(cb_dxn);
        cb_reserve_back(cb_dxn, KT);
        for (uint32_t k0 = 0; k0 < KT; k0 += BLK) {
            const uint32_t n = (KT - k0 < BLK) ? (KT - k0) : BLK;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles(cb_d, cb_s, k0 + j, k0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_dxn);
            }
            tile_regs_release();
        }
        cb_push_back(cb_dxn, KT);
        cb_pop_front(cb_d, KT);

        // 3c. tmp = dxn * xn -> cb_tmp (fp32)
        cb_wait_front(cb_dxn, KT);
        cb_wait_front(cb_norm, KT);
        reconfig_data_format(cb_dxn, cb_norm);
        mul_tiles_init(cb_dxn, cb_norm);
        pack_reconfig_data_format(cb_tmp);
        cb_reserve_back(cb_tmp, KT);
        for (uint32_t k0 = 0; k0 < KT; k0 += BLK) {
            const uint32_t n = (KT - k0 < BLK) ? (KT - k0) : BLK;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles(cb_dxn, cb_norm, k0 + j, k0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_tmp);
            }
            tile_regs_release();
        }
        cb_push_back(cb_tmp, KT);

        // 3d. prod = tmp * s -> cb_prod (fp32), pop cb_s
        cb_wait_front(cb_tmp, KT);
        reconfig_data_format(cb_tmp, cb_s);
        mul_tiles_init(cb_tmp, cb_s);
        pack_reconfig_data_format(cb_prod);
        cb_reserve_back(cb_prod, KT);
        for (uint32_t k0 = 0; k0 < KT; k0 += BLK) {
            const uint32_t n = (KT - k0 < BLK) ? (KT - k0) : BLK;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles(cb_tmp, cb_s, k0 + j, k0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_prod);
            }
            tile_regs_release();
        }
        cb_push_back(cb_prod, KT);
        cb_pop_front(cb_s, KT);

        // 3e. dg = tmp - prod -> cb_dg (bf16), pop cb_prod
        cb_wait_front(cb_prod, KT);
        reconfig_data_format(cb_tmp, cb_prod);
        sub_tiles_init(cb_tmp, cb_prod);
        pack_reconfig_data_format(cb_dg);
        for (uint32_t k0 = 0; k0 < KT; k0 += BLK) {
            const uint32_t n = (KT - k0 < BLK) ? (KT - k0) : BLK;
            cb_reserve_back(cb_dg, n);
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                sub_tiles(cb_tmp, cb_prod, k0 + j, k0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_dg);
            }
            tile_regs_release();
            cb_push_back(cb_dg, n);
        }
        cb_pop_front(cb_prod, KT);

        // 4. dot_rstd = mean(dxn * xn) * rstd -> cb_dot (fp32), pop cb_tmp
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

        // 5a. tmp = xn * dot_rstd -> cb_tmp (fp32), pop cb_norm and cb_dot
        cb_wait_front(cb_dot, 1);
        reconfig_data_format(cb_norm, cb_dot);
        mul_bcast_cols_init_short(cb_norm, cb_dot);
        pack_reconfig_data_format(cb_tmp);
        cb_reserve_back(cb_tmp, KT);
        for (uint32_t k0 = 0; k0 < KT; k0 += BLK) {
            const uint32_t n = (KT - k0 < BLK) ? (KT - k0) : BLK;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles_bcast_cols(cb_norm, cb_dot, k0 + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_tmp);
            }
            tile_regs_release();
        }
        cb_push_back(cb_tmp, KT);
        cb_pop_front(cb_norm, KT);
        cb_pop_front(cb_dot, 1);

        // 5b. s = dxn * rstd -> cb_s (fp32), pop cb_dxn and cb_rstd
        reconfig_data_format(cb_dxn, cb_rstd);
        mul_bcast_cols_init_short(cb_dxn, cb_rstd);
        pack_reconfig_data_format(cb_s);
        cb_reserve_back(cb_s, KT);
        for (uint32_t k0 = 0; k0 < KT; k0 += BLK) {
            const uint32_t n = (KT - k0 < BLK) ? (KT - k0) : BLK;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles_bcast_cols(cb_dxn, cb_rstd, k0 + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_s);
            }
            tile_regs_release();
        }
        cb_push_back(cb_s, KT);
        cb_pop_front(cb_dxn, KT);
        cb_pop_front(cb_rstd, 1);

        // 5c. dx = s - tmp -> cb_dx (bf16), pop cb_s and cb_tmp
        cb_wait_front(cb_s, KT);
        cb_wait_front(cb_tmp, KT);
        reconfig_data_format(cb_s, cb_tmp);
        sub_tiles_init(cb_s, cb_tmp);
        pack_reconfig_data_format(cb_dx);
        for (uint32_t k0 = 0; k0 < KT; k0 += BLK) {
            const uint32_t n = (KT - k0 < BLK) ? (KT - k0) : BLK;
            cb_reserve_back(cb_dx, n);
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                sub_tiles(cb_s, cb_tmp, k0 + j, k0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_dx);
            }
            tile_regs_release();
            cb_push_back(cb_dx, n);
        }
        cb_pop_front(cb_s, KT);
        cb_pop_front(cb_tmp, KT);
    }
}
