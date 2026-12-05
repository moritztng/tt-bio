// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln forward compute (tt_bio/rms_adaln.py):
// Computes `out = rms_norm(x, eps) * sigmoid(g_pre) + beta` in fp32 DEST, packing bf16 to cb_out.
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
constexpr uint32_t cb_g = tt::CBIndex::c_1;
constexpr uint32_t cb_b = tt::CBIndex::c_2;
constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
constexpr uint32_t cb_sq = tt::CBIndex::c_4;
constexpr uint32_t cb_rstd = tt::CBIndex::c_5;
constexpr uint32_t cb_out = tt::CBIndex::c_16;

void kernel_main() {
    const uint32_t nr = get_arg_val<uint32_t>(0);
    binary_op_init_common(cb_x, cb_scaler, cb_rstd);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t r = 0; r < nr; ++r) {
        // 1. x^2 -> cb_sq (fp32)
        cb_wait_front(cb_x, KT);
        reconfig_data_format(cb_x, cb_x);
        pack_reconfig_data_format(cb_sq);
        mul_tiles_init(cb_x, cb_x);
        cb_reserve_back(cb_sq, KT);
        for (uint32_t k0 = 0; k0 < KT; k0 += BLK) {
            const uint32_t n = (KT - k0 < BLK) ? (KT - k0) : BLK;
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
        cb_push_back(cb_sq, KT);

        // 2. rstd = rsqrt(mean(x^2) + eps) -> cb_rstd (fp32)
        cb_wait_front(cb_sq, KT);
        reconfig_data_format(cb_sq, cb_scaler);
        pack_reconfig_data_format(cb_rstd);
        cb_reserve_back(cb_rstd, 1);
        tile_regs_acquire();
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, cb_rstd);
        for (uint32_t k = 0; k < KT; ++k) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, k, 0, 0);
        }
        reduce_uninit<true>(cb_sq);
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
        cb_pop_front(cb_sq, KT);

        // 3. out = (x * rstd) * sigmoid(g_pre) + beta -> cb_out (bf16), 2 tiles per DEST acquire
        cb_wait_front(cb_rstd, 1);
        pack_reconfig_data_format(cb_out);
        for (uint32_t k0 = 0; k0 < KT; k0 += BLK) {
            const uint32_t n = (KT - k0 < BLK) ? (KT - k0) : BLK;
            cb_wait_front(cb_g, n);
            cb_wait_front(cb_b, n);
            cb_reserve_back(cb_out, n);
            for (uint32_t j = 0; j < n; j += 2) {
                const uint32_t m = (n - j >= 2) ? 2 : 1;
                tile_regs_acquire();
                reconfig_data_format(cb_x, cb_rstd);
                mul_bcast_cols_init_short(cb_x, cb_rstd);
                for (uint32_t t = 0; t < m; ++t) {
                    mul_tiles_bcast_cols(cb_x, cb_rstd, k0 + j + t, 0, t);
                }
                copy_tile_to_dst_init_short_with_dt(cb_rstd, cb_g);
                for (uint32_t t = 0; t < m; ++t) {
                    copy_tile(cb_g, j + t, 2 + t);
                }
                sigmoid_tile_init();
                for (uint32_t t = 0; t < m; ++t) {
                    sigmoid_tile(2 + t);
                }
                mul_binary_tile_init();
                for (uint32_t t = 0; t < m; ++t) {
                    mul_binary_tile(t, 2 + t, t);
                }
                copy_tile_to_dst_init_short(cb_b);
                for (uint32_t t = 0; t < m; ++t) {
                    copy_tile(cb_b, j + t, 2 + t);
                }
                add_binary_tile_init();
                for (uint32_t t = 0; t < m; ++t) {
                    add_binary_tile(t, 2 + t, t);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < m; ++t) {
                    pack_tile(t, cb_out);
                }
                tile_regs_release();
            }
            cb_push_back(cb_out, n);
            cb_pop_front(cb_g, n);
            cb_pop_front(cb_b, n);
        }
        cb_pop_front(cb_x, KT);
        cb_pop_front(cb_rstd, 1);
    }
}
