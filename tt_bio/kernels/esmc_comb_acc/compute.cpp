// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// esmc_comb_acc compute: out = (FIRST ? 0 : acc) + wk * LayerNorm(x), fused in one kernel.
// Uses two-pass LN stats via ln_prologue.hpp with x resident in L1 (c_0).
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#define LN_FAST_MEAN 1
#define LN_FAST_VAR 1
#define LN_BLK 4
#define LN_RFID MathFidelity::HiFi2
#define LN_QFID MathFidelity::HiFi2
#define LN_CFID MathFidelity::HiFi2
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "../common/ln_prologue.hpp"

constexpr uint32_t KT = get_compile_time_arg_val(0);
constexpr uint32_t FIRST = get_compile_time_arg_val(1);
constexpr uint32_t BLK = get_compile_time_arg_val(2);

constexpr uint32_t cb_x = tt::CBIndex::c_0;
constexpr uint32_t cb_acc_in = tt::CBIndex::c_1;
constexpr uint32_t cb_scaler = tt::CBIndex::c_2;
constexpr uint32_t cb_eps = tt::CBIndex::c_3;
constexpr uint32_t cb_mean = tt::CBIndex::c_4;
constexpr uint32_t cb_var = tt::CBIndex::c_5;
constexpr uint32_t cb_rstd = tt::CBIndex::c_6;
constexpr uint32_t cb_rstd_w = tt::CBIndex::c_7;
constexpr uint32_t cb_xc = tt::CBIndex::c_8;
constexpr uint32_t cb_tmp = tt::CBIndex::c_9;
constexpr uint32_t cb_norm = tt::CBIndex::c_10;
constexpr uint32_t cb_out = tt::CBIndex::c_16;

struct AccCbs {
    static constexpr uint32_t Kt = KT, x = cb_x, gamma = cb_x, beta = cb_x,
        scaler = cb_scaler, eps = cb_eps, mean = cb_mean, var = cb_var,
        rstd = cb_rstd, xc = cb_xc, tmp = cb_tmp;
};

void kernel_main() {
    const uint32_t nr = get_arg_val<uint32_t>(0);
    const uint32_t wk_bits = get_arg_val<uint32_t>(1);
    if (nr == 0) return;

    binary_op_init_common(cb_x, cb_scaler, cb_tmp);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t ri = 0; ri < nr; ++ri) {
        ln_prologue::row_stats<AccCbs, true>();

        reconfig_data_format_srca(cb_rstd);
        pack_reconfig_data_format(cb_rstd_w);
        copy_tile_to_dst_init_short(cb_rstd);
        cb_reserve_back(cb_rstd_w, 1);
        tile_regs_acquire();
        copy_tile(cb_rstd, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, wk_bits);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rstd_w);
        tile_regs_release();
        cb_push_back(cb_rstd_w, 1);
        cb_pop_front(cb_rstd, 1);

        cb_wait_front(cb_rstd_w, 1);
        for (uint32_t i0 = 0; i0 < KT; i0 += BLK) {
            const uint32_t n = (KT - i0 < BLK) ? (KT - i0) : BLK;
            if constexpr (FIRST) {
                reconfig_data_format(cb_xc, cb_rstd_w);
                pack_reconfig_data_format(cb_out);
                mul_bcast_cols_init_short(cb_xc, cb_rstd_w);
                ln_prologue::mul_math_init<BroadcastType::COL, MathFidelity::HiFi2>(cb_xc, cb_rstd_w);
                cb_reserve_back(cb_out, n);
                tile_regs_acquire();
                for (uint32_t j = 0; j < n; ++j) {
                    ln_prologue::mul<BroadcastType::COL, MathFidelity::HiFi2>(cb_xc, cb_rstd_w, i0 + j, 0, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, n);
            } else {
                reconfig_data_format(cb_xc, cb_rstd_w);
                pack_reconfig_data_format(cb_norm);
                mul_bcast_cols_init_short(cb_xc, cb_rstd_w);
                ln_prologue::mul_math_init<BroadcastType::COL, MathFidelity::HiFi2>(cb_xc, cb_rstd_w);
                cb_reserve_back(cb_norm, n);
                tile_regs_acquire();
                for (uint32_t j = 0; j < n; ++j) {
                    ln_prologue::mul<BroadcastType::COL, MathFidelity::HiFi2>(cb_xc, cb_rstd_w, i0 + j, 0, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_norm);
                tile_regs_release();
                cb_push_back(cb_norm, n);

                cb_wait_front(cb_norm, n);
                cb_wait_front(cb_acc_in, n);
                cb_reserve_back(cb_out, n);
                binary_op_init_common(cb_acc_in, cb_norm, cb_out);
                add_tiles_init(cb_acc_in, cb_norm, false);
                tile_regs_acquire();
                for (uint32_t j = 0; j < n; ++j) {
                    add_tiles(cb_acc_in, cb_norm, j, j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_out);
                tile_regs_release();
                cb_pop_front(cb_acc_in, n);
                cb_pop_front(cb_norm, n);
                cb_push_back(cb_out, n);
            }
        }
        cb_pop_front(cb_xc, KT);
        cb_pop_front(cb_rstd_w, 1);
    }
}
