// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused ReLU backward + bias-grad compute (tt_bio/rfd4/pair_trans_fused.py):
// Computes dh = (h > 0) ? dout : 0 AND accumulates db_partial = sum_rows(dh) in exact fp32 L1
// (UnpackToDestFp32 on cb_acc), eliminating the extra DRAM read of dh for ag._sum_leading.
#include <cstdint>

#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/comp.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t BLK = get_compile_time_arg_val(1);
    constexpr uint32_t CH4 = (Wt % 4 == 0) ? 4 : ((Wt % 2 == 0) ? 2 : 1);

    constexpr uint32_t cb_d = tt::CBIndex::c_0;
    constexpr uint32_t cb_h = tt::CBIndex::c_1;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;
    constexpr uint32_t cb_acc = tt::CBIndex::c_3;   // 2 * Wt fp32 tiles, UnpackToDestFp32
    constexpr uint32_t cb_tmp = tt::CBIndex::c_4;   // Wt fp32 tiles, Default unpack for REDUCE_COL
    constexpr uint32_t cb_out = tt::CBIndex::c_16;  // 2 * BLK output tiles
    constexpr uint32_t cb_wo = tt::CBIndex::c_17;   // Wt fp32 bias-grad partial tiles

    const uint32_t num_rows = get_arg_val<uint32_t>(0);

    binary_op_init_common(cb_d, cb_scaler, cb_out);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t r = 0; r < num_rows; ++r) {
        if (r > 0) {
            cb_wait_front(cb_acc, Wt);
        }
        cb_reserve_back(cb_acc, Wt);

        for (uint32_t k0 = 0; k0 < Wt; k0 += BLK) {
            const uint32_t n = (Wt - k0 < BLK) ? (Wt - k0) : BLK;
            cb_wait_front(cb_h, n);
            cb_wait_front(cb_d, n);
            cb_reserve_back(cb_out, n);

            for (uint32_t j = 0; j < n; ++j) {
                tile_regs_acquire();
                reconfig_data_format_srca(cb_h);
                copy_tile_to_dst_init_short(cb_h);
                copy_tile(cb_h, j, 0);
                gtz_tile_init();
                gtz_tile(0);

                reconfig_data_format_srca(cb_d);
                copy_tile_to_dst_init_short(cb_d);
                copy_tile(cb_d, j, 1);
                mul_binary_tile_init();
                mul_binary_tile(1, 0, 0);  // reg 0 = dh (fp32)

                if (r > 0) {
                    reconfig_data_format_srca(cb_acc);
                    copy_tile_to_dst_init_short(cb_acc);
                    copy_tile(cb_acc, k0 + j, 2);  // exact fp32 unpack
                    add_binary_tile_init();
                    add_binary_tile(0, 2, 2);  // reg 2 = acc + dh
                }
                tile_regs_commit();

                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                pack_tile(0, cb_out);
                pack_reconfig_data_format(cb_acc);
                pack_tile(r == 0 ? 0 : 2, cb_acc);
                tile_regs_release();
            }

            cb_pop_front(cb_h, n);
            cb_pop_front(cb_d, n);
            cb_push_back(cb_out, n);
        }

        cb_push_back(cb_acc, Wt);
        if (r > 0) {
            cb_pop_front(cb_acc, Wt);
        }
    }

    if (num_rows > 0) {
        // Stage cb_acc (UnpackToDestFp32) into cb_tmp (Default unpack) for REDUCE_COL.
        cb_wait_front(cb_acc, Wt);
        reconfig_data_format_srca(cb_acc);
        pack_reconfig_data_format(cb_tmp);
        copy_tile_to_dst_init_short(cb_acc);
        cb_reserve_back(cb_tmp, Wt);
        for (uint32_t i = 0; i < Wt; i += CH4) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < CH4; ++k) {
                copy_tile(cb_acc, i + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < CH4; ++k) {
                pack_tile(k, cb_tmp);
            }
            tile_regs_release();
        }
        cb_push_back(cb_tmp, Wt);
        cb_pop_front(cb_acc, Wt);

        // Reduce each tile's 32 rows into row 0 (scaler = 1.0 -> exact sum).
        cb_wait_front(cb_tmp, Wt);
        reconfig_data_format(cb_tmp, cb_scaler);
        pack_reconfig_data_format(cb_wo);
        cb_reserve_back(cb_wo, Wt);
        for (uint32_t i = 0; i < Wt; i += CH4) {
            tile_regs_acquire();
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_tmp, cb_scaler, cb_wo);
            for (uint32_t k = 0; k < CH4; ++k) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_tmp, cb_scaler, i + k, 0, k);
            }
            reduce_uninit<true>();
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < CH4; ++k) {
                pack_tile(k, cb_wo);
            }
            tile_regs_release();
        }
        cb_push_back(cb_wo, Wt);
        cb_pop_front(cb_tmp, Wt);
    }
}
