// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused QKV Head-Merge (+ optional inverse NeoX RoPE + optional QK-RMSNorm backward) compute.
// Hybrid FPU + SFPU design:
//   - Hardware FPU reduce_tile<REDUCE_ROW> (~1 us) replaces sfpu_reduce (~110 us) for both rstd and b.
//   - Computes gg = g_in * gamma once via hardware unary_bcast<ROW> (2 tiles/acquire), then reuses
//     cb_gg for both b = mean(gg * norm) and dx = (gg - norm * b) * rstd (zero redundant gamma bcast).
#include <cstdint>

#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t DO_RMS = get_compile_time_arg_val(1);
constexpr uint32_t DO_ROPE = get_compile_time_arg_val(2);
constexpr uint32_t DO_W = get_compile_time_arg_val(3);
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(4);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(5);

constexpr uint32_t cb_x = 0, cb_g = 1, cb_gamma = 2, cb_scaler = 3,
                   cb_cos = 5, cb_sin = 6, cb_red = 7,
                   cb_rstd_raw = 8, cb_rstd = 9, cb_norm = 10,
                   cb_b_raw = 11, cb_b = 12, cb_xc = 13, cb_gg = 14,
                   cb_out = 16, cb_acc_gn = 17;

ALWI void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    if (num_rows == 0 || role == 2 || (DO_RMS == 0 && DO_ROPE == 0)) {
        return;
    }

    binary_op_init_common(cb_g, cb_g, cb_out);
    if constexpr (DO_RMS) {
        cb_wait_front(cb_scaler, 1);
        cb_wait_front(cb_gamma, Kt);
    }

    for (uint32_t r = 0; r < num_rows; ++r) {
        if constexpr (DO_ROPE) {
            constexpr uint32_t dst_rope = DO_RMS ? cb_xc : cb_out;
            cb_wait_front(cb_g, Kt);
            cb_wait_front(cb_cos, 1);
            cb_wait_front(cb_sin, 1);
            pack_reconfig_data_format(dst_rope);
            cb_reserve_back(dst_rope, Kt);
            for (uint32_t a = 0; a < Kt; a += 2) {
                tile_regs_acquire();
                load(cb_g, a, 0);
                load(cb_cos, 0, 1);
                load(cb_g, a + 1, 2);
                load(cb_sin, 0, 3);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                mul_binary_tile(2, 3, 2);
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, dst_rope);
                tile_regs_release();

                tile_regs_acquire();
                load(cb_g, a + 1, 0);
                load(cb_cos, 0, 1);
                load(cb_g, a, 2);
                load(cb_sin, 0, 3);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                mul_binary_tile(2, 3, 2);
                sub_binary_tile_init();
                sub_binary_tile(0, 2, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, dst_rope);
                tile_regs_release();
            }
            cb_push_back(dst_rope, Kt);
            cb_pop_front(cb_g, Kt);
            cb_pop_front(cb_cos, 1);
            cb_pop_front(cb_sin, 1);
            if constexpr (!DO_RMS) {
                continue;
            }
        }

        constexpr uint32_t g_in = DO_ROPE ? cb_xc : cb_g;
        cb_wait_front(cb_x, Kt);

        // 2a. rstd = rsqrt(mean(x^2) + eps) via 1-tile FPU reduce_tile<REDUCE_ROW>.
        cb_reserve_back(cb_red, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_x);
        copy_tile_to_dst_init_short(cb_x);
        copy_tile(cb_x, 0, 0);
        square_tile_init();
        square_tile(0);
        for (uint32_t k = 1; k < Kt; ++k) {
            copy_tile(cb_x, k, 1);
            square_tile(1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            square_tile_init();
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_red);
        pack_tile(0, cb_red);
        tile_regs_release();
        cb_push_back(cb_red, 1);

        cb_wait_front(cb_red, 1);
        cb_reserve_back(cb_rstd_raw, 1);
        reconfig_data_format(cb_red, cb_scaler);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red, cb_scaler, cb_rstd_raw);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red, cb_scaler, 0, 0, 0);
        reduce_uninit();
        binop_with_scalar_tile_init();
        if constexpr (MEAN_FIX != 0) mul_unary_tile(0, MEAN_FIX);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_rstd_raw);
        pack_tile(0, cb_rstd_raw);
        tile_regs_release();
        cb_push_back(cb_rstd_raw, 1);
        cb_pop_front(cb_red, 1);

        cb_wait_front(cb_rstd, 1);
        cb_wait_front(g_in, Kt);

        // 2b. norm = x * rstd (-> cb_norm) AND optional acc_gn += g_in * norm.
        if constexpr (DO_W) {
            if (r > 0) cb_wait_front(cb_acc_gn, Kt);
            cb_reserve_back(cb_acc_gn, Kt);
        }
        cb_reserve_back(cb_norm, Kt);
        pack_reconfig_data_format(cb_norm);
        if (r == 0) {
            for (uint32_t k = 0; k < Kt; k += 2) {
                const uint32_t m = (Kt - k >= 2) ? 2 : 1;
                tile_regs_acquire();
                reconfig_data_format_srca(cb_x);
                copy_tile_to_dst_init_short(cb_x);
                for (uint32_t t = 0; t < m; ++t) copy_tile(cb_x, k + t, t);
                load(cb_rstd, 0, 2);
                mul_binary_tile_init();
                for (uint32_t t = 0; t < m; ++t) mul_binary_tile(t, 2, t);
                if constexpr (DO_W) {
                    reconfig_data_format_srca(g_in);
                    copy_tile_to_dst_init_short(g_in);
                    for (uint32_t t = 0; t < m; ++t) copy_tile(g_in, k + t, 2 + t);
                    mul_binary_tile_init();
                    for (uint32_t t = 0; t < m; ++t) mul_binary_tile(t, 2 + t, 2 + t);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < m; ++t) pack_tile(t, cb_norm);
                if constexpr (DO_W) {
                    for (uint32_t t = 0; t < m; ++t) pack_tile(2 + t, cb_acc_gn);
                }
                tile_regs_release();
            }
        } else {
            for (uint32_t k = 0; k < Kt; ++k) {
                tile_regs_acquire();
                load(cb_x, k, 0);
                load(cb_rstd, 0, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                if constexpr (DO_W) {
                    load(g_in, k, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 1);
                    load(cb_acc_gn, k, 2);
                    add_binary_tile_init();
                    add_binary_tile(1, 2, 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_norm);
                if constexpr (DO_W) {
                    pack_tile(1, cb_acc_gn);
                }
                tile_regs_release();
            }
        }
        cb_push_back(cb_norm, Kt);
        if constexpr (DO_W) {
            cb_push_back(cb_acc_gn, Kt);
            if (r > 0) cb_pop_front(cb_acc_gn, Kt);
        }
        cb_pop_front(cb_x, Kt);
        cb_wait_front(cb_norm, Kt);

        // 2c. Compute gg = g_in * gamma ONCE (2 tiles/acquire, fresh-DST unary_bcast<ROW>).
        pack_reconfig_data_format(cb_gg);
        cb_reserve_back(cb_gg, Kt);
        for (uint32_t k = 0; k < Kt; k += 2) {
            const uint32_t m = (Kt - k >= 2) ? 2 : 1;
            tile_regs_acquire();
            reconfig_data_format(cb_gamma, cb_gamma);
            unary_bcast_init<BroadcastType::ROW>(cb_gamma, cb_gg);
            for (uint32_t t = 0; t < m; ++t) unary_bcast<BroadcastType::ROW>(cb_gamma, k + t, 2 + t);
            reconfig_data_format_srca(g_in);
            copy_tile_to_dst_init_short(g_in);
            for (uint32_t t = 0; t < m; ++t) copy_tile(g_in, k + t, t);
            mul_binary_tile_init();
            for (uint32_t t = 0; t < m; ++t) mul_binary_tile(t, 2 + t, t);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < m; ++t) pack_tile(t, cb_gg);
            tile_regs_release();
        }
        cb_push_back(cb_gg, Kt);
        cb_pop_front(g_in, Kt);
        cb_wait_front(cb_gg, Kt);

        // 2d. b = mean(gg * norm) via 1-tile FPU reduce_tile<REDUCE_ROW>.
        cb_reserve_back(cb_red, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_gg);
        copy_tile_to_dst_init_short(cb_gg);
        copy_tile(cb_gg, 0, 0);
        copy_tile(cb_norm, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        for (uint32_t k = 1; k < Kt; ++k) {
            copy_tile(cb_gg, k, 1);
            copy_tile(cb_norm, k, 2);
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            mul_binary_tile_init();
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_red);
        pack_tile(0, cb_red);
        tile_regs_release();
        cb_push_back(cb_red, 1);

        cb_wait_front(cb_red, 1);
        cb_reserve_back(cb_b_raw, 1);
        reconfig_data_format(cb_red, cb_scaler);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red, cb_scaler, cb_b_raw);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red, cb_scaler, 0, 0, 0);
        reduce_uninit();
        if constexpr (MEAN_FIX != 0) {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, MEAN_FIX);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_b_raw);
        pack_tile(0, cb_b_raw);
        tile_regs_release();
        cb_push_back(cb_b_raw, 1);
        cb_pop_front(cb_red, 1);

        cb_wait_front(cb_b, 1);

        // 2e. dx = (gg - norm * b) * rstd -> cb_out (all fp32, zero gamma bcast!).
        pack_reconfig_data_format(cb_out);
        cb_reserve_back(cb_out, Kt);
        reconfig_data_format_srca(cb_gg);
        copy_tile_to_dst_init_short(cb_gg);
        for (uint32_t k = 0; k < Kt; ++k) {
            tile_regs_acquire();
            copy_tile(cb_gg, k, 0);
            copy_tile(cb_norm, k, 1);
            copy_tile(cb_b, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            copy_tile(cb_rstd, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        }
        cb_push_back(cb_out, Kt);
        cb_pop_front(cb_gg, Kt);
        cb_pop_front(cb_norm, Kt);
        cb_pop_front(cb_b, 1);
        cb_pop_front(cb_rstd, 1);
    }
}
