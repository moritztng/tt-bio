// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused QKV Head-Merge (+ optional inverse NeoX RoPE + optional QK-RMSNorm backward) compute.
// Uses hardware unary_bcast<BroadcastType::ROW> for gamma (zero RISC-V loop) and
// UnpackToDestFp32 + SFPU ops for full 24-bit IEEE fp32 accuracy.
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t DO_RMS = get_compile_time_arg_val(1);
constexpr uint32_t DO_ROPE = get_compile_time_arg_val(2);
constexpr uint32_t DO_W = get_compile_time_arg_val(3);
constexpr uint32_t INV_K = get_compile_time_arg_val(4);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(5);

constexpr uint32_t cb_x = 0, cb_g = 1, cb_gamma = 2,
                   cb_cos = 5, cb_sin = 6,
                   cb_rstd_raw = 8, cb_rstd = 9, cb_norm = 10,
                   cb_b_raw = 11, cb_b = 12, cb_xc = 13,
                   cb_out = 16, cb_acc_gn = 17, cb_wo_gn = 18;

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

        // 2a. rstd = rsqrt(mean(x^2) + eps)
        cb_reserve_back(cb_rstd_raw, 1);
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
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_K);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_rstd_raw);
        pack_tile(0, cb_rstd_raw);
        tile_regs_release();
        cb_push_back(cb_rstd_raw, 1);

        cb_wait_front(cb_rstd, 1);
        cb_wait_front(g_in, Kt);

        // 2b. norm = x * rstd (-> cb_norm) AND optional acc_gn += g_in * norm
        if constexpr (DO_W) {
            if (r > 0) cb_wait_front(cb_acc_gn, Kt);
            cb_reserve_back(cb_acc_gn, Kt);
        }
        cb_reserve_back(cb_norm, Kt);
        for (uint32_t k = 0; k < Kt; ++k) {
            tile_regs_acquire();
            load(cb_x, k, 0);
            load(cb_rstd, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);  // DST[0] = norm[k]
            if constexpr (DO_W) {
                load(g_in, k, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 1);  // DST[1] = g_in[k] * norm[k]
                if (r > 0) {
                    load(cb_acc_gn, k, 2);
                    add_binary_tile_init();
                    add_binary_tile(1, 2, 1);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_norm);
            pack_tile(0, cb_norm);
            if constexpr (DO_W) {
                pack_reconfig_data_format(cb_acc_gn);
                pack_tile(1, cb_acc_gn);
            }
            tile_regs_release();
        }
        cb_push_back(cb_norm, Kt);
        if constexpr (DO_W) {
            cb_push_back(cb_acc_gn, Kt);
            if (r > 0) cb_pop_front(cb_acc_gn, Kt);
        }
        cb_pop_front(cb_x, Kt);
        cb_wait_front(cb_norm, Kt);

        // 2c. b = mean(g_in * gamma * norm) using hardware ROW broadcast on gamma
        cb_reserve_back(cb_b_raw, 1);
        tile_regs_acquire();
        load(g_in, 0, 0);
        reconfig_data_format(cb_gamma, cb_gamma);
        unary_bcast_init<BroadcastType::ROW>(cb_gamma, cb_b_raw);
        unary_bcast<BroadcastType::ROW>(cb_gamma, 0, 1);
        load(cb_norm, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        mul_binary_tile(0, 2, 0);
        for (uint32_t k = 1; k < Kt; ++k) {
            load(g_in, k, 1);
            sub_binary_tile_init();
            sub_binary_tile(2, 2, 2);
            reconfig_data_format(cb_gamma, cb_gamma);
            unary_bcast_init<BroadcastType::ROW>(cb_gamma, cb_b_raw);
            unary_bcast<BroadcastType::ROW>(cb_gamma, k, 2);
            load(cb_norm, k, 3);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            mul_binary_tile(1, 3, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_K);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_b_raw);
        pack_tile(0, cb_b_raw);
        tile_regs_release();
        cb_push_back(cb_b_raw, 1);

        cb_wait_front(cb_b, 1);

        // 2d. dx = (g_in * gamma - norm * b) * rstd -> cb_out
        pack_reconfig_data_format(cb_out);
        cb_reserve_back(cb_out, Kt);
        for (uint32_t k = 0; k < Kt; ++k) {
            tile_regs_acquire();
            reconfig_data_format(cb_gamma, cb_gamma);
            unary_bcast_init<BroadcastType::ROW>(cb_gamma, cb_out);
            unary_bcast<BroadcastType::ROW>(cb_gamma, k, 1);
            load(g_in, k, 0);
            load(cb_norm, k, 2);
            load(cb_b, 0, 3);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            mul_binary_tile(2, 3, 2);
            sub_binary_tile_init();
            sub_binary_tile(0, 2, 0);
            load(cb_rstd, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        }
        cb_push_back(cb_out, Kt);
        cb_pop_front(g_in, Kt);
        cb_pop_front(cb_norm, Kt);
        cb_pop_front(cb_b, 1);
        cb_pop_front(cb_rstd, 1);
    }

    // Note: when DO_W=1, cb_acc_gn is consumed directly by writer_qkv_bw (which writes the
    // unreduced per-core partial tile to pq/pk); compute_dual_sum performs the single
    // sfpu_reduce<REDUCE_COL> per output tile across 2*Kt cores (24x faster than per-core col_sum).
}
