// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused QKV Head-Merge (+ optional inverse NeoX RoPE + optional QK-RMSNorm backward) compute (v2).
// Optimizations:
//   - Systolic matmul_tiles(cb_red, cb_scaler) for BOTH rstd and b -> fills all 32 columns directly,
//     eliminating BOTH 1024-iter RISC-V broadcast_col0_fp32 stalls!
//   - Inline SFPU helpers (rope_qkv_sfpu.hpp): zero SFPU program re-inits for x^2 acc, norm, gg,
//     b acc, fused dx = (gg - norm * b) * rstd, and 1-acquire inverse NeoX RoPE.
//   - In-kernel L1 reduce-scatter for dq_gamma / dk_gamma (each reducer core sums group_size fp32
//     tiles + runs 1-tile sfpu_reduce<REDUCE_COL>, eliminating _dual_sum_raw + 6.3 MB DRAM traffic).
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "rope_qkv_sfpu.hpp"

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t DO_RMS = get_compile_time_arg_val(1);
constexpr uint32_t DO_ROPE = get_compile_time_arg_val(2);
constexpr uint32_t DO_W = get_compile_time_arg_val(3);
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(4);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(5);
constexpr uint32_t DG_BLK = get_compile_time_arg_val(6);
constexpr uint32_t OUT_CHUNK = get_compile_time_arg_val(7);
constexpr uint32_t SAME_F32_IN = get_compile_time_arg_val(8);

constexpr uint32_t cb_x = 0, cb_g = 1, cb_gamma = 2, cb_scaler = 3,
                   cb_cos = 5, cb_sin = 6, cb_red = 7,
                   cb_rstd = 9, cb_norm = 10, cb_b = 12,
                   cb_xc = 13, cb_gg = 14,
                   cb_out = 16, cb_acc_gn = 17, cb_dg_in = 18, cb_dg_out = 19;

ALWI void load_tile(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    const uint32_t local_core = get_arg_val<uint32_t>(3);
    const uint32_t group_size = get_arg_val<uint32_t>(4);
    if (num_rows == 0 || role == 2 || (DO_RMS == 0 && DO_ROPE == 0)) {
        return;
    }

    if constexpr (DO_RMS) {
        mm_init(cb_red, cb_scaler, cb_rstd);
        cb_wait_front(cb_scaler, 1);
        cb_wait_front(cb_gamma, Kt);
    } else {
        binary_op_init_common(cb_g, cb_g, cb_out);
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
                reconfig_data_format_srca(cb_g);
                copy_tile_to_dst_init_short(cb_g);
                copy_tile(cb_g, a, 0);
                copy_tile(cb_g, a + 1, 1);
                load_tile(cb_cos, 0, 2);
                load_tile(cb_sin, 0, 3);
                rqkv_rope_pair_tile<true>(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, dst_rope);
                pack_tile(1, dst_rope);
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

        // 2a. rstd = rsqrt(mean(x^2) + eps) via zero-reinit SFPU x^2 acc + systolic matmul_tiles.
        cb_reserve_back(cb_red, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_x);
        copy_tile_to_dst_init_short(cb_x);
        copy_tile(cb_x, 0, 0);
        rqkv_sq_tile(0);
        for (uint32_t k = 1; k < Kt; ++k) {
            copy_tile(cb_x, k, 1);
            rqkv_sq_acc_tile<1>(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_red);
        pack_tile(0, cb_red);
        tile_regs_release();
        cb_push_back(cb_red, 1);

        cb_wait_front(cb_red, 1);
        cb_reserve_back(cb_rstd, 1);
        reconfig_data_format(cb_scaler, cb_red);
        mm_init_short(cb_red, cb_scaler);
        tile_regs_acquire();
        matmul_tiles(cb_red, cb_scaler, 0, 0, 0);
        binop_with_scalar_tile_init();
        if constexpr (MEAN_FIX != 0) mul_unary_tile(0, MEAN_FIX);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_rstd);
        pack_tile(0, cb_rstd);
        tile_regs_release();
        cb_push_back(cb_rstd, 1);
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
        if constexpr (SAME_F32_IN) {
            reconfig_data_format_srca(cb_x);
            copy_tile_to_dst_init_short(cb_x);
        }
        if (r == 0) {
            for (uint32_t k = 0; k < Kt; k += 2) {
                const uint32_t m = (Kt - k >= 2) ? 2 : 1;
                tile_regs_acquire();
                if constexpr (!SAME_F32_IN) {
                    reconfig_data_format_srca(cb_x);
                    copy_tile_to_dst_init_short(cb_x);
                }
                for (uint32_t t = 0; t < m; ++t) copy_tile(cb_x, k + t, t);
                if constexpr (SAME_F32_IN) {
                    copy_tile(cb_rstd, 0, 2);
                } else {
                    load_tile(cb_rstd, 0, 2);
                }
                if (m == 2) {
                    rqkv_mul_tile<2, false>(0);
                    rqkv_mul_tile<1, false>(1);
                } else {
                    rqkv_mul_tile<2, false>(0);
                }
                if constexpr (DO_W) {
                    if constexpr (!SAME_F32_IN) {
                        reconfig_data_format_srca(g_in);
                        copy_tile_to_dst_init_short(g_in);
                    }
                    for (uint32_t t = 0; t < m; ++t) copy_tile(g_in, k + t, 2 + t);
                    for (uint32_t t = 0; t < m; ++t) rqkv_mul_into_b_tile<2>(t);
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
                if constexpr (SAME_F32_IN) {
                    copy_tile(cb_x, k, 1);
                    copy_tile(cb_rstd, 0, 2);
                } else {
                    load_tile(cb_x, k, 1);
                    load_tile(cb_rstd, 0, 2);
                }
                rqkv_mul_tile<1, false>(1);  // dst[1] = norm = x * rstd
                if constexpr (DO_W) {
                    if constexpr (SAME_F32_IN) {
                        copy_tile(cb_acc_gn, k, 0);
                        copy_tile(g_in, k, 2);
                    } else {
                        load_tile(cb_acc_gn, k, 0);
                        load_tile(g_in, k, 2);
                    }
                    rqkv_fma_acc_tile<1, 2>(0);  // dst[0] += dst[1] * dst[2] (acc_gn += norm * g_in)
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(1, cb_norm);
                if constexpr (DO_W) {
                    pack_tile(0, cb_acc_gn);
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
            for (uint32_t t = 0; t < m; ++t) rqkv_mul_tile<2, false>(t);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < m; ++t) pack_tile(t, cb_gg);
            tile_regs_release();
        }
        cb_push_back(cb_gg, Kt);
        cb_pop_front(g_in, Kt);
        cb_wait_front(cb_gg, Kt);

        // 2d. b = mean(gg * norm) via zero-reinit SFPU FMA acc + systolic matmul_tiles.
        cb_reserve_back(cb_red, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_gg);
        copy_tile_to_dst_init_short(cb_gg);
        copy_tile(cb_gg, 0, 0);
        copy_tile(cb_norm, 0, 1);
        rqkv_mul_tile<1, false>(0);
        for (uint32_t k = 1; k < Kt; ++k) {
            copy_tile(cb_gg, k, 1);
            copy_tile(cb_norm, k, 2);
            rqkv_fma_acc_tile<1, 2>(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_red);
        pack_tile(0, cb_red);
        tile_regs_release();
        cb_push_back(cb_red, 1);

        cb_wait_front(cb_red, 1);
        cb_reserve_back(cb_b, 1);
        reconfig_data_format(cb_scaler, cb_red);
        mm_init_short(cb_red, cb_scaler);
        tile_regs_acquire();
        matmul_tiles(cb_red, cb_scaler, 0, 0, 0);
        if constexpr (MEAN_FIX != 0) {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, MEAN_FIX);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_b);
        pack_tile(0, cb_b);
        tile_regs_release();
        cb_push_back(cb_b, 1);
        cb_pop_front(cb_red, 1);

        cb_wait_front(cb_b, 1);

        // 2e. dx = (gg - norm * b) * rstd -> cb_out streamed in OUT_CHUNK blocks so writer overlaps DRAM!
        pack_reconfig_data_format(cb_out);
        reconfig_data_format_srca(cb_gg);
        copy_tile_to_dst_init_short(cb_gg);
        for (uint32_t k0 = 0; k0 < Kt; k0 += OUT_CHUNK) {
            cb_reserve_back(cb_out, OUT_CHUNK);
            for (uint32_t j = 0; j < OUT_CHUNK; ++j) {
                const uint32_t k = k0 + j;
                tile_regs_acquire();
                copy_tile(cb_gg, k, 0);
                copy_tile(cb_norm, k, 1);
                copy_tile(cb_b, 0, 2);
                copy_tile(cb_rstd, 0, 3);
                rqkv_rmsnorm_dx_tile<1, 2, 3, false>(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
            }
            cb_push_back(cb_out, OUT_CHUNK);
        }
        cb_pop_front(cb_gg, Kt);
        cb_pop_front(cb_norm, Kt);
        cb_pop_front(cb_b, 1);
        cb_pop_front(cb_rstd, 1);
    }

    // 3. In-kernel L1 reduce-scatter for dq_gamma / dk_gamma (reducer cores local_core < Kt).
    if constexpr (DO_RMS && DO_W) {
        if (local_core < Kt) {
            reconfig_data_format_srca(cb_dg_in);
            pack_reconfig_data_format(cb_dg_out);
            for (uint32_t c = local_core; c < Kt; c += group_size) {
                cb_reserve_back(cb_dg_out, 1);
                tile_regs_acquire();
                copy_tile_to_dst_init_short(cb_dg_in);
                bool init = false;
                for (uint32_t p0 = 0; p0 < group_size; p0 += DG_BLK) {
                    const uint32_t n = (group_size - p0 < DG_BLK) ? (group_size - p0) : DG_BLK;
                    cb_wait_front(cb_dg_in, n);
                    for (uint32_t j = 0; j < n; ++j) {
                        if (!init) {
                            copy_tile(cb_dg_in, j, 0);
                            init = true;
                        } else {
                            copy_tile(cb_dg_in, j, 1);
                            rqkv_add_acc_tile<1>(0);
                        }
                    }
                    cb_pop_front(cb_dg_in, n);
                }
                sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
                sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_dg_out);
                tile_regs_release();
                cb_push_back(cb_dg_out, 1);
            }
        }
    }
}
