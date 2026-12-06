// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused QKV (+ optional QK-RMSNorm + optional NeoX RoPE) + Head-Split forward compute (v2).
// Optimizations:
//   - Systolic matmul_tiles(cb_sq, cb_scaler) row sums fill all 32 columns directly -> zero
//     reader broadcast_col0_fp32 stall!
//   - Inline SFPU helpers (rope_qkv_sfpu.hpp): zero SFPU program re-inits for x^2 acc, norm
//     scaling, and 1-acquire in-place NeoX RoPE pairs.
//   - Streamed CH4 bf16 output pipeline so writer drains DRAM after the first 4 tiles.
#include <cstdint>

#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "rope_qkv_sfpu.hpp"

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t DO_RMS = get_compile_time_arg_val(1);
constexpr uint32_t DO_ROPE = get_compile_time_arg_val(2);
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(3);  // fp32 bits of p2/C, or 0 if power-of-2
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(4);  // fp32 bits of eps
constexpr uint32_t OUT_CHUNK = get_compile_time_arg_val(5);
constexpr uint32_t X_FP32 = get_compile_time_arg_val(6);

constexpr uint32_t cb_x = 0, cb_cos = 1, cb_sin = 2, cb_gamma = 3, cb_scaler = 4,
                   cb_sq = 7, cb_rstd = 9, cb_xc = 10, cb_out = 16;

ALWI void load_tile(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

ALWI void emit_rope_head(uint32_t in_cb, uint32_t t0, uint32_t t1) {
    cb_reserve_back(cb_out, 2);
    tile_regs_acquire();
    reconfig_data_format_srca(in_cb);
    copy_tile_to_dst_init_short(in_cb);
    copy_tile(in_cb, t0, 0);
    copy_tile(in_cb, t1, 1);
    load_tile(cb_cos, 0, 2);
    load_tile(cb_sin, 0, 3);
    rqkv_rope_pair_tile<false>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_out);
    pack_tile(0, cb_out);
    pack_tile(1, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 2);
}

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    if (num_rows == 0 || role == 2 || (DO_RMS == 0 && DO_ROPE == 0)) {
        return;
    }

    if constexpr (DO_RMS && (X_FP32 || DO_ROPE)) {
        mm_init(cb_sq, cb_scaler, cb_rstd);
        cb_wait_front(cb_scaler, 1);
        cb_wait_front(cb_gamma, Kt);
    } else {
        binary_op_init_common(cb_x, cb_x, cb_out);
        if constexpr (DO_RMS) {
            cb_wait_front(cb_scaler, 1);
            cb_wait_front(cb_gamma, Kt);
        }
    }

    for (uint32_t r = 0; r < num_rows; ++r) {
        cb_wait_front(cb_x, Kt);

        if constexpr (DO_RMS) {
            if constexpr (!X_FP32 && !DO_ROPE) {
                // Fast pure-FPU path for bf16 inputs + systolic matmul_tiles row sum + streamed CH4 out.
                constexpr uint32_t CH4 = (Kt % 4 == 0) ? 4 : ((Kt % 2 == 0) ? 2 : 1);
                reconfig_data_format(cb_x, cb_x);
                mul_tiles_init(cb_x, cb_x);
                pack_reconfig_data_format(cb_sq);
                cb_reserve_back(cb_sq, Kt);
                for (uint32_t k = 0; k < Kt; k += CH4) {
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < CH4; ++j) mul_tiles(cb_x, cb_x, k + j, k + j, j);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < CH4; ++j) pack_tile(j, cb_sq);
                    tile_regs_release();
                }
                cb_push_back(cb_sq, Kt);
                cb_wait_front(cb_sq, Kt);

                // Fast FPU row-reduction (1-pass reduce_tile) + hardware col-0 broadcast mul_tiles_bcast_cols!
                cb_reserve_back(cb_rstd, 1);
                reconfig_data_format(cb_sq, cb_scaler);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, cb_rstd);
                tile_regs_acquire();
                for (uint32_t k = 0; k < Kt; ++k) {
                    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, k, 0, 0);
                }
                reduce_uninit();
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
                cb_pop_front(cb_sq, Kt);
                cb_wait_front(cb_rstd, 1);

                // x * rstd (hardware col-0 bcast) -> cb_sq, then * gamma -> cb_out (CH4 FPU).
                reconfig_data_format(cb_x, cb_rstd);
                mul_bcast_cols_init_short(cb_x, cb_rstd);
                pack_reconfig_data_format(cb_sq);
                cb_reserve_back(cb_sq, Kt);
                for (uint32_t k = 0; k < Kt; k += CH4) {
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < CH4; ++j) mul_tiles_bcast_cols(cb_x, cb_rstd, k + j, 0, j);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < CH4; ++j) pack_tile(j, cb_sq);
                    tile_regs_release();
                }
                cb_push_back(cb_sq, Kt);
                cb_pop_front(cb_x, Kt);
                cb_pop_front(cb_rstd, 1);
                cb_wait_front(cb_sq, Kt);

                reconfig_data_format(cb_sq, cb_gamma);
                mul_bcast_rows_init_short(cb_sq, cb_gamma);
                pack_reconfig_data_format(cb_out);
                for (uint32_t i = 0; i < Kt; i += OUT_CHUNK) {
                    cb_reserve_back(cb_out, OUT_CHUNK);
                    for (uint32_t j = 0; j < OUT_CHUNK; j += CH4) {
                        tile_regs_acquire();
                        for (uint32_t t = 0; t < CH4; ++t) {
                            mul_tiles_bcast_rows(cb_sq, cb_gamma, i + j + t, i + j + t, t);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t t = 0; t < CH4; ++t) pack_tile(t, cb_out);
                        tile_regs_release();
                    }
                    cb_push_back(cb_out, OUT_CHUNK);
                }
                cb_pop_front(cb_sq, Kt);
                continue;
            }

            // 1. Sum x^2 across Kt tiles into 1 tile cb_sq (zero SFPU re-inits!).
            cb_reserve_back(cb_sq, 1);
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
            pack_reconfig_data_format(cb_sq);
            pack_tile(0, cb_sq);
            tile_regs_release();
            cb_push_back(cb_sq, 1);

            // 1b. Systolic matmul_tiles(cb_sq, cb_scaler) -> rstd in ALL 32 cols (no reader broadcast!).
            cb_wait_front(cb_sq, 1);
            cb_reserve_back(cb_rstd, 1);
            reconfig_data_format(cb_scaler, cb_sq);
            mm_init_short(cb_sq, cb_scaler);
            tile_regs_acquire();
            matmul_tiles(cb_sq, cb_scaler, 0, 0, 0);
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
            cb_pop_front(cb_sq, 1);

            cb_wait_front(cb_rstd, 1);

            if constexpr (!DO_ROPE) {
                // 2a. Stream out = (x * gamma) * rstd -> cb_out (2 tiles/acquire, zero SFPU re-inits).
                pack_reconfig_data_format(cb_out);
                for (uint32_t i = 0; i < Kt; i += OUT_CHUNK) {
                    cb_reserve_back(cb_out, OUT_CHUNK);
                    for (uint32_t j = 0; j < OUT_CHUNK; j += 2) {
                        const uint32_t m = (OUT_CHUNK - j >= 2) ? 2 : 1;
                        tile_regs_acquire();
                        reconfig_data_format(cb_gamma, cb_gamma);
                        unary_bcast_init<BroadcastType::ROW>(cb_gamma, cb_out);
                        for (uint32_t t = 0; t < m; ++t) unary_bcast<BroadcastType::ROW>(cb_gamma, i + j + t, 2 + t);
                        reconfig_data_format_srca(cb_x);
                        copy_tile_to_dst_init_short(cb_x);
                        for (uint32_t t = 0; t < m; ++t) copy_tile(cb_x, i + j + t, t);
                        for (uint32_t t = 0; t < m; ++t) rqkv_mul_tile<2, false>(t);
                        if constexpr (X_FP32) {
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
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t t = 0; t < m; ++t) pack_tile(t, cb_out);
                        tile_regs_release();
                    }
                    cb_push_back(cb_out, OUT_CHUNK);
                }
                cb_pop_front(cb_x, Kt);
                cb_pop_front(cb_rstd, 1);
            } else {
                cb_wait_front(cb_cos, 1);
                cb_wait_front(cb_sin, 1);
                for (uint32_t a = 0; a < Kt; a += 2) {
                    cb_reserve_back(cb_xc, 2);
                    tile_regs_acquire();
                    reconfig_data_format(cb_gamma, cb_gamma);
                    unary_bcast_init<BroadcastType::ROW>(cb_gamma, cb_xc);
                    unary_bcast<BroadcastType::ROW>(cb_gamma, a, 2);
                    unary_bcast<BroadcastType::ROW>(cb_gamma, a + 1, 3);
                    reconfig_data_format_srca(cb_x);
                    copy_tile_to_dst_init_short(cb_x);
                    copy_tile(cb_x, a, 0);
                    copy_tile(cb_x, a + 1, 1);
                    rqkv_mul_tile<2, false>(0);
                    rqkv_mul_tile<2, false>(1);
                    load_tile(cb_rstd, 0, 2);
                    rqkv_mul_tile<2, false>(0);
                    rqkv_mul_tile<1, false>(1);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_xc);
                    pack_tile(0, cb_xc);
                    pack_tile(1, cb_xc);
                    tile_regs_release();
                    cb_push_back(cb_xc, 2);

                    cb_wait_front(cb_xc, 2);
                    emit_rope_head(cb_xc, 0, 1);
                    cb_pop_front(cb_xc, 2);
                }
                cb_pop_front(cb_x, Kt);
                cb_pop_front(cb_rstd, 1);
                cb_pop_front(cb_cos, 1);
                cb_pop_front(cb_sin, 1);
            }
        } else {
            cb_wait_front(cb_cos, 1);
            cb_wait_front(cb_sin, 1);
            for (uint32_t a = 0; a < Kt; a += 2) {
                emit_rope_head(cb_x, a, a + 1);
            }
            cb_pop_front(cb_x, Kt);
            cb_pop_front(cb_cos, 1);
            cb_pop_front(cb_sin, 1);
        }
    }
}
