// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused QKV (+ optional QK-RMSNorm + optional NeoX RoPE) + Head-Split forward compute.
// Hybrid FPU + SFPU design:
//   - Uses hardware FPU reduce_tile<REDUCE_ROW> (~1 us vs ~110 us for sfpu_reduce) for rstd.
//   - For fp32 inputs (X_FP32=1): sums x^2 in IEEE fp32 DST, runs 1-tile FPU reduce_tile, then
//     UnpackToDestFp32 + unary_bcast<ROW>(gamma) + SFPU mul_binary_tile (< 5e-4 rel_diff).
//   - For bf16 inputs without RoPE (X_FP32=0, DO_ROPE=0): pure FPU CH4 pipeline (mul_tiles,
//     reduce_tile, mul_tiles_bcast_cols, mul_tiles_bcast_rows) — exact for 7-bit bf16.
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
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(3);  // fp32 bits of p2/C, or 0 if power-of-2
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(4);  // fp32 bits of eps
constexpr uint32_t OUT_CHUNK = get_compile_time_arg_val(5);
constexpr uint32_t X_FP32 = get_compile_time_arg_val(6);

constexpr uint32_t cb_x = 0, cb_cos = 1, cb_sin = 2, cb_gamma = 3, cb_scaler = 4,
                   cb_sq = 7, cb_rstd_raw = 8, cb_rstd = 9, cb_xc = 10, cb_out = 16;

ALWI void load(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

ALWI void emit_rope_head(uint32_t in_cb, uint32_t t0, uint32_t t1) {
    cb_reserve_back(cb_out, 2);
    tile_regs_acquire();
    load(in_cb, t0, 0);
    load(cb_cos, 0, 1);
    load(in_cb, t1, 2);
    load(cb_sin, 0, 3);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    mul_binary_tile(2, 3, 2);
    sub_binary_tile_init();
    sub_binary_tile(0, 2, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_out);
    pack_tile(0, cb_out);
    tile_regs_release();

    tile_regs_acquire();
    load(in_cb, t1, 0);
    load(cb_cos, 0, 1);
    load(in_cb, t0, 2);
    load(cb_sin, 0, 3);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    mul_binary_tile(2, 3, 2);
    add_binary_tile_init();
    add_binary_tile(0, 2, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 2);
}

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    if (num_rows == 0 || role == 2 || (DO_RMS == 0 && DO_ROPE == 0)) {
        return;
    }

    binary_op_init_common(cb_x, cb_x, cb_out);
    if constexpr (DO_RMS) {
        cb_wait_front(cb_scaler, 1);
        cb_wait_front(cb_gamma, Kt);
    }

    for (uint32_t r = 0; r < num_rows; ++r) {
        cb_wait_front(cb_x, Kt);

        if constexpr (DO_RMS) {
            if constexpr (!X_FP32 && !DO_ROPE) {
                // Fast pure-FPU path for bf16 inputs (TF32 10-bit > bf16 7-bit -> exact).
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

                cb_reserve_back(cb_rstd_raw, 1);
                reconfig_data_format(cb_sq, cb_scaler);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, cb_rstd_raw);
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
                pack_reconfig_data_format(cb_rstd_raw);
                pack_tile(0, cb_rstd_raw);
                tile_regs_release();
                cb_push_back(cb_rstd_raw, 1);
                cb_pop_front(cb_sq, Kt);
                cb_wait_front(cb_rstd_raw, 1);

                // x * rstd -> cb_sq, then * gamma -> cb_out (CH4 FPU).
                reconfig_data_format(cb_x, cb_rstd_raw);
                mul_bcast_cols_init_short(cb_x, cb_rstd_raw);
                pack_reconfig_data_format(cb_sq);
                cb_reserve_back(cb_sq, Kt);
                for (uint32_t k = 0; k < Kt; k += CH4) {
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < CH4; ++j) mul_tiles_bcast_cols(cb_x, cb_rstd_raw, k + j, 0, j);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < CH4; ++j) pack_tile(j, cb_sq);
                    tile_regs_release();
                }
                cb_push_back(cb_sq, Kt);
                cb_pop_front(cb_x, Kt);
                cb_pop_front(cb_rstd_raw, 1);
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

            // 1. Sum x^2 across Kt tiles into 1 tile cb_sq, then 1-tile hardware FPU reduce_tile.
            cb_reserve_back(cb_sq, 1);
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
            pack_reconfig_data_format(cb_sq);
            pack_tile(0, cb_sq);
            tile_regs_release();
            cb_push_back(cb_sq, 1);

            cb_wait_front(cb_sq, 1);
            cb_reserve_back(cb_rstd_raw, 1);
            reconfig_data_format(cb_sq, cb_scaler);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, cb_rstd_raw);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_sq, cb_scaler, 0, 0, 0);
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
            cb_pop_front(cb_sq, 1);

            cb_wait_front(cb_rstd, 1);

            if constexpr (!DO_ROPE) {
                // 2a. Stream out = (x * gamma) * rstd -> cb_out (2 tiles/acquire, hardware ROW bcast).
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
                        mul_binary_tile_init();
                        for (uint32_t t = 0; t < m; ++t) mul_binary_tile(t, 2 + t, t);
                        load(cb_rstd, 0, 2);
                        mul_binary_tile_init();
                        for (uint32_t t = 0; t < m; ++t) mul_binary_tile(t, 2, t);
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
                    mul_binary_tile_init();
                    mul_binary_tile(0, 2, 0);
                    mul_binary_tile(1, 3, 1);
                    load(cb_rstd, 0, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 2, 0);
                    mul_binary_tile(1, 2, 1);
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
