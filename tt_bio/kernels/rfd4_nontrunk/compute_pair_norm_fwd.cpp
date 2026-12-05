// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused RFD4 PairBuilder double-RMSNorm + AdaLN forward compute
// (tt_bio/rfd4/nontrunk_fused.py):
//   r1 = rsqrt(mean(x^2) + e1);  a  = (x * r1) * lnw   (fused in-DEST, zero cb_tmp spill)
//   r2 = rsqrt(mean(a^2) + e2);  z  = ((a * r2) * gamma) + beta (fused in-DEST!)
// Uses systolic matmul_tiles row reduction (~8x faster than GAPOOL reduce_tile, fills all 32 cols).
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#include "../common/rne_bf16.hpp"

constexpr uint32_t Wt = get_compile_time_arg_val(0);
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(1);
constexpr uint32_t EPS1_BITS = get_compile_time_arg_val(2);
constexpr uint32_t EPS2_BITS = get_compile_time_arg_val(3);
constexpr uint32_t OUT_BF16 = get_compile_time_arg_val(4);

constexpr uint32_t CH4 = (Wt % 4 == 0) ? 4 : ((Wt % 2 == 0) ? 2 : 1);

constexpr uint32_t cb_x = tt::CBIndex::c_0;
constexpr uint32_t cb_lnw = tt::CBIndex::c_1;
constexpr uint32_t cb_gam = tt::CBIndex::c_2;
constexpr uint32_t cb_bet = tt::CBIndex::c_3;
constexpr uint32_t cb_scaler = tt::CBIndex::c_4;
constexpr uint32_t cb_sq = tt::CBIndex::c_5;
constexpr uint32_t cb_stat = tt::CBIndex::c_6;
constexpr uint32_t cb_raw = tt::CBIndex::c_7;
constexpr uint32_t cb_a = tt::CBIndex::c_8;
constexpr uint32_t cb_out = tt::CBIndex::c_16;

ALWI void bcast_row_tiles(uint32_t in_cb, uint32_t src_off, uint32_t out_cb) {
    unary_bcast_init<BroadcastType::ROW>(in_cb, out_cb);
    cb_reserve_back(out_cb, Wt);
    for (uint32_t i = 0; i < Wt; i += CH4) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < CH4; ++k) {
            unary_bcast<BroadcastType::ROW>(in_cb, src_off + i + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH4; ++k) {
            pack_tile(k, out_cb);
        }
        tile_regs_release();
    }
    cb_push_back(out_cb, Wt);
}

ALWI void sq_stage(uint32_t in_cb, uint32_t out_cb) {
    mul_tiles_init(in_cb, in_cb);
    cb_reserve_back(out_cb, Wt);
    for (uint32_t i = 0; i < Wt; i += CH4) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < CH4; ++k) {
            mul_tiles(in_cb, in_cb, i + k, i + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH4; ++k) {
            pack_tile(k, out_cb);
        }
        tile_regs_release();
    }
    cb_push_back(out_cb, Wt);
}

template <uint32_t EPS_BITS>
ALWI void row_mean_rsqrt_mm(uint32_t in_cb, uint32_t out_cb) {
    cb_wait_front(in_cb, Wt);
    cb_reserve_back(out_cb, 1);
    tile_regs_acquire();
    mm_init_short(in_cb, cb_scaler);
    for (uint32_t i = 0; i < Wt; ++i) {
        matmul_tiles(in_cb, cb_scaler, i, 0, 0);
    }
    binop_with_scalar_tile_init();
    if constexpr (MEAN_FIX != 0) {
        mul_unary_tile(0, MEAN_FIX);
    }
    add_unary_tile(0, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out_cb);
    tile_regs_release();
    cb_push_back(out_cb, 1);
    cb_pop_front(in_cb, Wt);
}

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    if (num_rows == 0) {
        return;
    }

    binary_op_init_common(cb_scaler, cb_x, cb_stat);
    cb_wait_front(cb_raw, 3 * Wt);
    bcast_row_tiles(cb_raw, 0, cb_lnw);
    bcast_row_tiles(cb_raw, Wt, cb_gam);
    bcast_row_tiles(cb_raw, 2 * Wt, cb_bet);
    cb_pop_front(cb_raw, 3 * Wt);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_lnw, Wt);
    cb_wait_front(cb_gam, Wt);
    cb_wait_front(cb_bet, Wt);

    for (uint32_t r = 0; r < num_rows; ++r) {
        cb_wait_front(cb_x, Wt);

        // 1. r1 = rsqrt(mean(x^2) + e1)
        if constexpr (OUT_BF16 != 0) {
            pack_reconfig_data_format(cb_sq);
        }
        sq_stage(cb_x, cb_sq);
        row_mean_rsqrt_mm<EPS1_BITS>(cb_sq, cb_stat);

        // 2. Fused a = (x * r1) * lnw (in-DEST, zero cb_tmp spill)
        cb_wait_front(cb_stat, 1);
        cb_reserve_back(cb_a, Wt);
        for (uint32_t i = 0; i < Wt; i += CH4) {
            tile_regs_acquire();
            mul_tiles_init(cb_x, cb_stat);
            for (uint32_t k = 0; k < CH4; ++k) {
                mul_tiles(cb_x, cb_stat, i + k, 0, k);
            }
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_lnw);
            for (uint32_t k = 0; k < CH4; ++k) {
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_lnw, i + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < CH4; ++k) {
                pack_tile(k, cb_a);
            }
            tile_regs_release();
        }
        cb_push_back(cb_a, Wt);
        cb_pop_front(cb_x, Wt);
        cb_pop_front(cb_stat, 1);

        // 3. r2 = rsqrt(mean(a^2) + e2)
        cb_wait_front(cb_a, Wt);
        sq_stage(cb_a, cb_sq);
        row_mean_rsqrt_mm<EPS2_BITS>(cb_sq, cb_stat);

        // 4. Fused z = ((a * r2) * gamma) + beta (+ RNE bf16 if OUT_BF16)
        cb_wait_front(cb_stat, 1);
        cb_reserve_back(cb_out, Wt);
        if constexpr (OUT_BF16 != 0) {
            pack_reconfig_data_format(cb_out);
        }
        for (uint32_t i = 0; i < Wt; i += CH4) {
            tile_regs_acquire();
            mul_tiles_init(cb_a, cb_stat);
            for (uint32_t k = 0; k < CH4; ++k) {
                mul_tiles(cb_a, cb_stat, i + k, 0, k);
            }
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gam);
            for (uint32_t k = 0; k < CH4; ++k) {
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_gam, i + k, k);
            }
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_bet);
            for (uint32_t k = 0; k < CH4; ++k) {
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_bet, i + k, k);
            }
            if constexpr (OUT_BF16 != 0) {
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
                for (uint32_t k = 0; k < CH4; ++k) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                        ckernel::sfpu::rne_bf16_in_place<false>, k, static_cast<int>(VectorMode::RC))));
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < CH4; ++k) {
                pack_tile(k, cb_out);
            }
            tile_regs_release();
        }
        cb_push_back(cb_out, Wt);
        cb_pop_front(cb_a, Wt);
        cb_pop_front(cb_stat, 1);
    }

    cb_pop_front(cb_lnw, Wt);
    cb_pop_front(cb_gam, Wt);
    cb_pop_front(cb_bet, Wt);
    cb_pop_front(cb_scaler, 1);
}
