// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul fused move_back + LayerNorm compute (tt_bio/rfd4/trimul_bmm_fused.py).
// Per (b, it, jt) unit:
//   - If IN_BFP8: unpacks C = Ct*32 Bfp8_b tiles from cb_raw (c_0) -> cb_stage (c_24, Float16_b) in 4-tile batches.
//   - For each of 32 rows il:
//       transposes Ct gathered tiles from cb_in (c_1, BF16) -> cb_x (c_9, fp32),
//       computes fp32 mean, xc, var, rstd = rsqrt(var + eps), norm * gamma + beta -> cb_out (c_16, BF16),
//       using 4-tile DEST batching (4x fewer tile_regs_acquire cycles than 1-tile loops).
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"

constexpr uint32_t Ct = get_compile_time_arg_val(0);
constexpr uint32_t C_TILES = Ct * 32;
constexpr uint32_t GRAN = (Ct % 4 == 0) ? 4 : ((Ct % 2 == 0) ? 2 : 1);

constexpr uint32_t cb_raw = 0, cb_in = 1, cb_gamma = 2, cb_beta = 3, cb_scaler = 4, cb_eps = 5,
                   cb_mean = 6, cb_var = 7, cb_rstd = 8, cb_x = 9, cb_xc = 10, cb_tmp = 11,
                   cb_out = 16, cb_stage = 24;

ALWI void row_mean(uint32_t in, uint32_t out, bool pop) {
    reconfig_data_format(in, cb_scaler);
    PACK((pack_reconfig_data_format(out)));
    cb_wait_front(in, Ct);
    cb_reserve_back(out, 1);
    tile_regs_acquire();
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(in, cb_scaler, out);
    for (uint32_t i = 0; i < Ct; ++i) {
        reduce_tile<REDUCE_OP, REDUCE_DIM, true>(in, cb_scaler, i, 0, 0);
    }
    reduce_uninit<true>();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    cb_push_back(out, 1);
    if (pop) {
        cb_pop_front(in, Ct);
    }
}

enum Op { SUB_COL, MUL_COL, MUL_ROW, ADD_ROW, MUL };

template <Op OP>
ALWI void stage(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    PACK((pack_reconfig_data_format(out)));
    if constexpr (OP == SUB_COL) sub_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_COL) mul_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_ROW) mul_bcast_rows_init_short(a, b);
    if constexpr (OP == ADD_ROW) add_bcast_rows_init_short(a, b);
    if constexpr (OP == MUL) mul_tiles_init(a, b);
    cb_reserve_back(out, Ct);
    for (uint32_t i = 0; i < Ct; i += GRAN) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < GRAN; ++j) {
            if constexpr (OP == SUB_COL) sub_tiles_bcast_cols(a, b, i + j, 0, j);
            if constexpr (OP == MUL_COL) mul_tiles_bcast_cols(a, b, i + j, 0, j);
            if constexpr (OP == MUL_ROW) mul_tiles_bcast_rows(a, b, i + j, i + j, j);
            if constexpr (OP == ADD_ROW) add_tiles_bcast_rows(a, b, i + j, i + j, j);
            if constexpr (OP == MUL) mul_tiles(a, b, i + j, i + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < GRAN; ++j) {
            pack_tile(j, out);
        }
        tile_regs_release();
    }
    cb_push_back(out, Ct);
}

void kernel_main() {
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    if (num_units == 0) {
        return;
    }

    binary_op_init_common(cb_x, cb_scaler, cb_mean);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);
    cb_wait_front(cb_gamma, Ct);
    cb_wait_front(cb_beta, Ct);

    for (uint32_t u = 0; u < num_units; ++u) {
#ifdef IN_BFP8
        reconfig_data_format_srca(cb_raw);
        copy_tile_to_dst_init_short(cb_raw);
        PACK((pack_reconfig_data_format(cb_stage)));
        cb_wait_front(cb_raw, C_TILES);
        cb_reserve_back(cb_stage, C_TILES);
        for (uint32_t t = 0; t < C_TILES; t += 4) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; ++j) {
                copy_tile(cb_raw, t + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) {
                pack_tile(j, cb_stage);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_raw, C_TILES);
        cb_push_back(cb_stage, C_TILES);
#endif

        for (uint32_t il = 0; il < 32; ++il) {
            // Transpose Ct gathered BF16 tiles -> fp32 cb_x
            reconfig_data_format_srca(cb_in);
            transpose_wh_init_short(cb_in);
            PACK((pack_reconfig_data_format(cb_x)));
            cb_wait_front(cb_in, Ct);
            cb_reserve_back(cb_x, Ct);
            for (uint32_t i = 0; i < Ct; i += GRAN) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < GRAN; ++j) {
                    transpose_wh_tile(cb_in, i + j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < GRAN; ++j) {
                    pack_tile(j, cb_x);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_in, Ct);
            cb_push_back(cb_x, Ct);

            // fp32 LayerNorm over Ct channel tiles
            row_mean(cb_x, cb_mean, false);
            cb_wait_front(cb_mean, 1);
            stage<SUB_COL>(cb_x, cb_mean, cb_xc);
            cb_pop_front(cb_x, Ct);
            cb_pop_front(cb_mean, 1);

            cb_wait_front(cb_xc, Ct);
            stage<MUL>(cb_xc, cb_xc, cb_tmp);
            row_mean(cb_tmp, cb_var, true);

            cb_wait_front(cb_var, 1);
            reconfig_data_format(cb_var, cb_eps);
            PACK((pack_reconfig_data_format(cb_rstd)));
            add_tiles_init(cb_var, cb_eps);
            cb_reserve_back(cb_rstd, 1);
            tile_regs_acquire();
            add_tiles(cb_var, cb_eps, 0, 0, 0);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_rstd);
            tile_regs_release();
            cb_push_back(cb_rstd, 1);
            cb_pop_front(cb_var, 1);

            cb_wait_front(cb_rstd, 1);
            stage<MUL_COL>(cb_xc, cb_rstd, cb_tmp);
            cb_pop_front(cb_xc, Ct);
            cb_pop_front(cb_rstd, 1);

            cb_wait_front(cb_tmp, Ct);
            stage<MUL_ROW>(cb_tmp, cb_gamma, cb_xc);
            cb_pop_front(cb_tmp, Ct);

            cb_wait_front(cb_xc, Ct);
            stage<ADD_ROW>(cb_xc, cb_beta, cb_out);
            cb_pop_front(cb_xc, Ct);
        }
    }
}
