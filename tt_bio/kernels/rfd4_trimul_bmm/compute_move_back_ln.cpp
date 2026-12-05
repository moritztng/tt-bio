// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul fused move_back + LayerNorm compute (tt_bio/rfd4/trimul_bmm_fused.py).
// Consumes alternating dual-NOC gathered rows: cb_in0 (c_1, even rows) + cb_in1 (c_5, odd rows).
// Uses systolic matmul row reduction + exact fp32 two-pass mean/var/rstd/norm + fp32 affine scale
// (`cb_xc = norm * gamma` in fp32, `cb_out = cb_xc + beta` -> single bf16 rounding, rel < 0.0018).
#include <cstdint>

#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_wh.h"

constexpr uint32_t Ct = get_compile_time_arg_val(0);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(1);
constexpr uint32_t C_TILES = Ct * 32;
constexpr uint32_t GRAN = (Ct % 4 == 0) ? 4 : ((Ct % 2 == 0) ? 2 : 1);

constexpr uint32_t cb_raw = 0;     // Bfp8_b (IN_BFP8 only)
constexpr uint32_t cb_in0 = 1;     // Float16_b (even rows from BRISC NOC0)
constexpr uint32_t cb_gamma = 2;   // Float16_b (pre-broadcast all 32 rows)
constexpr uint32_t cb_beta = 3;    // Float16_b (pre-broadcast all 32 rows)
constexpr uint32_t cb_scaler = 4;  // Float32 (all 1/C)
constexpr uint32_t cb_in1 = 5;     // Float16_b (odd rows from NCRISC NOC1)
constexpr uint32_t cb_mean = 6;    // Float32
constexpr uint32_t cb_rstd = 8;    // Float32
constexpr uint32_t cb_x = 9;       // Float32
constexpr uint32_t cb_xc = 10;     // Float32
constexpr uint32_t cb_tmp = 11;    // Float32
constexpr uint32_t cb_out = 16;    // Float16_b
constexpr uint32_t cb_stage = 24;  // Float16_b

ALWI void row_reduce_sum(uint32_t in_cb, uint32_t out_cb) {
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(in_cb, cb_scaler, out_cb);
    for (uint32_t i = 0; i < Ct; ++i) {
        reduce_tile<REDUCE_OP, REDUCE_DIM, true>(in_cb, cb_scaler, i, 0, 0);
    }
    reduce_uninit<true>();
}

void kernel_main() {
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    if (num_units == 0) {
        return;
    }

    binary_op_init_common(cb_scaler, cb_x, cb_mean);
    cb_wait_front(cb_scaler, 1);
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
            const uint32_t cb_in = (il & 1u) ? cb_in1 : cb_in0;

            // 1. Transpose Ct gathered BF16 tiles -> fp32 cb_x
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

            // 2. mean = E[x] via fp32 row reduction -> cb_mean
            reconfig_data_format(cb_x, cb_scaler);
            cb_wait_front(cb_x, Ct);
            cb_reserve_back(cb_mean, 1);
            tile_regs_acquire();
            row_reduce_sum(cb_x, cb_mean);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_mean);
            tile_regs_release();
            cb_push_back(cb_mean, 1);

            // 3. xc = x - mean -> cb_xc
            cb_wait_front(cb_mean, 1);
            reconfig_data_format(cb_x, cb_mean);
            sub_bcast_cols_init_short(cb_x, cb_mean);
            cb_reserve_back(cb_xc, Ct);
            for (uint32_t i = 0; i < Ct; i += GRAN) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < GRAN; ++j) {
                    sub_tiles_bcast_cols(cb_x, cb_mean, i + j, 0, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < GRAN; ++j) {
                    pack_tile(j, cb_xc);
                }
                tile_regs_release();
            }
            cb_push_back(cb_xc, Ct);
            cb_pop_front(cb_x, Ct);
            cb_pop_front(cb_mean, 1);

            // 4. sq = xc * xc -> cb_tmp
            cb_wait_front(cb_xc, Ct);
            mul_tiles_init(cb_xc, cb_xc);
            cb_reserve_back(cb_tmp, Ct);
            for (uint32_t i = 0; i < Ct; i += GRAN) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < GRAN; ++j) {
                    mul_tiles(cb_xc, cb_xc, i + j, i + j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < GRAN; ++j) {
                    pack_tile(j, cb_tmp);
                }
                tile_regs_release();
            }
            cb_push_back(cb_tmp, Ct);

            // 5. rstd = rsqrt(E[sq] + eps) in ONE DEST acquire -> cb_rstd
            cb_wait_front(cb_tmp, Ct);
            reconfig_data_format(cb_tmp, cb_scaler);
            cb_reserve_back(cb_rstd, 1);
            tile_regs_acquire();
            row_reduce_sum(cb_tmp, cb_rstd);
            binop_with_scalar_tile_init();
            add_unary_tile(0, EPS_BITS);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_rstd);
            tile_regs_release();
            cb_push_back(cb_rstd, 1);
            cb_pop_front(cb_tmp, Ct);

            // 6. norm = xc * rstd -> cb_tmp (fp32)
            cb_wait_front(cb_rstd, 1);
            reconfig_data_format(cb_xc, cb_rstd);
            mul_bcast_cols_init_short(cb_xc, cb_rstd);
            cb_reserve_back(cb_tmp, Ct);
            for (uint32_t i = 0; i < Ct; i += GRAN) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < GRAN; ++j) {
                    mul_tiles_bcast_cols(cb_xc, cb_rstd, i + j, 0, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < GRAN; ++j) {
                    pack_tile(j, cb_tmp);
                }
                tile_regs_release();
            }
            cb_push_back(cb_tmp, Ct);
            cb_pop_front(cb_xc, Ct);
            cb_pop_front(cb_rstd, 1);

            // 7. Exact IEEE fp32 affine epilogue in DEST: out = norm * gamma + beta -> cb_out (single BF16 rounding!)
            cb_wait_front(cb_tmp, Ct);
            PACK((pack_reconfig_data_format(cb_out)));
            cb_reserve_back(cb_out, Ct);
            constexpr uint32_t AFF_GRAN = (Ct % 2 == 0) ? 2 : 1;
            for (uint32_t i = 0; i < Ct; i += AFF_GRAN) {
                tile_regs_acquire();
                reconfig_data_format_srca(cb_tmp);
                copy_tile_to_dst_init_short(cb_tmp);
                for (uint32_t j = 0; j < AFF_GRAN; ++j) {
                    copy_tile(cb_tmp, i + j, j);
                }
                reconfig_data_format_srca(cb_gamma);
                copy_tile_to_dst_init_short(cb_gamma);
                for (uint32_t j = 0; j < AFF_GRAN; ++j) {
                    copy_tile(cb_gamma, i + j, AFF_GRAN + j);
                }
                mul_binary_tile_init();
                for (uint32_t j = 0; j < AFF_GRAN; ++j) {
                    mul_binary_tile(j, AFF_GRAN + j, j);
                }
                copy_tile_to_dst_init_short(cb_beta);
                for (uint32_t j = 0; j < AFF_GRAN; ++j) {
                    copy_tile(cb_beta, i + j, AFF_GRAN + j);
                }
                add_binary_tile_init();
                for (uint32_t j = 0; j < AFF_GRAN; ++j) {
                    add_binary_tile(j, AFF_GRAN + j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < AFF_GRAN; ++j) {
                    pack_tile(j, cb_out);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_tmp, Ct);
            cb_push_back(cb_out, Ct);
        }
    }
}
