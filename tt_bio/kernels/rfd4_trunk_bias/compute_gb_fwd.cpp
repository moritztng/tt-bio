// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// group_biases_fwd compute:
//   - Transposes W [C, H_tot] -> W^T [32, C] ONCE at startup into cb_wt (KT tiles).
//   - Per unit (b, ib, jb), for 32 rows (2 at a time):
//       sq = z^2; P = W^T @ z^T; S = ONES @ sq^T; P *= rsqrt(S/C + eps);
//       pack_untilize_dest into cb_rm (32 tiles).
//   - Tilizes ONLY the first H_TOT real head tiles (skipping padding heads!),
//     fuses + mask_scaled[b, 0, ib, jb] when MASKED=1, and pushes to cb_out.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tilize.h"
#include "api/compute/transpose_wh.h"
#include "rne_helper.hpp"

static_assert(DST_ACCUM_MODE == 1, "group_biases_fwd requires fp32_dest_acc_en");

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t INV_C = get_compile_time_arg_val(1);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(2);
    constexpr uint32_t H_TOT = get_compile_time_arg_val(3);
    constexpr uint32_t ROWS = 2;

    const uint32_t nunits = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_w_raw = 0;
    constexpr uint32_t cb_z = 1;
    constexpr uint32_t cb_one = 2;
    constexpr uint32_t cb_rm = 3;
    constexpr uint32_t cb_sq = 4;
    constexpr uint32_t cb_ms = 5;
    constexpr uint32_t cb_wt = 6;
    constexpr uint32_t cb_til = 7;
    constexpr uint32_t cb_out = 16;

    // 1. Transpose W [C, H_tot] -> W^T [32, C] ONCE.
    cb_wait_front(cb_w_raw, KT);
    cb_wait_front(cb_one, 1);
    cb_reserve_back(cb_wt, KT);
    transpose_wh_init(cb_w_raw, cb_wt);
    for (uint32_t c = 0; c < KT; c += 4) {
        const uint32_t m = (KT - c < 4) ? (KT - c) : 4;
        tile_regs_acquire();
        for (uint32_t k = 0; k < m; ++k) {
            transpose_wh_tile(cb_w_raw, c + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < m; ++k) {
            pack_tile(k, cb_wt);
        }
        tile_regs_release();
    }
    cb_pop_front(cb_w_raw, KT);
    cb_push_back(cb_wt, KT);
    cb_wait_front(cb_wt, KT);

    mm_init(cb_wt, cb_z, cb_rm, 1);

    for (uint32_t u = 0; u < nunits; ++u) {
        cb_reserve_back(cb_rm, 32);
        for (uint32_t g = 0; g < 32 / ROWS; ++g) {
            cb_wait_front(cb_z, ROWS * KT);

            // 1. Squares sq = z^2
            reconfig_data_format(cb_z, cb_z);
            mul_tiles_init(cb_z, cb_z);
            pack_reconfig_data_format(cb_sq);
            cb_reserve_back(cb_sq, ROWS * KT);
            for (uint32_t t0 = 0; t0 < ROWS * KT; t0 += 4) {
                const uint32_t m = (ROWS * KT - t0 < 4) ? (ROWS * KT - t0) : 4;
                tile_regs_acquire();
                for (uint32_t k = 0; k < m; ++k) {
                    mul_tiles(cb_z, cb_z, t0 + k, t0 + k, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < m; ++k) {
                    pack_tile(k, cb_sq);
                }
                tile_regs_release();
            }
            cb_push_back(cb_sq, ROWS * KT);
            cb_wait_front(cb_sq, ROWS * KT);

            // 2. P = W^T @ z^T in DST 0..1, S = ONES @ sq^T in DST 2..3
            tile_regs_acquire();
            reconfig_data_format(cb_z, cb_wt);
            mm_init_short(cb_wt, cb_z, 1);
            for (uint32_t t = 0; t < ROWS; ++t) {
                for (uint32_t c = 0; c < KT; ++c) {
                    matmul_tiles(cb_wt, cb_z, c, t * KT + c, t);
                }
            }
            reconfig_data_format(cb_sq, cb_one);
            mm_init_short(cb_one, cb_sq, 1);
            for (uint32_t t = 0; t < ROWS; ++t) {
                for (uint32_t c = 0; c < KT; ++c) {
                    matmul_tiles(cb_one, cb_sq, 0, t * KT + c, ROWS + t);
                }
            }
            binop_with_scalar_tile_init();
            for (uint32_t t = 0; t < ROWS; ++t) {
                mul_unary_tile(ROWS + t, INV_C);
                add_unary_tile(ROWS + t, EPS_BITS);
            }
            rsqrt_tile_init();
            for (uint32_t t = 0; t < ROWS; ++t) {
                rsqrt_tile(ROWS + t);
            }
            mul_binary_tile_init();
            for (uint32_t t = 0; t < ROWS; ++t) {
                mul_binary_tile(t, ROWS + t, t);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest_init<ROWS, 32>(cb_rm);
            pack_untilize_dest<ROWS, 32>(cb_rm, 1, g);
            pack_untilize_uninit(cb_rm);
            tile_regs_release();

            cb_pop_front(cb_sq, ROWS * KT);
            cb_pop_front(cb_z, ROWS * KT);
        }
        cb_push_back(cb_rm, 32);

#if MASKED
        cb_wait_front(cb_ms, 1);
        tilize_init(cb_rm, 1, cb_til);
        for (uint32_t h = 0; h < H_TOT; ++h) {
            cb_wait_front(cb_rm, 1);
            cb_reserve_back(cb_til, 1);
            tilize_block(cb_rm, 1, cb_til);
            cb_push_back(cb_til, 1);
            cb_pop_front(cb_rm, 1);
        }
        tilize_uninit(cb_rm, cb_til);
        // Drop remaining (32 - H_TOT) padding rows from cb_rm.
        if constexpr (H_TOT < 32) {
            cb_wait_front(cb_rm, 32 - H_TOT);
            cb_pop_front(cb_rm, 32 - H_TOT);
        }

        // Fuse + mask_scaled across H_TOT tiles (4 per acquire).
        reconfig_data_format(cb_til, cb_ms);
        add_tiles_init(cb_til, cb_ms);
        pack_reconfig_data_format(cb_out);
        for (uint32_t h = 0; h < H_TOT; ) {
            const uint32_t m = (H_TOT - h < 4) ? (H_TOT - h) : 4;
            cb_wait_front(cb_til, m);
            cb_reserve_back(cb_out, m);
            tile_regs_acquire();
            for (uint32_t k = 0; k < m; ++k) {
                add_tiles(cb_til, cb_ms, k, 0, k);
            }
            rne_bf16_init();
            for (uint32_t k = 0; k < m; ++k) {
                rne_bf16_dst(k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < m; ++k) {
                pack_tile(k, cb_out);
            }
            tile_regs_release();
            cb_pop_front(cb_til, m);
            cb_push_back(cb_out, m);
            h += m;
        }
        cb_pop_front(cb_ms, 1);
#else
        tilize_init(cb_rm, 1, cb_out);
        for (uint32_t h = 0; h < H_TOT; ++h) {
            cb_wait_front(cb_rm, 1);
            cb_reserve_back(cb_out, 1);
            tilize_block(cb_rm, 1, cb_out);
            cb_push_back(cb_out, 1);
            cb_pop_front(cb_rm, 1);
        }
        tilize_uninit(cb_rm, cb_out);
        if constexpr (H_TOT < 32) {
            cb_wait_front(cb_rm, 32 - H_TOT);
            cb_pop_front(cb_rm, 32 - H_TOT);
        }
#endif
    }

    cb_pop_front(cb_wt, KT);
    cb_pop_front(cb_one, 1);
}
