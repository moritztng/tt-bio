// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln_packed forward compute:
//   r = rsqrt(mean_c(x^2) + eps)                     (exact fp32)
//   y = rne_bf16((x * r * sigmoid(g + row0(gamma_b)) + beta) * (MASKED ? col0(mask) : 1))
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
#include "api/compute/tile_move_copy.h"
#include "rne_helper.hpp"

static_assert(DST_ACCUM_MODE == 1, "rms_adaln_packed fwd requires fp32_dest_acc_en");

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t INV_C = get_compile_time_arg_val(1);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(2);

    const uint32_t nrows = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_x = 0;
    constexpr uint32_t cb_g = 1;
    constexpr uint32_t cb_b = 2;
    constexpr uint32_t cb_gbias = 3;
    constexpr uint32_t cb_one = 4;
    constexpr uint32_t cb_m = 5;
    constexpr uint32_t cb_sq = 6;
    constexpr uint32_t cb_r = 7;
    constexpr uint32_t cb_y = 16;

    mm_init(cb_x, cb_one, cb_y, 0);
    cb_wait_front(cb_gbias, KT);
    cb_wait_front(cb_one, 1);

    for (uint32_t i = 0; i < nrows; ++i) {
        cb_wait_front(cb_x, KT);
        cb_wait_front(cb_g, KT);
        cb_wait_front(cb_b, KT);
#if MASKED
        cb_wait_front(cb_m, 1);
#endif

        // 1. sq = x^2 (bf16), then R = rsqrt(mean(sq) + eps) (exact fp32).
        cb_reserve_back(cb_sq, KT);
        reconfig_data_format(cb_x, cb_x);
        mul_tiles_init(cb_x, cb_x);
        pack_reconfig_data_format(cb_sq);
        for (uint32_t c = 0; c < KT; c += 4) {
            const uint32_t m = (KT - c < 4) ? (KT - c) : 4;
            tile_regs_acquire();
            for (uint32_t k = 0; k < m; ++k) {
                mul_tiles(cb_x, cb_x, c + k, c + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < m; ++k) {
                pack_tile(k, cb_sq);
            }
            tile_regs_release();
        }
        cb_push_back(cb_sq, KT);
        cb_wait_front(cb_sq, KT);

        cb_reserve_back(cb_r, 1);
        tile_regs_acquire();
        reconfig_data_format(cb_one, cb_sq);
        mm_init_short(cb_sq, cb_one, 0);
        for (uint32_t c = 0; c < KT; ++c) {
            matmul_tiles(cb_sq, cb_one, c, 0, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_C);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);  // DST 0 = R[row, :]
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_r);
        pack_tile(0, cb_r);
        tile_regs_release();
        cb_pop_front(cb_sq, KT);
        cb_push_back(cb_r, 1);
        cb_wait_front(cb_r, 1);

        // 2. For each channel tile c: y[c] = (x[c] * R * sigmoid(g[c] + row0(gbias[c])) + b[c]) * mask.
        cb_reserve_back(cb_y, KT);
        for (uint32_t c = 0; c < KT; ++c) {
            tile_regs_acquire();
            // DST 0 = g[c] + row0(gbias[c]) -> sigmoid
            reconfig_data_format(cb_g, cb_gbias);
            add_bcast_rows_init_short(cb_g, cb_gbias);
            add_tiles_bcast_rows(cb_g, cb_gbias, c, c, 0);
            sigmoid_tile_init();
            sigmoid_tile(0);

            // DST 1 = x[c], DST 2 = R (fp32) -> DST 1 = x[c] * R * s
            reconfig_data_format_srca(cb_x);
            copy_tile_to_dst_init_short(cb_x);
            copy_tile(cb_x, c, 1);
            reconfig_data_format_srca(cb_r);
            copy_tile_to_dst_init_short(cb_r);
            copy_tile(cb_r, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);  // xn
            mul_binary_tile(1, 0, 1);  // xn * s

            // DST 0 (overwritten cleanly by copy_tile!) = b[c] -> DST 1 = xn*s + b[c]
            reconfig_data_format_srca(cb_b);
            copy_tile_to_dst_init_short(cb_b);
            copy_tile(cb_b, c, 0);
            add_binary_tile_init();
            add_binary_tile(1, 0, 1);

#if MASKED
            // Fresh zeroed DST 3 holds col0(mask)!
            reconfig_data_format(cb_one, cb_m);
            mul_bcast_cols_init_short(cb_one, cb_m);
            mul_tiles_bcast_cols(cb_one, cb_m, 0, 0, 3);
            mul_binary_tile_init();
            mul_binary_tile(1, 3, 1);
#endif
            rne_bf16_init();
            rne_bf16_dst(1);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_y);
            pack_tile(1, cb_y);
            tile_regs_release();
        }
        cb_pop_front(cb_r, 1);
        cb_pop_front(cb_x, KT);
        cb_pop_front(cb_g, KT);
        cb_pop_front(cb_b, KT);
#if MASKED
        cb_pop_front(cb_m, 1);
#endif
        cb_push_back(cb_y, KT);
    }

    cb_pop_front(cb_gbias, KT);
    cb_pop_front(cb_one, 1);
}
