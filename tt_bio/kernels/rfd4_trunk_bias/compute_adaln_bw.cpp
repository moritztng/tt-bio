// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln_packed backward compute:
//   Per tile-row r:
//     1. R = rsqrt(mean(x^2) + eps),  R3C = R^3 / C  (exact fp32)
//     2. For each c = 0..KT-1:
//          dm     = dy[c] * (MASKED ? col0(mask) : 1)  -> cb_dbeta (RNE bf16)
//          s      = sigmoid(g[c] + row0(gamma_b[c]))
//          d_xn   = dm * s                             -> cb_dxn (fp32)
//          dot   += d_xn * x[c]                        -> cb_dot_acc (fp32)
//          dg     = d_xn * (x[c] * R) * (1 - s)        -> cb_dg (RNE bf16), + cb_dgb_acc[c] (fp32)
//     3. beta = R3C * sum_cols(dot)                    (exact fp32 via hi+lo @ ONES)
//     4. For each c = 0..KT-1:
//          dx[c] = rne_bf16(d_xn[c] * R - beta * x[c]) -> cb_dx
//   After all tile-rows (if NEED_GBIAS):
//     5. hi+lo REDUCE_COL on cb_dgb_acc[0..KT-1] -> cb_dgb_loc (KT fp32 tiles -> writer).
//        If n_own > 0: sum ncores peer tiles in cb_recv -> RNE bf16 -> cb_dgb_out.
#include <cstdint>

#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "rne_helper.hpp"

static_assert(DST_ACCUM_MODE == 1, "rms_adaln_packed bw requires fp32_dest_acc_en");

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t INV_C = get_compile_time_arg_val(1);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(2);
    constexpr uint32_t ONE_BITS = 0x3F800000u;

    const uint32_t nrows = get_arg_val<uint32_t>(1);
    const uint32_t n_own = get_arg_val<uint32_t>(2);
    const uint32_t ncores = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_dy = 0;
    constexpr uint32_t cb_x = 1;
    constexpr uint32_t cb_g = 2;
    constexpr uint32_t cb_gbias = 3;
    constexpr uint32_t cb_one = 4;
    constexpr uint32_t cb_m = 5;
    constexpr uint32_t cb_sq = 6;
    constexpr uint32_t cb_r = 7;          // 1 fp32 tile (R)
    constexpr uint32_t cb_r3c = 8;        // 1 fp32 tile (R^3 / C)
    constexpr uint32_t cb_dxn = 9;        // KT fp32 tiles (d_xn = dm * s)
    constexpr uint32_t cb_dot_acc = 10;   // 2 fp32 tiles (running sum of d_xn * x)
    constexpr uint32_t cb_hl = 11;        // 2 bf16 tiles (hi+lo split scratch)
    constexpr uint32_t cb_beta = 12;      // 1 fp32 tile (beta = R3C * sum_c(d_xn * x))
    constexpr uint32_t cb_dgb_acc = 13;   // KT + 1 fp32 tiles (FIFO running dg sum for gamma_b)
    constexpr uint32_t cb_s_tmp = 14;     // 1 fp32 tile (temp sigmoid s)
    constexpr uint32_t cb_dx = 16;        // KT bf16 tiles
    constexpr uint32_t cb_dg = 17;        // KT bf16 tiles (dgb col 0..KT-1)
    constexpr uint32_t cb_dbeta = 18;     // KT bf16 tiles (dgb col KT..2*KT-1)
    constexpr uint32_t cb_dgb_loc = 19;   // KT fp32 tiles (row-0 reduced local dgamma_b -> writer)
    constexpr uint32_t cb_recv = 20;      // n_own_max * ncores fp32 tiles (peer recv -> compute)
    constexpr uint32_t cb_dgb_out = 21;   // n_own_max bf16 tiles (final dgamma_b -> writer)

    mm_init(cb_x, cb_one, cb_dx, 0);
    cb_wait_front(cb_gbias, KT);
    cb_wait_front(cb_one, 1);

    for (uint32_t r = 0; r < nrows; ++r) {
        cb_wait_front(cb_dy, KT);
        cb_wait_front(cb_x, KT);
        cb_wait_front(cb_g, KT);
#if MASKED
        cb_wait_front(cb_m, 1);
#endif

        // 1. sq = x^2 -> R = rsqrt(mean(sq) + eps), R3C = R^3 / C.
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
        cb_reserve_back(cb_r3c, 1);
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
        rsqrt_tile(0);              // DST 0 = R
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 1);   // DST 1 = R^2
        mul_binary_tile(1, 0, 1);   // DST 1 = R^3
        binop_with_scalar_tile_init();
        mul_unary_tile(1, INV_C);   // DST 1 = R^3 / C
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_r);
        pack_tile(0, cb_r);
        pack_reconfig_data_format(cb_r3c);
        pack_tile(1, cb_r3c);
        tile_regs_release();
        cb_pop_front(cb_sq, KT);
        cb_push_back(cb_r, 1);
        cb_push_back(cb_r3c, 1);
        cb_wait_front(cb_r, 1);

        // 2. Channel pass: dbeta, d_xn, dot_acc += d_xn*x, dg, dgb_acc += dg.
        cb_reserve_back(cb_dg, KT);
        cb_reserve_back(cb_dbeta, KT);

        for (uint32_t c = 0; c < KT; ++c) {
            // 2a: dm -> cb_dbeta, s -> cb_s_tmp, d_xn -> cb_dxn (1 tile at a time), d_xn*x -> cb_dot_acc
            cb_reserve_back(cb_dxn, 1);
            cb_reserve_back(cb_s_tmp, 1);
            cb_reserve_back(cb_dot_acc, 1);
            tile_regs_acquire();
#if MASKED
            reconfig_data_format(cb_dy, cb_m);
            mul_bcast_cols_init_short(cb_dy, cb_m);
            mul_tiles_bcast_cols(cb_dy, cb_m, c, 0, 0);
#else
            reconfig_data_format_srca(cb_dy);
            copy_tile_to_dst_init_short(cb_dy);
            copy_tile(cb_dy, c, 0);
#endif
            reconfig_data_format(cb_g, cb_gbias);
            add_bcast_rows_init_short(cb_g, cb_gbias);
            add_tiles_bcast_rows(cb_g, cb_gbias, c, c, 1);
            sigmoid_tile_init();
            sigmoid_tile(1);            // DST 1 = s

            mul_binary_tile_init();
            mul_binary_tile(0, 1, 2);   // DST 2 = d_xn = dm * s

            reconfig_data_format_srca(cb_x);
            copy_tile_to_dst_init_short(cb_x);
            copy_tile(cb_x, c, 3);      // DST 3 = x[c]
            mul_binary_tile_init();
            mul_binary_tile(2, 3, 3);   // DST 3 = d_xn * x[c]

            rne_bf16_init();
            rne_bf16_dst(0);            // DST 0 = dbeta (RNE bf16)
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_dbeta);
            pack_tile(0, cb_dbeta);
            pack_reconfig_data_format(cb_s_tmp);
            pack_tile(1, cb_s_tmp);
            pack_reconfig_data_format(cb_dxn);
            pack_tile(2, cb_dxn);
            pack_reconfig_data_format(cb_dot_acc);
            pack_tile(3, cb_dot_acc);
            tile_regs_release();
            cb_push_back(cb_s_tmp, 1);
            cb_push_back(cb_dxn, 1);
            cb_push_back(cb_dot_acc, 1);

            // Fold cb_dot_acc when c > 0 (cb_dot_acc has [dot_old, prod]).
            if (c > 0) {
                cb_wait_front(cb_dot_acc, 2);
                tile_regs_acquire();
                reconfig_data_format_srca(cb_dot_acc);
                copy_tile_to_dst_init_short(cb_dot_acc);
                copy_tile(cb_dot_acc, 0, 0);
                copy_tile(cb_dot_acc, 1, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_dot_acc, 2);
                cb_reserve_back(cb_dot_acc, 1);
                pack_reconfig_data_format(cb_dot_acc);
                pack_tile(0, cb_dot_acc);
                tile_regs_release();
                cb_push_back(cb_dot_acc, 1);
            }

            // 2b: dg = d_xn * (x[c] * R) * (1 - s) -> cb_dg (RNE bf16) + cb_dgb_acc (exact fp32).
            cb_wait_front(cb_s_tmp, 1);
            cb_wait_front(cb_dxn, c + 1);
#if NEED_GBIAS
            if (r > 0) {
                cb_wait_front(cb_dgb_acc, 1);
            }
            cb_reserve_back(cb_dgb_acc, 1);
#endif
            tile_regs_acquire();
            reconfig_data_format_srca(cb_dxn);
            copy_tile_to_dst_init_short(cb_dxn);
            copy_tile(cb_dxn, c, 0);        // DST 0 = d_xn[c]
            reconfig_data_format_srca(cb_r);
            copy_tile_to_dst_init_short(cb_r);
            copy_tile(cb_r, 0, 1);          // DST 1 = R
            reconfig_data_format_srca(cb_x);
            copy_tile_to_dst_init_short(cb_x);
            copy_tile(cb_x, c, 2);          // DST 2 = x[c]
            mul_binary_tile_init();
            mul_binary_tile(2, 1, 2);       // DST 2 = xn = x[c] * R
            mul_binary_tile(2, 0, 2);       // DST 2 = d_xn * xn

            reconfig_data_format_srca(cb_s_tmp);
            copy_tile_to_dst_init_short(cb_s_tmp);
            copy_tile(cb_s_tmp, 0, 3);      // DST 3 = s
            binop_with_scalar_tile_init();
            rsub_unary_tile(3, ONE_BITS);   // DST 3 = 1 - s
            mul_binary_tile_init();
            mul_binary_tile(2, 3, 0);       // DST 0 = dg (for RNE bf16)
#if NEED_GBIAS
            mul_binary_tile(2, 3, 1);       // DST 1 = dg (exact fp32)
            if (r > 0) {
                reconfig_data_format_srca(cb_dgb_acc);
                copy_tile_to_dst_init_short(cb_dgb_acc);
                copy_tile(cb_dgb_acc, 0, 2);
                add_binary_tile_init();
                add_binary_tile(1, 2, 1);   // DST 1 = dgb_acc_new (exact fp32)
            }
#endif
            rne_bf16_init();
            rne_bf16_dst(0);                // DST 0 = dg (RNE bf16)
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_dg);
            pack_tile(0, cb_dg);
#if NEED_GBIAS
            pack_reconfig_data_format(cb_dgb_acc);
            pack_tile(1, cb_dgb_acc);
#endif
            tile_regs_release();
            cb_pop_front(cb_s_tmp, 1);
#if NEED_GBIAS
            if (r > 0) {
                cb_pop_front(cb_dgb_acc, 1);
            }
            cb_push_back(cb_dgb_acc, 1);
#endif
        }
        cb_push_back(cb_dg, KT);
        cb_push_back(cb_dbeta, KT);

        // 3. beta = R3C * sum_cols(dot_acc) (exact fp32 via hi+lo @ ONES).
        cb_wait_front(cb_dot_acc, 1);
        cb_reserve_back(cb_hl, 2);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_dot_acc);
        copy_tile_to_dst_init_short(cb_dot_acc);
        copy_tile(cb_dot_acc, 0, 0);
        copy_tile(cb_dot_acc, 0, 1);
        rne_bf16_init();
        rne_bf16_dst(1);               // hi
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);      // lo = dot - hi
        rne_bf16_init();
        rne_bf16_dst(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_hl);
        pack_tile(1, cb_hl);
        pack_tile(0, cb_hl);
        tile_regs_release();
        cb_pop_front(cb_dot_acc, 1);
        cb_push_back(cb_hl, 2);

        cb_wait_front(cb_hl, 2);
        cb_wait_front(cb_r3c, 1);
        cb_reserve_back(cb_beta, 1);
        tile_regs_acquire();
        reconfig_data_format(cb_one, cb_hl);
        mm_init_short(cb_hl, cb_one, 0);
        matmul_tiles(cb_hl, cb_one, 0, 0, 0);
        matmul_tiles(cb_hl, cb_one, 1, 0, 0);
        reconfig_data_format_srca(cb_r3c);
        copy_tile_to_dst_init_short(cb_r3c);
        copy_tile(cb_r3c, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);      // DST 0 = beta = R3C * sum_c(d_xn * x)
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_beta);
        pack_tile(0, cb_beta);
        tile_regs_release();
        cb_pop_front(cb_hl, 2);
        cb_pop_front(cb_r3c, 1);
        cb_push_back(cb_beta, 1);

        // 4. dx[c] = rne_bf16(d_xn[c] * R - beta * x[c]).
        cb_wait_front(cb_beta, 1);
        cb_reserve_back(cb_dx, KT);
        for (uint32_t c = 0; c < KT; ++c) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_dxn);
            copy_tile_to_dst_init_short(cb_dxn);
            copy_tile(cb_dxn, c, 0);
            reconfig_data_format_srca(cb_r);
            copy_tile_to_dst_init_short(cb_r);
            copy_tile(cb_r, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);      // DST 0 = d_xn[c] * R

            reconfig_data_format_srca(cb_x);
            copy_tile_to_dst_init_short(cb_x);
            copy_tile(cb_x, c, 2);
            reconfig_data_format_srca(cb_beta);
            copy_tile_to_dst_init_short(cb_beta);
            copy_tile(cb_beta, 0, 3);
            mul_binary_tile_init();
            mul_binary_tile(2, 3, 2);      // DST 2 = beta * x[c]
            sub_binary_tile_init();
            sub_binary_tile(0, 2, 0);      // DST 0 = dx[c]
            rne_bf16_init();
            rne_bf16_dst(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_dx);
            pack_tile(0, cb_dx);
            tile_regs_release();
        }
        cb_push_back(cb_dx, KT);

        cb_pop_front(cb_beta, 1);
        cb_pop_front(cb_r, 1);
        cb_pop_front(cb_dxn, KT);
        cb_pop_front(cb_dy, KT);
        cb_pop_front(cb_x, KT);
        cb_pop_front(cb_g, KT);
#if MASKED
        cb_pop_front(cb_m, 1);
#endif
    }

#if NEED_GBIAS
    // 5. Row-reduce each cb_dgb_acc[c] (32 rows -> row 0) via exact hi+lo REDUCE_COL -> cb_dgb_loc.
    cb_wait_front(cb_dgb_acc, KT);
    cb_reserve_back(cb_dgb_loc, KT);
    for (uint32_t c = 0; c < KT; ++c) {
        cb_reserve_back(cb_hl, 2);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_dgb_acc);
        copy_tile_to_dst_init_short(cb_dgb_acc);
        copy_tile(cb_dgb_acc, c, 0);
        copy_tile(cb_dgb_acc, c, 1);
        rne_bf16_init();
        rne_bf16_dst(1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        rne_bf16_init();
        rne_bf16_dst(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_hl);
        pack_tile(1, cb_hl);
        pack_tile(0, cb_hl);
        tile_regs_release();
        cb_push_back(cb_hl, 2);

        cb_wait_front(cb_hl, 2);
        reconfig_data_format(cb_hl, cb_one);
        pack_reconfig_data_format(cb_dgb_loc);
        tile_regs_acquire();
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_hl, cb_one, cb_dgb_loc);
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_hl, cb_one, 0, 0, 0);
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_hl, cb_one, 1, 0, 0);
        reduce_uninit<true>();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_dgb_loc);
        tile_regs_release();
        cb_pop_front(cb_hl, 2);
    }
    cb_pop_front(cb_dgb_acc, KT);
    cb_push_back(cb_dgb_loc, KT);

    // 6. Reduce ncores peer tiles for each owned tile k = 0..n_own-1 -> RNE bf16 -> cb_dgb_out.
    if (n_own > 0) {
        cb_wait_front(cb_recv, n_own * ncores);
        cb_reserve_back(cb_dgb_out, n_own);
        for (uint32_t k = 0; k < n_own; ++k) {
            const uint32_t base = k * ncores;
            tile_regs_acquire();
            reconfig_data_format_srca(cb_recv);
            copy_tile_to_dst_init_short(cb_recv);
            copy_tile(cb_recv, base, 0);
            for (uint32_t p = 1; p < ncores; ++p) {
                reconfig_data_format_srca(cb_recv);
                copy_tile_to_dst_init_short(cb_recv);
                copy_tile(cb_recv, base + p, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            rne_bf16_init();
            rne_bf16_dst(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_dgb_out);
            pack_tile(0, cb_dgb_out);
            tile_regs_release();
        }
        cb_pop_front(cb_recv, n_own * ncores);
        cb_push_back(cb_dgb_out, n_own);
    }
#endif

    cb_pop_front(cb_gbias, KT);
    cb_pop_front(cb_one, 1);
}
