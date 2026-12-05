// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_outer_hadamard backward compute (single-pass with in-kernel all-to-all L1 reduction):
//   1. If MASKED: pi_m = pi * col0(mask) ONCE.
//   2. For il = 0..31:
//        For jt = 0..NT-1, ck = 0..KT_SUB-1:
//          dpi_acc[jt, ck] += g[jt, ck] * row0(pj_row[ck])   (exact fp32)
//          dpj_acc[ck]     += g[jt, ck] * pi_m[jt, ck]       (exact fp32)
//        After jt = NT-1: hi+lo REDUCE_COL of dpj_acc[0..KT_SUB-1] -> cb_dpj_row (exact fp32 row 0).
//      On il == 31, dpi_acc is pushed to contiguous cb_dpi_out (SUB_TILES fp32 tiles) for writer.
//   3. Waits cb_dpj_tile (KT_SUB fp32 tiles assembled by writer) -> mask by cb_m[ib] -> RNE bf16 -> cb_dpj_out.
//   4. Waits cb_recv (NT * KT_SUB fp32 tiles gathered by writer across peers 0..NT-1) ->
//      sums NT peers in exact fp32 -> mask by cb_m[ib] -> RNE bf16 -> cb_dpi_final.
#include <cstdint>

#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "rne_helper.hpp"

static_assert(DST_ACCUM_MODE == 1, "pair_outer_hadamard bw requires fp32_dest_acc_en");

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t KT_SUB = get_compile_time_arg_val(1);

    const uint32_t ib = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_g = 0;
    constexpr uint32_t cb_pi_in = 1;
    constexpr uint32_t cb_pj = 2;
    constexpr uint32_t cb_m = 4;
    constexpr uint32_t cb_ones = 5;
    constexpr uint32_t cb_pi_m = 6;
    constexpr uint32_t cb_dpi = 7;
    constexpr uint32_t cb_dpj_acc = 8;
    constexpr uint32_t cb_dpj_red = 9;
    constexpr uint32_t cb_dpi_out = 16;
    constexpr uint32_t cb_dpj_row = 17;
    constexpr uint32_t cb_dpj_tile = 18;
    constexpr uint32_t cb_recv = 19;
    constexpr uint32_t cb_dpj_out = 20;
    constexpr uint32_t cb_dpi_final = 21;

    constexpr uint32_t SUB_TILES = NT * KT_SUB;

    binary_op_init_common(cb_pi_in, cb_pj, cb_dpi);
    cb_wait_front(cb_ones, 1);
    cb_wait_front(cb_pi_in, SUB_TILES);
#if MASKED
    cb_wait_front(cb_m, NT);
    cb_reserve_back(cb_pi_m, SUB_TILES);
    reconfig_data_format(cb_pi_in, cb_m);
    mul_bcast_cols_init_short(cb_pi_in, cb_m);
    pack_reconfig_data_format(cb_pi_m);
    for (uint32_t jt = 0; jt < NT; ++jt) {
        for (uint32_t ck = 0; ck < KT_SUB; ) {
            const uint32_t n = (ck + 4 <= KT_SUB) ? 4 : (KT_SUB - ck);
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) {
                mul_tiles_bcast_cols(cb_pi_in, cb_m, jt * KT_SUB + ck + k, jt, k);
            }
            rne_bf16_init();
            for (uint32_t k = 0; k < n; ++k) {
                rne_bf16_dst(k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) {
                pack_tile(k, cb_pi_m);
            }
            tile_regs_release();
            ck += n;
        }
    }
    cb_pop_front(cb_pi_in, SUB_TILES);
    cb_push_back(cb_pi_m, SUB_TILES);
    cb_wait_front(cb_pi_m, SUB_TILES);
#endif
    constexpr uint32_t cb_pi_use = MASKED ? cb_pi_m : cb_pi_in;

    // Main loop over 32 rows il = 0..31.
    for (uint32_t il = 0; il < 32; ++il) {
        cb_wait_front(cb_pj, KT_SUB);
        const uint32_t dpi_dst_cb = (il == 31) ? cb_dpi_out : cb_dpi;

        for (uint32_t jt = 0; jt < NT; ++jt) {
            cb_wait_front(cb_g, KT_SUB);
            if (il > 0) {
                cb_wait_front(cb_dpi, KT_SUB);
            }
            if (jt > 0) {
                cb_wait_front(cb_dpj_acc, KT_SUB);
            }
            cb_reserve_back(dpi_dst_cb, KT_SUB);
            cb_reserve_back(cb_dpj_acc, KT_SUB);

            for (uint32_t ck = 0; ck < KT_SUB; ++ck) {
                const uint32_t pi_idx = jt * KT_SUB + ck;
                tile_regs_acquire();
#if G_FP32
                // Exact fp32 g path:
                // DST 0 = g (fp32), DST 1 = row0(pj) -> DST 2 = g * pj -> + dpi_old
                reconfig_data_format_srca(cb_g);
                copy_tile_to_dst_init_short(cb_g);
                copy_tile(cb_g, ck, 0);

                reconfig_data_format(cb_ones, cb_pj);
                mul_bcast_rows_init_short(cb_ones, cb_pj);
                mul_tiles_bcast_rows(cb_ones, cb_pj, 0, ck, 1);

                mul_binary_tile_init();
                mul_binary_tile(0, 1, 2);  // DST 2 = g * pj

                if (il > 0) {
                    reconfig_data_format_srca(cb_dpi);
                    copy_tile_to_dst_init_short(cb_dpi);
                    copy_tile(cb_dpi, ck, 1);
                    add_binary_tile_init();
                    add_binary_tile(2, 1, 2);  // DST 2 = dpi_new
                }

                // DST 1 = pi_m (bf16->fp32) -> DST 0 = g * pi_m -> + dpj_old
                reconfig_data_format_srca(cb_pi_use);
                copy_tile_to_dst_init_short(cb_pi_use);
                copy_tile(cb_pi_use, pi_idx, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);  // DST 0 = g * pi_m

                if (jt > 0) {
                    reconfig_data_format_srca(cb_dpj_acc);
                    copy_tile_to_dst_init_short(cb_dpj_acc);
                    copy_tile(cb_dpj_acc, ck, 3);
                    add_binary_tile_init();
                    add_binary_tile(0, 3, 0);  // DST 0 = dpj_new
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(dpi_dst_cb);
                pack_tile(2, dpi_dst_cb);
                pack_reconfig_data_format(cb_dpj_acc);
                pack_tile(0, cb_dpj_acc);
                tile_regs_release();
#else
                // Fast bf16 g path:
                // DST 0 = g * row0(pj) + dpi_old; DST 2 = g * pi_m + dpj_old
                reconfig_data_format(cb_g, cb_pj);
                mul_bcast_rows_init_short(cb_g, cb_pj);
                mul_tiles_bcast_rows(cb_g, cb_pj, ck, ck, 0);

                reconfig_data_format(cb_g, cb_pi_use);
                mul_tiles_init(cb_g, cb_pi_use);
                mul_tiles(cb_g, cb_pi_use, ck, pi_idx, 2);

                if (il > 0) {
                    reconfig_data_format_srca(cb_dpi);
                    copy_tile_to_dst_init_short(cb_dpi);
                    copy_tile(cb_dpi, ck, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
                if (jt > 0) {
                    reconfig_data_format_srca(cb_dpj_acc);
                    copy_tile_to_dst_init_short(cb_dpj_acc);
                    copy_tile(cb_dpj_acc, ck, 3);
                    add_binary_tile_init();
                    add_binary_tile(2, 3, 2);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(dpi_dst_cb);
                pack_tile(0, dpi_dst_cb);
                pack_reconfig_data_format(cb_dpj_acc);
                pack_tile(2, cb_dpj_acc);
                tile_regs_release();
#endif
            }

            cb_pop_front(cb_g, KT_SUB);
            if (il > 0) {
                cb_pop_front(cb_dpi, KT_SUB);
            }
            if (jt > 0) {
                cb_pop_front(cb_dpj_acc, KT_SUB);
            }
            cb_push_back(dpi_dst_cb, KT_SUB);
            cb_push_back(cb_dpj_acc, KT_SUB);
        }

        cb_pop_front(cb_pj, KT_SUB);

        // Hi+lo REDUCE_COL of cb_dpj_acc[0..KT_SUB-1] -> exact fp32 row 0 in cb_dpj_row.
        cb_wait_front(cb_dpj_acc, KT_SUB);
        cb_reserve_back(cb_dpj_row, KT_SUB);
        for (uint32_t ck = 0; ck < KT_SUB; ++ck) {
            cb_reserve_back(cb_dpj_red, 2);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_dpj_acc);
            copy_tile_to_dst_init_short(cb_dpj_acc);
            copy_tile(cb_dpj_acc, ck, 0);  // exact fp32 S
            copy_tile(cb_dpj_acc, ck, 1);  // S -> hi
            rne_bf16_init();
            rne_bf16_dst(1);               // hi = rne_bf16(S)
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);      // lo = S - hi
            rne_bf16_init();
            rne_bf16_dst(0);               // rne_bf16(lo)
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_dpj_red);
            pack_tile(1, cb_dpj_red);
            pack_tile(0, cb_dpj_red);
            tile_regs_release();
            cb_push_back(cb_dpj_red, 2);

            cb_wait_front(cb_dpj_red, 2);
            reconfig_data_format(cb_dpj_red, cb_ones);
            pack_reconfig_data_format(cb_dpj_row);
            tile_regs_acquire();
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_dpj_red, cb_ones, cb_dpj_row);
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_dpj_red, cb_ones, 0, 0, 0);
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_dpj_red, cb_ones, 1, 0, 0);
            reduce_uninit<true>();
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_dpj_row);
            tile_regs_release();
            cb_pop_front(cb_dpj_red, 2);
        }
        cb_pop_front(cb_dpj_acc, KT_SUB);
        cb_push_back(cb_dpj_row, KT_SUB);
    }

    // Done with cb_pi_use.
    cb_pop_front(cb_pi_use, SUB_TILES);

    // Phase 2: Mask + RNE finalize dpj_tile -> cb_dpj_out (runs overlapped with writer NoC all-to-all!).
    cb_wait_front(cb_dpj_tile, KT_SUB);
    cb_reserve_back(cb_dpj_out, KT_SUB);
    for (uint32_t ck = 0; ck < KT_SUB; ++ck) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_dpj_tile);
        copy_tile_to_dst_init_short(cb_dpj_tile);
        copy_tile(cb_dpj_tile, ck, 0);
#if MASKED
        reconfig_data_format(cb_ones, cb_m);
        mul_bcast_cols_init_short(cb_ones, cb_m);
        mul_tiles_bcast_cols(cb_ones, cb_m, 0, ib, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
#endif
        rne_bf16_init();
        rne_bf16_dst(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_dpj_out);
        pack_tile(0, cb_dpj_out);
        tile_regs_release();
    }
    cb_pop_front(cb_dpj_tile, KT_SUB);
    cb_push_back(cb_dpj_out, KT_SUB);

    // Phase 3: Reduce NT peer slices in cb_recv -> mask + RNE -> cb_dpi_final.
    cb_wait_front(cb_recv, SUB_TILES);
    cb_reserve_back(cb_dpi_final, KT_SUB);
    for (uint32_t ck = 0; ck < KT_SUB; ++ck) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_recv);
        copy_tile_to_dst_init_short(cb_recv);
        copy_tile(cb_recv, ck, 0);  // peer 0
        for (uint32_t p = 1; p < NT; ++p) {
            reconfig_data_format_srca(cb_recv);
            copy_tile_to_dst_init_short(cb_recv);
            copy_tile(cb_recv, p * KT_SUB + ck, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
#if MASKED
        reconfig_data_format(cb_ones, cb_m);
        mul_bcast_cols_init_short(cb_ones, cb_m);
        mul_tiles_bcast_cols(cb_ones, cb_m, 0, ib, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
#endif
        rne_bf16_init();
        rne_bf16_dst(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_dpi_final);
        pack_tile(0, cb_dpi_final);
        tile_regs_release();
    }
    cb_pop_front(cb_recv, SUB_TILES);
    cb_push_back(cb_dpi_final, KT_SUB);

#if MASKED
    cb_pop_front(cb_m, NT);
#endif
    cb_pop_front(cb_ones, 1);
}
