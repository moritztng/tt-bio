// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused ReLU backward + bias-grad compute with CH2 DEST batching and in-kernel
// cross-core hardware REDUCE_COL (tt_bio/rfd4/pair_trans_fused.py):
// - Computes dh = (h > 0) ? dout : 0 (bit-exact for bf16/bfp8/fp32 h) AND accumulates
//   db_partial = sum_rows(dh) in exact 24-bit fp32 L1 (UnpackToDestFp32 on cb_acc).
// - Batches 2 tiles per tile_regs_acquire() (halving DEST syncs and format reconfigs).
// - On reducer cores (0..N_RED_CORES-1), reduces all NUM_CORES partials in hardware FPU
//   via REDUCE_COL, producing final [1, H] fp32 db with zero lead_sum dispatches.
#include <cstdint>

#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/comp.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t BLK = get_compile_time_arg_val(1);
    constexpr uint32_t IN_KERNEL_RED = get_compile_time_arg_val(2);
    constexpr uint32_t N_RED_CORES = get_compile_time_arg_val(3);
    constexpr uint32_t N_RED_TILES = get_compile_time_arg_val(4);
    constexpr uint32_t ROUNDS = get_compile_time_arg_val(5);
    constexpr uint32_t CH4 = (Wt % 4 == 0) ? 4 : ((Wt % 2 == 0) ? 2 : 1);

    constexpr uint32_t cb_d = tt::CBIndex::c_0;
    constexpr uint32_t cb_h = tt::CBIndex::c_1;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;
    constexpr uint32_t cb_acc = tt::CBIndex::c_3;      // 2 * Wt fp32 tiles, UnpackToDestFp32
    constexpr uint32_t cb_tmp = tt::CBIndex::c_4;      // Wt fp32 tiles, Default unpack for REDUCE_COL
    constexpr uint32_t cb_out = tt::CBIndex::c_16;     // 2 * BLK output tiles
    constexpr uint32_t cb_wo = tt::CBIndex::c_17;      // Wt fp32 bias-grad partial tiles
    constexpr uint32_t cb_red = tt::CBIndex::c_18;     // ROUNDS * N_RED_TILES fp32 tiles (Default unpack)
    constexpr uint32_t cb_red_out = tt::CBIndex::c_19; // 1 fp32 reduced output tile

    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    const uint32_t core = IN_KERNEL_RED ? get_arg_val<uint32_t>(1) : 0;

    binary_op_init_common(cb_d, cb_scaler, cb_out);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t r = 0; r < num_rows; ++r) {
        if (r > 0) {
            cb_wait_front(cb_acc, Wt);
        }
        cb_reserve_back(cb_acc, Wt);

        for (uint32_t k0 = 0; k0 < Wt; k0 += BLK) {
            const uint32_t n = (Wt - k0 < BLK) ? (Wt - k0) : BLK;
            cb_wait_front(cb_h, n);
            cb_wait_front(cb_d, n);
            cb_reserve_back(cb_out, n);

            uint32_t j = 0;
            // CH2 fast path: 2 tiles per DEST acquire (regs 0..1 = dh, regs 2..3 = d / acc+dh).
            for (; j + 1 < n; j += 2) {
                tile_regs_acquire();
                reconfig_data_format_srca(cb_h);
                copy_tile_to_dst_init_short(cb_h);
                copy_tile(cb_h, j, 0);
                copy_tile(cb_h, j + 1, 1);
                gtz_tile_init();
                gtz_tile(0);
                gtz_tile(1);

                reconfig_data_format_srca(cb_d);
                copy_tile_to_dst_init_short(cb_d);
                copy_tile(cb_d, j, 2);
                copy_tile(cb_d, j + 1, 3);
                mul_binary_tile_init();
                mul_binary_tile(2, 0, 0);  // reg 0 = dh[j]
                mul_binary_tile(3, 1, 1);  // reg 1 = dh[j+1]

                if (r > 0) {
                    reconfig_data_format_srca(cb_acc);
                    copy_tile_to_dst_init_short(cb_acc);
                    copy_tile(cb_acc, k0 + j, 2);
                    copy_tile(cb_acc, k0 + j + 1, 3);
                    add_binary_tile_init();
                    add_binary_tile(0, 2, 2);  // reg 2 = acc + dh[j]
                    add_binary_tile(1, 3, 3);  // reg 3 = acc + dh[j+1]
                }
                tile_regs_commit();

                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                pack_tile(0, cb_out);
                pack_tile(1, cb_out);
                pack_reconfig_data_format(cb_acc);
                if (r == 0) {
                    pack_tile(0, cb_acc);
                    pack_tile(1, cb_acc);
                } else {
                    pack_tile(2, cb_acc);
                    pack_tile(3, cb_acc);
                }
                tile_regs_release();
            }

            // Odd tail tile (if Wt or BLK is odd).
            for (; j < n; ++j) {
                tile_regs_acquire();
                reconfig_data_format_srca(cb_h);
                copy_tile_to_dst_init_short(cb_h);
                copy_tile(cb_h, j, 0);
                gtz_tile_init();
                gtz_tile(0);

                reconfig_data_format_srca(cb_d);
                copy_tile_to_dst_init_short(cb_d);
                copy_tile(cb_d, j, 1);
                mul_binary_tile_init();
                mul_binary_tile(1, 0, 0);

                if (r > 0) {
                    reconfig_data_format_srca(cb_acc);
                    copy_tile_to_dst_init_short(cb_acc);
                    copy_tile(cb_acc, k0 + j, 2);
                    add_binary_tile_init();
                    add_binary_tile(0, 2, 2);
                }
                tile_regs_commit();

                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                pack_tile(0, cb_out);
                pack_reconfig_data_format(cb_acc);
                pack_tile(r == 0 ? 0 : 2, cb_acc);
                tile_regs_release();
            }

            cb_pop_front(cb_h, n);
            cb_pop_front(cb_d, n);
            cb_push_back(cb_out, n);
        }

        cb_push_back(cb_acc, Wt);
        if (r > 0) {
            cb_pop_front(cb_acc, Wt);
        }
    }

    if (num_rows > 0) {
        // Stage cb_acc (UnpackToDestFp32) into cb_tmp (Default unpack) for REDUCE_COL.
        cb_wait_front(cb_acc, Wt);
        reconfig_data_format_srca(cb_acc);
        pack_reconfig_data_format(cb_tmp);
        copy_tile_to_dst_init_short(cb_acc);
        cb_reserve_back(cb_tmp, Wt);
        for (uint32_t i = 0; i < Wt; i += CH4) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < CH4; ++k) {
                copy_tile(cb_acc, i + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < CH4; ++k) {
                pack_tile(k, cb_tmp);
            }
            tile_regs_release();
        }
        cb_push_back(cb_tmp, Wt);
        cb_pop_front(cb_acc, Wt);

        // Reduce each tile's 32 rows into row 0 (scaler = 1.0 -> exact sum).
        cb_wait_front(cb_tmp, Wt);
        reconfig_data_format(cb_tmp, cb_scaler);
        pack_reconfig_data_format(cb_wo);
        cb_reserve_back(cb_wo, Wt);
        for (uint32_t i = 0; i < Wt; i += CH4) {
            tile_regs_acquire();
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_tmp, cb_scaler, cb_wo);
            for (uint32_t k = 0; k < CH4; ++k) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_tmp, cb_scaler, i + k, 0, k);
            }
            reduce_uninit<true>();
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < CH4; ++k) {
                pack_tile(k, cb_wo);
            }
            tile_regs_release();
        }
        cb_push_back(cb_wo, Wt);
        cb_pop_front(cb_tmp, Wt);
    }

    if constexpr (IN_KERNEL_RED) {
        if (core < N_RED_CORES) {
            cb_wait_front(cb_red, ROUNDS * N_RED_TILES);
            reconfig_data_format(cb_red, cb_scaler);
            pack_reconfig_data_format(cb_red_out);
            for (uint32_t slot = 0; slot < ROUNDS; ++slot) {
                const uint32_t j = core + slot * N_RED_CORES;
                if (j < Wt) {
                    cb_reserve_back(cb_red_out, 1);
                    tile_regs_acquire();
                    reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_red, cb_scaler, cb_red_out);
                    const uint32_t base = slot * N_RED_TILES;
                    for (uint32_t t = 0; t < N_RED_TILES; ++t) {
                        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_red, cb_scaler, base + t, 0, 0);
                    }
                    reduce_uninit<true>();
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_red_out);
                    tile_regs_release();
                    cb_push_back(cb_red_out, 1);
                }
            }
            cb_pop_front(cb_red, ROUNDS * N_RED_TILES);
        }
    }
}
