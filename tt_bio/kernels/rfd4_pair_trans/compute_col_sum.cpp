// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused leading-dimension column sum compute (+ optional fused typecast output)
// with pure FPU CH4 accumulation and in-kernel cross-core hardware REDUCE_COL
// (tt_bio/rfd4/pair_trans_fused.py).
#include <cstdint>

#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t DO_CAST = get_compile_time_arg_val(1);
    constexpr uint32_t IN_KERNEL_RED = get_compile_time_arg_val(2);
    constexpr uint32_t N_RED_CORES = get_compile_time_arg_val(3);
    constexpr uint32_t N_RED_TILES = get_compile_time_arg_val(4);
    constexpr uint32_t ROUNDS = get_compile_time_arg_val(5);
    constexpr uint32_t CH4 = (Wt % 4 == 0) ? 4 : ((Wt % 2 == 0) ? 2 : 1);

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_1;
    constexpr uint32_t cb_acc = tt::CBIndex::c_2;      // 2 * Wt fp32 tiles (Default unpack)
    constexpr uint32_t cb_cast = tt::CBIndex::c_16;    // Optional cast output (2 * Wt tiles)
    constexpr uint32_t cb_wo = tt::CBIndex::c_17;      // Wt fp32 partial tiles
    constexpr uint32_t cb_red = tt::CBIndex::c_18;     // ROUNDS * N_RED_TILES fp32 tiles
    constexpr uint32_t cb_red_out = tt::CBIndex::c_19; // 1 fp32 reduced output tile

    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    const uint32_t core = IN_KERNEL_RED ? get_arg_val<uint32_t>(1) : 0;

    binary_op_init_common(cb_x, cb_scaler, cb_acc);
    cb_wait_front(cb_scaler, 1);

    if (num_rows > 0) {
        // Row 0: copy cb_x -> cb_acc (and optional cb_cast).
        cb_wait_front(cb_x, Wt);
        cb_reserve_back(cb_acc, Wt);
        if constexpr (DO_CAST) {
            cb_reserve_back(cb_cast, Wt);
        }
        reconfig_data_format_srca(cb_x);
        copy_tile_to_dst_init_short(cb_x);
        if constexpr (!DO_CAST) {
            pack_reconfig_data_format(cb_acc);
        }
        for (uint32_t i = 0; i < Wt; i += CH4) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < CH4; ++k) {
                copy_tile(cb_x, i + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (DO_CAST) {
                pack_reconfig_data_format(cb_cast);
                for (uint32_t k = 0; k < CH4; ++k) {
                    pack_tile(k, cb_cast);
                }
                pack_reconfig_data_format(cb_acc);
            }
            for (uint32_t k = 0; k < CH4; ++k) {
                pack_tile(k, cb_acc);
            }
            tile_regs_release();
        }
        cb_push_back(cb_acc, Wt);
        if constexpr (DO_CAST) {
            cb_push_back(cb_cast, Wt);
        }
        cb_pop_front(cb_x, Wt);

        // Rows 1..num_rows-1: pure FPU CH4 acc += x (init ONCE outside row loop when !DO_CAST!).
        if constexpr (!DO_CAST) {
            reconfig_data_format(cb_acc, cb_x);
            pack_reconfig_data_format(cb_acc);
            add_tiles_init(cb_acc, cb_x);
        }
        for (uint32_t r = 1; r < num_rows; ++r) {
            cb_wait_front(cb_x, Wt);
            if constexpr (DO_CAST) {
                cb_reserve_back(cb_cast, Wt);
                reconfig_data_format_srca(cb_x);
                pack_reconfig_data_format(cb_cast);
                copy_tile_to_dst_init_short(cb_x);
                for (uint32_t i = 0; i < Wt; i += CH4) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < CH4; ++k) {
                        copy_tile(cb_x, i + k, k);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < CH4; ++k) {
                        pack_tile(k, cb_cast);
                    }
                    tile_regs_release();
                }
                cb_push_back(cb_cast, Wt);
                reconfig_data_format(cb_acc, cb_x);
                pack_reconfig_data_format(cb_acc);
                add_tiles_init(cb_acc, cb_x);
            }
            cb_wait_front(cb_acc, Wt);
            cb_reserve_back(cb_acc, Wt);
            for (uint32_t i = 0; i < Wt; i += CH4) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < CH4; ++k) {
                    add_tiles(cb_acc, cb_x, i + k, i + k, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < CH4; ++k) {
                    pack_tile(k, cb_acc);
                }
                tile_regs_release();
            }
            cb_push_back(cb_acc, Wt);
            cb_pop_front(cb_acc, Wt);
            cb_pop_front(cb_x, Wt);
        }

        // Direct REDUCE_COL from cb_acc -> cb_wo (zero staging pass!).
        cb_wait_front(cb_acc, Wt);
        reconfig_data_format(cb_acc, cb_scaler);
        pack_reconfig_data_format(cb_wo);
        cb_reserve_back(cb_wo, Wt);
        for (uint32_t i = 0; i < Wt; i += CH4) {
            tile_regs_acquire();
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_acc, cb_scaler, cb_wo);
            for (uint32_t k = 0; k < CH4; ++k) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_acc, cb_scaler, i + k, 0, k);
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
        cb_pop_front(cb_acc, Wt);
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
