// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused ReLU backward + bias-grad compute (tt_bio/rfd4/pair_trans_fused.py):
// - When FPU_FAST=1 (bf16 dout, 100% of training): pure FPU CH4 pipeline:
//   Pass 1 (CH4): cb_h -> gtz -> cb_mask (bf16 0.0/1.0, exact)
//   Pass 2 (CH4, FPU): cb_d * cb_mask -> cb_out (and cb_acc on r==0)
//   Pass 3 (CH4, FPU acc_to_dest, r>0): copy_tile(cb_acc, UnpackToDestFp32) + cb_d * cb_mask -> cb_acc
//   Eliminates all SFPU mul_binary_tile / add_binary_tile in the hot loop.
// - When FPU_FAST=0 (fp32 dout): exact 24-bit fp32 CH2 SFPU path.
// - Exact 24-bit IEEE-754 fp32 cross-core reduction on reducer cores (UnpackToDestFp32 + add_binary_tile,
//   followed by exact fp32 32-row fold in writer — zero TF32 truncation, zero lead_sum dispatches).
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
    constexpr uint32_t FPU_FAST = get_compile_time_arg_val(6);
    constexpr uint32_t CH4 = (Wt % 4 == 0) ? 4 : ((Wt % 2 == 0) ? 2 : 1);

    constexpr uint32_t cb_d = tt::CBIndex::c_0;
    constexpr uint32_t cb_h = tt::CBIndex::c_1;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;
    constexpr uint32_t cb_acc = tt::CBIndex::c_3;      // 2 * Wt fp32 tiles, UnpackToDestFp32
    constexpr uint32_t cb_tmp = tt::CBIndex::c_4;      // Wt fp32 tiles, Default unpack for REDUCE_COL
    constexpr uint32_t cb_mask = tt::CBIndex::c_5;     // BLK bf16 mask tiles (0.0 / 1.0)
    constexpr uint32_t cb_out = tt::CBIndex::c_16;     // 2 * BLK output tiles
    constexpr uint32_t cb_wo = tt::CBIndex::c_17;      // Wt fp32 bias-grad partial tiles
    constexpr uint32_t cb_red = tt::CBIndex::c_18;     // ROUNDS * N_RED_TILES fp32 tiles, UnpackToDestFp32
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

            if constexpr (FPU_FAST) {
                // Pass 1 (CH4): cb_h -> gtz -> cb_mask (bf16 0.0 / 1.0), then pop cb_h early.
                cb_wait_front(cb_h, n);
                cb_reserve_back(cb_mask, n);
                reconfig_data_format_srca(cb_h);
                pack_reconfig_data_format(cb_mask);
                copy_tile_to_dst_init_short(cb_h);
                gtz_tile_init();
                for (uint32_t j = 0; j < n;) {
                    const uint32_t step = (n - j >= 4) ? 4 : ((n - j >= 2) ? 2 : 1);
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < step; ++k) {
                        copy_tile(cb_h, j + k, k);
                        gtz_tile(k);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < step; ++k) {
                        pack_tile(k, cb_mask);
                    }
                    tile_regs_release();
                    j += step;
                }
                cb_push_back(cb_mask, n);
                cb_pop_front(cb_h, n);

                // Pass 2 (CH4 pure FPU): dh = cb_d * cb_mask -> cb_out (and cb_acc on r==0).
                cb_wait_front(cb_d, n);
                cb_wait_front(cb_mask, n);
                cb_reserve_back(cb_out, n);
                reconfig_data_format(cb_d, cb_mask);
                mul_tiles_init(cb_d, cb_mask);
                if (r == 0) {
                    for (uint32_t j = 0; j < n;) {
                        const uint32_t step = (n - j >= 4) ? 4 : ((n - j >= 2) ? 2 : 1);
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < step; ++k) {
                            mul_tiles(cb_d, cb_mask, j + k, j + k, k);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_reconfig_data_format(cb_out);
                        for (uint32_t k = 0; k < step; ++k) {
                            pack_tile(k, cb_out);
                        }
                        pack_reconfig_data_format(cb_acc);
                        for (uint32_t k = 0; k < step; ++k) {
                            pack_tile(k, cb_acc);
                        }
                        tile_regs_release();
                        j += step;
                    }
                } else {
                    pack_reconfig_data_format(cb_out);
                    for (uint32_t j = 0; j < n;) {
                        const uint32_t step = (n - j >= 4) ? 4 : ((n - j >= 2) ? 2 : 1);
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < step; ++k) {
                            mul_tiles(cb_d, cb_mask, j + k, j + k, k);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t k = 0; k < step; ++k) {
                            pack_tile(k, cb_out);
                        }
                        tile_regs_release();
                        j += step;
                    }
                }
                cb_push_back(cb_out, n);

                // Pass 3 (CH4 pure FPU acc_to_dest, r>0): exact 24-bit fp32 cb_acc += cb_d * cb_mask.
                if (r > 0) {
                    pack_reconfig_data_format(cb_acc);
                    for (uint32_t j = 0; j < n;) {
                        const uint32_t step = (n - j >= 4) ? 4 : ((n - j >= 2) ? 2 : 1);
                        tile_regs_acquire();
                        reconfig_data_format_srca(cb_acc);
                        copy_tile_to_dst_init_short(cb_acc);
                        for (uint32_t k = 0; k < step; ++k) {
                            copy_tile(cb_acc, k0 + j + k, k);
                        }
                        reconfig_data_format(cb_d, cb_mask);
                        binary_tiles_init<true, ELWMUL>(cb_d, cb_mask, true);
                        for (uint32_t k = 0; k < step; ++k) {
                            mul_tiles(cb_d, cb_mask, j + k, j + k, k);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t k = 0; k < step; ++k) {
                            pack_tile(k, cb_acc);
                        }
                        tile_regs_release();
                        j += step;
                    }
                }
                cb_pop_front(cb_d, n);
                cb_pop_front(cb_mask, n);
            } else {
                // Exact 24-bit fp32 CH2 SFPU path (for float32 dout).
                cb_wait_front(cb_h, n);
                cb_wait_front(cb_d, n);
                cb_reserve_back(cb_out, n);
                uint32_t j = 0;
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
                    mul_binary_tile(2, 0, 0);
                    mul_binary_tile(3, 1, 1);

                    if (r > 0) {
                        reconfig_data_format_srca(cb_acc);
                        copy_tile_to_dst_init_short(cb_acc);
                        copy_tile(cb_acc, k0 + j, 2);
                        copy_tile(cb_acc, k0 + j + 1, 3);
                        add_binary_tile_init();
                        add_binary_tile(0, 2, 2);
                        add_binary_tile(1, 3, 3);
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
        }

        cb_push_back(cb_acc, Wt);
        if (r > 0) {
            cb_pop_front(cb_acc, Wt);
        }
    }

    if (num_rows > 0) {
        // Stage cb_acc (UnpackToDestFp32) into cb_tmp (Default unpack) for per-core REDUCE_COL.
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

    // Exact 24-bit IEEE-754 fp32 cross-core reduction (UnpackToDestFp32 on cb_red).
    if constexpr (IN_KERNEL_RED) {
        if (core < N_RED_CORES) {
            cb_wait_front(cb_red, ROUNDS * N_RED_TILES);
            reconfig_data_format_srca(cb_red);
            pack_reconfig_data_format(cb_red_out);
            for (uint32_t slot = 0; slot < ROUNDS; ++slot) {
                const uint32_t j = core + slot * N_RED_CORES;
                if (j < Wt) {
                    cb_reserve_back(cb_red_out, 1);
                    tile_regs_acquire();
                    copy_tile_to_dst_init_short(cb_red);
                    const uint32_t base = slot * N_RED_TILES;
                    copy_tile(cb_red, base, 0);
                    if constexpr (N_RED_TILES > 1) {
                        add_binary_tile_init();
                        for (uint32_t t = 1; t < N_RED_TILES; ++t) {
                            copy_tile(cb_red, base + t, 1);
                            add_binary_tile(0, 1, 0);
                        }
                    }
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
