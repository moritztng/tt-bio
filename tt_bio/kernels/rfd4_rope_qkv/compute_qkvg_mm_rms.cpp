// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Weight-pinned Q/K/V/G fused projection + QK-RMSNorm compute.
// Computes y = x @ W_role + b_role directly from pinned L1 weight chunk cb_w [Kt, Kt]
// using hardware matmul_block over M_BLK rows at a time to reuse resident W across rows.
// Roles 0 (Q) and 1 (K) apply pure-FPU RMSNorm + gamma; roles 2 (V) and 3 (G) stream
// y directly to cb_out in OUT_CHUNK batches.
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t DO_RMS = get_compile_time_arg_val(1);
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(2);  // fp32 bits of p2/C, or 0 if power-of-2
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(3);  // fp32 bits of eps
constexpr uint32_t OUT_CHUNK = get_compile_time_arg_val(4);
constexpr uint32_t NB = get_compile_time_arg_val(5);        // output cols per DST pass
constexpr uint32_t M_BLK = get_compile_time_arg_val(6);     // output rows per matmul_block pass

constexpr uint32_t cb_x = 0, cb_w = 1, cb_b = 2, cb_gamma = 3, cb_scaler = 4;
constexpr uint32_t cb_mm = 7, cb_sq = 8, cb_rstd = 9, cb_raw = 10, cb_out = 16;

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    if (num_rows == 0) {
        return;
    }

    constexpr uint32_t CH4 = (Kt % 4 == 0) ? 4 : ((Kt % 2 == 0) ? 2 : 1);
    const bool do_qk_rms = (DO_RMS != 0) && (role < 2);

    mm_block_init(cb_x, cb_w, cb_mm, false, NB, M_BLK, Kt);
    cb_wait_front(cb_w, Kt * Kt);
    cb_wait_front(cb_b, Kt);
    if (do_qk_rms) {
        cb_wait_front(cb_gamma, Kt);
        cb_wait_front(cb_scaler, 1);
    }

    for (uint32_t r = 0; r < num_rows; r += M_BLK) {
        const uint32_t mb = (r + M_BLK <= num_rows) ? M_BLK : (num_rows - r);
        cb_wait_front(cb_x, mb * Kt);

        // 1. x[mb, Kt] @ W_role[Kt, Kt] -> cb_mm[mb, Kt] via outer-product matmul_block.
        reconfig_data_format(cb_w, cb_x);
        mm_block_init_short(cb_x, cb_w, false, NB, mb, Kt);
        pack_reconfig_data_format(cb_mm);
        cb_reserve_back(cb_mm, mb * Kt);
        for (uint32_t n0 = 0; n0 < Kt; n0 += NB) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_block(cb_x, cb_w, k, k * Kt + n0, 0, false, NB, mb, Kt);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t m = 0; m < mb; ++m) {
                const uint32_t row_off = m * Kt + n0;
                for (uint32_t j = 0; j < NB; ++j) {
                    pack_tile<true>(m * NB + j, cb_mm, row_off + j);
                }
            }
            tile_regs_release();
        }
        cb_push_back(cb_mm, mb * Kt);
        cb_pop_front(cb_x, mb * Kt);
        cb_wait_front(cb_mm, mb * Kt);

        if (!do_qk_rms) {
            // V and G: y = cb_mm + b_role -> cb_out in OUT_CHUNK batches across all mb rows.
            reconfig_data_format(cb_b, cb_mm);
            add_bcast_rows_init_short(cb_mm, cb_b);
            pack_reconfig_data_format(cb_out);
            for (uint32_t m = 0; m < mb; ++m) {
                const uint32_t mm_base = m * Kt;
                for (uint32_t i = 0; i < Kt; i += OUT_CHUNK) {
                    cb_reserve_back(cb_out, OUT_CHUNK);
                    for (uint32_t j = 0; j < OUT_CHUNK; j += CH4) {
                        tile_regs_acquire();
                        for (uint32_t t = 0; t < CH4; ++t) {
                            add_tiles_bcast_rows(cb_mm, cb_b, mm_base + i + j + t, i + j + t, t);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t t = 0; t < CH4; ++t) {
                            pack_tile(t, cb_out);
                        }
                        tile_regs_release();
                    }
                    cb_push_back(cb_out, OUT_CHUNK);
                }
            }
            cb_pop_front(cb_mm, mb * Kt);
            continue;
        }

        // Q and K: process each row in the M_BLK tile group through bias + RMSNorm + gamma.
        for (uint32_t m = 0; m < mb; ++m) {
            const uint32_t mm_base = m * Kt;
            // Add bias -> cb_raw.
            reconfig_data_format(cb_b, cb_mm);
            add_bcast_rows_init_short(cb_mm, cb_b);
            pack_reconfig_data_format(cb_raw);
            cb_reserve_back(cb_raw, Kt);
            for (uint32_t i = 0; i < Kt; i += CH4) {
                tile_regs_acquire();
                for (uint32_t t = 0; t < CH4; ++t) {
                    add_tiles_bcast_rows(cb_mm, cb_b, mm_base + i + t, i + t, t);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < CH4; ++t) {
                    pack_tile(t, cb_raw);
                }
                tile_regs_release();
            }
            cb_push_back(cb_raw, Kt);
            cb_wait_front(cb_raw, Kt);

            // 2. RMSNorm: raw^2 -> cb_sq.
            reconfig_data_format(cb_raw, cb_raw);
            mul_tiles_init(cb_raw, cb_raw);
            pack_reconfig_data_format(cb_sq);
            cb_reserve_back(cb_sq, Kt);
            for (uint32_t k = 0; k < Kt; k += CH4) {
                tile_regs_acquire();
                for (uint32_t t = 0; t < CH4; ++t) {
                    mul_tiles(cb_raw, cb_raw, k + t, k + t, t);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < CH4; ++t) {
                    pack_tile(t, cb_sq);
                }
                tile_regs_release();
            }
            cb_push_back(cb_sq, Kt);
            cb_wait_front(cb_sq, Kt);

            // Systolic matmul_tiles(cb_sq, cb_scaler) -> rstd in all 32 cols.
            cb_reserve_back(cb_rstd, 1);
            reconfig_data_format(cb_scaler, cb_sq);
            mm_init_short(cb_sq, cb_scaler);
            tile_regs_acquire();
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_tiles(cb_sq, cb_scaler, k, 0, 0);
            }
            binop_with_scalar_tile_init();
            if constexpr (MEAN_FIX != 0) mul_unary_tile(0, MEAN_FIX);
            add_unary_tile(0, EPS_BITS);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_rstd);
            pack_tile(0, cb_rstd);
            tile_regs_release();
            cb_push_back(cb_rstd, 1);
            cb_pop_front(cb_sq, Kt);
            cb_wait_front(cb_rstd, 1);

            // raw * rstd -> cb_sq.
            reconfig_data_format(cb_raw, cb_rstd);
            mul_tiles_init(cb_raw, cb_rstd);
            pack_reconfig_data_format(cb_sq);
            cb_reserve_back(cb_sq, Kt);
            for (uint32_t k = 0; k < Kt; k += CH4) {
                tile_regs_acquire();
                for (uint32_t t = 0; t < CH4; ++t) {
                    mul_tiles(cb_raw, cb_rstd, k + t, 0, t);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < CH4; ++t) {
                    pack_tile(t, cb_sq);
                }
                tile_regs_release();
            }
            cb_push_back(cb_sq, Kt);
            cb_pop_front(cb_raw, Kt);
            cb_pop_front(cb_rstd, 1);
            cb_wait_front(cb_sq, Kt);

            // norm * gamma -> cb_out (streamed OUT_CHUNK tiles at a time).
            reconfig_data_format(cb_sq, cb_gamma);
            mul_bcast_rows_init_short(cb_sq, cb_gamma);
            pack_reconfig_data_format(cb_out);
            for (uint32_t i = 0; i < Kt; i += OUT_CHUNK) {
                cb_reserve_back(cb_out, OUT_CHUNK);
                for (uint32_t j = 0; j < OUT_CHUNK; j += CH4) {
                    tile_regs_acquire();
                    for (uint32_t t = 0; t < CH4; ++t) {
                        mul_tiles_bcast_rows(cb_sq, cb_gamma, i + j + t, i + j + t, t);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t t = 0; t < CH4; ++t) {
                        pack_tile(t, cb_out);
                    }
                    tile_regs_release();
                }
                cb_push_back(cb_out, OUT_CHUNK);
            }
            cb_pop_front(cb_sq, Kt);
        }
        cb_pop_front(cb_mm, mb * Kt);
    }
}
