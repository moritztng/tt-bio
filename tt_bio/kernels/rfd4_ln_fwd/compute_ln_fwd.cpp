// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass LayerNorm / RMSNorm (+ optional Residual Add + optional stats out)
// forward compute (tt_bio/rfd4/ln_fwd_fused.py):
//   if DO_RES:    z_new = x + res (optionally packed to cb_out_res)
//   if !IS_RMS:   mean = E[z_new], xc = z_new - mean, var = E[xc^2], rstd = rsqrt(var + eps)
//                 out = (xc * rstd) * gamma + beta  (fused in-DEST, zero epilogue L1 spills!)
//   if  IS_RMS:   var = E[z_new^2], rstd = rsqrt(var + eps)
//                 out = (z_new * rstd) * gamma + beta (fused in-DEST!)
//
// Blackhole 12x10 compute architecture:
//   - Systolic matmul row reduction (`matmul_tiles(in, cb_scaler)` where cb_scaler is all 1/p2):
//     ~8x faster than GAPOOL reduce_tile AND fills all 32 columns of mean/rstd directly.
//   - FPU `add_tiles_bcast_rows` with zero-tile broadcasts gamma/beta in ~1 us for BOTH bf16
//     and fp32 without heavy full-HW reconfig.
//   - Exact two-pass fp32 DEST statistics with fused `var + eps -> rsqrt` in one DEST acquire,
//     matching all epilogue CB formats so the inner tile loop executes with ZERO reconfigs!
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t Wt = get_compile_time_arg_val(0);
constexpr uint32_t IS_RMS = get_compile_time_arg_val(1);
constexpr uint32_t DO_RES = get_compile_time_arg_val(2);
constexpr uint32_t WRITE_RES = get_compile_time_arg_val(3);
constexpr uint32_t DO_GAMMA = get_compile_time_arg_val(4);
constexpr uint32_t DO_BETA = get_compile_time_arg_val(5);
constexpr uint32_t WRITE_RSTD = get_compile_time_arg_val(6);
constexpr uint32_t WRITE_MEAN = get_compile_time_arg_val(7);
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(8);      // fp32 bits of p2/K (0 if p2==K)
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(9);      // fp32 bits of eps
constexpr uint32_t EPI_SAME_FMT = get_compile_time_arg_val(10); // 1: cb_tmp/cb_gamma/cb_beta share format

constexpr uint32_t CH4 = (Wt % 4 == 0) ? 4 : ((Wt % 2 == 0) ? 2 : 1);

constexpr uint32_t cb_x = tt::CBIndex::c_0;
constexpr uint32_t cb_res = tt::CBIndex::c_1;
constexpr uint32_t cb_gamma_raw = tt::CBIndex::c_2;
constexpr uint32_t cb_beta_raw = tt::CBIndex::c_3;
constexpr uint32_t cb_scaler = tt::CBIndex::c_4;
constexpr uint32_t cb_xbuf = tt::CBIndex::c_5;
constexpr uint32_t cb_mean = tt::CBIndex::c_6;
constexpr uint32_t cb_xc = tt::CBIndex::c_7;
constexpr uint32_t cb_tmp = tt::CBIndex::c_8;
constexpr uint32_t cb_rstd = tt::CBIndex::c_9;
constexpr uint32_t cb_gamma = tt::CBIndex::c_10;
constexpr uint32_t cb_beta = tt::CBIndex::c_11;
constexpr uint32_t cb_out = tt::CBIndex::c_16;
constexpr uint32_t cb_out_res = tt::CBIndex::c_17;
constexpr uint32_t cb_out_rstd = tt::CBIndex::c_18;
constexpr uint32_t cb_out_mean = tt::CBIndex::c_19;

// Systolic row sum * (1/p2) into DEST[0] (all 32 columns filled identically).
// Note: matmul_tiles(in0, in1) unpacks in1 -> srcA, in0 -> srcB.
ALWI void mm_row_reduce(uint32_t in_cb) {
    reconfig_data_format(cb_scaler, in_cb);
    mm_init_short(in_cb, cb_scaler);
    for (uint32_t i = 0; i < Wt; ++i) {
        matmul_tiles(in_cb, cb_scaler, i, 0, 0);
    }
}

// Broadcast row 0 of a 1D parameter CB into all 32 rows of out_cb using
// `0 + param` (BroadcastType::ROW). Works identically for bf16 and fp32 params.
ALWI void bcast_param_rows(uint32_t raw_cb, uint32_t out_cb) {
    cb_wait_front(raw_cb, Wt);
    cb_reserve_back(out_cb, Wt);
    reconfig_data_format(cb_scaler, raw_cb);
    pack_reconfig_data_format(out_cb);
    add_bcast_rows_init_short(cb_scaler, raw_cb);
    for (uint32_t i = 0; i < Wt; i += CH4) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < CH4; ++k) {
            add_tiles_bcast_rows(cb_scaler, raw_cb, 1, i + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH4; ++k) {
            pack_tile(k, out_cb);
        }
        tile_regs_release();
    }
    cb_push_back(out_cb, Wt);
    cb_pop_front(raw_cb, Wt);
    cb_wait_front(out_cb, Wt);
}

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    if (num_rows == 0) {
        return;
    }

    constexpr uint32_t cb_in = DO_RES ? cb_xbuf : cb_x;
    constexpr uint32_t cb_norm_src = IS_RMS ? cb_in : cb_xc;
    constexpr uint32_t scaler_tiles = (DO_GAMMA || DO_BETA) ? 2 : 1;

    binary_op_init_common(cb_scaler, cb_in, cb_rstd);
    cb_wait_front(cb_scaler, scaler_tiles);

    // Broadcast gamma/beta row 0 -> all 32 rows ONCE at startup (~1 us on FPU).
    if constexpr (DO_GAMMA) {
        bcast_param_rows(cb_gamma_raw, cb_gamma);
    }
    if constexpr (DO_BETA) {
        bcast_param_rows(cb_beta_raw, cb_beta);
    }

    for (uint32_t r = 0; r < num_rows; ++r) {
        // 0. Optional fused residual add: z_new = x + res
        if constexpr (DO_RES) {
            cb_wait_front(cb_x, Wt);
            cb_wait_front(cb_res, Wt);
            reconfig_data_format(cb_x, cb_res);
            add_tiles_init(cb_x, cb_res);
            cb_reserve_back(cb_xbuf, Wt);
            if constexpr (WRITE_RES) {
                cb_reserve_back(cb_out_res, Wt);
                pack_reconfig_data_format(cb_out_res);
            } else {
                pack_reconfig_data_format(cb_xbuf);
            }
            for (uint32_t i = 0; i < Wt; i += CH4) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < CH4; ++k) {
                    add_tiles(cb_x, cb_res, i + k, i + k, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (WRITE_RES) {
                    for (uint32_t k = 0; k < CH4; ++k) {
                        pack_tile(k, cb_out_res);
                        pack_tile(k, cb_xbuf);
                    }
                } else {
                    for (uint32_t k = 0; k < CH4; ++k) {
                        pack_tile(k, cb_xbuf);
                    }
                }
                tile_regs_release();
            }
            cb_pop_front(cb_x, Wt);
            cb_pop_front(cb_res, Wt);
            cb_push_back(cb_xbuf, Wt);
            if constexpr (WRITE_RES) {
                cb_push_back(cb_out_res, Wt);
            }
        }

        // 1. LayerNorm centering (skipped for RMSNorm)
        cb_wait_front(cb_in, Wt);
        if constexpr (!IS_RMS) {
            // 1a. mean = E[z_new] via systolic matmul (fills all 32 columns) -> cb_mean
            pack_reconfig_data_format(cb_mean);
            cb_reserve_back(cb_mean, 1);
            if constexpr (WRITE_MEAN) {
                cb_reserve_back(cb_out_mean, 1);
            }
            tile_regs_acquire();
            mm_row_reduce(cb_in);
            if constexpr (MEAN_FIX != 0) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, MEAN_FIX);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_mean);
            if constexpr (WRITE_MEAN) {
                pack_tile(0, cb_out_mean);
            }
            tile_regs_release();
            cb_push_back(cb_mean, 1);
            if constexpr (WRITE_MEAN) {
                cb_push_back(cb_out_mean, 1);
            }

            // 1b. xc = z_new - mean -> cb_xc
            cb_wait_front(cb_mean, 1);
            reconfig_data_format(cb_in, cb_mean);
            pack_reconfig_data_format(cb_xc);
            sub_tiles_init(cb_in, cb_mean);
            cb_reserve_back(cb_xc, Wt);
            for (uint32_t i = 0; i < Wt; i += CH4) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < CH4; ++k) {
                    sub_tiles(cb_in, cb_mean, i + k, 0, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < CH4; ++k) {
                    pack_tile(k, cb_xc);
                }
                tile_regs_release();
            }
            cb_push_back(cb_xc, Wt);
            cb_pop_front(cb_in, Wt);
            cb_pop_front(cb_mean, 1);
            cb_wait_front(cb_xc, Wt);
        }

        // 2. sq = norm_src^2 -> cb_tmp (full HiFi3/HiFi4 fidelity -> zero srcB bias in variance/rstd)
        reconfig_data_format(cb_norm_src, cb_norm_src);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_norm_src, cb_norm_src);
        cb_reserve_back(cb_tmp, Wt);
        for (uint32_t i = 0; i < Wt; i += CH4) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < CH4; ++k) {
                mul_tiles(cb_norm_src, cb_norm_src, i + k, i + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < CH4; ++k) {
                pack_tile(k, cb_tmp);
            }
            tile_regs_release();
        }
        cb_push_back(cb_tmp, Wt);

        // 3. rstd = rsqrt(E[sq] + eps) via systolic matmul in ONE DEST acquire (fp32 cb_rstd & cb_out_rstd)
        cb_wait_front(cb_tmp, Wt);
        cb_reserve_back(cb_rstd, 1);
        if constexpr (WRITE_RSTD) {
            cb_reserve_back(cb_out_rstd, 1);
        }
        tile_regs_acquire();
        mm_row_reduce(cb_tmp);
        binop_with_scalar_tile_init();
        if constexpr (MEAN_FIX != 0) {
            mul_unary_tile(0, MEAN_FIX);
        }
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_rstd);
        pack_tile(0, cb_rstd);
        if constexpr (WRITE_RSTD) {
            pack_tile(0, cb_out_rstd);
        }
        tile_regs_release();
        cb_push_back(cb_rstd, 1);
        if constexpr (WRITE_RSTD) {
            cb_push_back(cb_out_rstd, 1);
        }
        cb_pop_front(cb_tmp, Wt);

        // 4. Affine epilogue with streaming CH4-tile cb_out push so writer overlaps compute.
        //    When DO_GAMMA=1, split Stage 4a (norm_src * fp32 rstd -> cb_tmp, 1 init/row) from
        //    Stage 4b (cb_tmp * gamma [+ beta] -> cb_out): keeps exact fp32 rstd AND eliminates
        //    ELWMUL dest-reuse init stalls inside the chunk loop!
        cb_wait_front(cb_rstd, 1);
        if constexpr (DO_GAMMA) {
            // 4a. cb_tmp = norm_src * rstd (fp32 rstd, single init per row)
            reconfig_data_format(cb_norm_src, cb_rstd);
            pack_reconfig_data_format(cb_tmp);
            mul_tiles_init(cb_norm_src, cb_rstd);
            cb_reserve_back(cb_tmp, Wt);
            for (uint32_t i = 0; i < Wt; i += CH4) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < CH4; ++k) {
                    mul_tiles(cb_norm_src, cb_rstd, i + k, 0, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < CH4; ++k) {
                    pack_tile(k, cb_tmp);
                }
                tile_regs_release();
            }
            cb_push_back(cb_tmp, Wt);
            cb_pop_front(cb_norm_src, Wt);
            cb_pop_front(cb_rstd, 1);

            // 4b. cb_out = cb_tmp * gamma (+ beta), streaming CH4 tiles at a time
            cb_wait_front(cb_tmp, Wt);
            reconfig_data_format(cb_tmp, cb_gamma);
            pack_reconfig_data_format(cb_out);
            if constexpr (DO_BETA) {
                for (uint32_t i = 0; i < Wt; i += CH4) {
                    cb_reserve_back(cb_out, CH4);
                    tile_regs_acquire();
                    if constexpr (!EPI_SAME_FMT) {
                        if (i > 0) {
                            reconfig_data_format(cb_tmp, cb_gamma);
                        }
                    }
                    mul_tiles_init(cb_tmp, cb_gamma);
                    for (uint32_t k = 0; k < CH4; ++k) {
                        mul_tiles(cb_tmp, cb_gamma, i + k, i + k, k);
                    }
                    if constexpr (!EPI_SAME_FMT) {
                        reconfig_data_format_srcb(cb_beta);
                    }
                    binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                        cb_beta);
                    for (uint32_t k = 0; k < CH4; ++k) {
                        binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                            cb_beta, i + k, k);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < CH4; ++k) {
                        pack_tile(k, cb_out);
                    }
                    tile_regs_release();
                    cb_push_back(cb_out, CH4);
                }
            } else {
                // Pure scale (e.g. RMSNorm with weight): ONE mul_tiles_init per row!
                mul_tiles_init(cb_tmp, cb_gamma);
                for (uint32_t i = 0; i < Wt; i += CH4) {
                    cb_reserve_back(cb_out, CH4);
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < CH4; ++k) {
                        mul_tiles(cb_tmp, cb_gamma, i + k, i + k, k);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < CH4; ++k) {
                        pack_tile(k, cb_out);
                    }
                    tile_regs_release();
                    cb_push_back(cb_out, CH4);
                }
            }
            cb_pop_front(cb_tmp, Wt);
        } else {
            // No gamma: norm_src * rstd (+ optional beta) -> cb_out, streaming CH4 tiles
            reconfig_data_format(cb_norm_src, cb_rstd);
            pack_reconfig_data_format(cb_out);
            if constexpr (!DO_BETA) {
                mul_tiles_init(cb_norm_src, cb_rstd);
            }
            for (uint32_t i = 0; i < Wt; i += CH4) {
                cb_reserve_back(cb_out, CH4);
                tile_regs_acquire();
                if constexpr (DO_BETA) {
                    if (i > 0) {
                        reconfig_data_format(cb_norm_src, cb_rstd);
                    }
                    mul_tiles_init(cb_norm_src, cb_rstd);
                }
                for (uint32_t k = 0; k < CH4; ++k) {
                    mul_tiles(cb_norm_src, cb_rstd, i + k, 0, k);
                }
                if constexpr (DO_BETA) {
                    reconfig_data_format_srcb(cb_beta);
                    binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                        cb_beta);
                    for (uint32_t k = 0; k < CH4; ++k) {
                        binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                            cb_beta, i + k, k);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < CH4; ++k) {
                    pack_tile(k, cb_out);
                }
                tile_regs_release();
                cb_push_back(cb_out, CH4);
            }
            cb_pop_front(cb_norm_src, Wt);
            cb_pop_front(cb_rstd, 1);
        }
    }
}
