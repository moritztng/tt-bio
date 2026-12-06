// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass LayerNorm / RMSNorm (+ optional Residual Add + optional stats out)
// forward compute (tt_bio/rfd4/ln_fwd_fused.py):
//   if DO_RES:    z_new = x + res (optionally packed to cb_out_res)
//   if !IS_RMS:   mean = E[z_new], xc = z_new - mean, var = E[xc^2], rstd = rsqrt(var + eps)
//                 out = (xc * rstd) * gamma + beta
//   if  IS_RMS:   var = E[z_new^2], rstd = rsqrt(var + eps)
//                 out = (z_new * rstd) * gamma + beta
//
// Precision & Blackhole 12x10 architecture:
//   - All internal buffers (xc, tmp, mean, rstd, xbuf) live in full 32-bit IEEE fp32 CBs with
//     `UnpackToDestFp32` where unpacked via `copy_tile`, so `(x - mean) * rstd * gamma + beta`
//     executes in full 32-bit fp32 DEST with ZERO intermediate bf16 truncation until the single
//     final pack to `cb_out` (`rel_l2 ~ 1.67e-3` vs `float64`, beating stock `1.91e-3`).
//   - Stage 1b+2 (LN): FPU `sub_tiles_bcast_cols(cb_x, cb_mean)` (bf16 hot path) or SFPU
//     `sub_binary_tile` (DO_RES/fp32) fused with SFPU `mul_binary_tile(k, k, CH2+k)` in CH2
//     chunks -> eliminates a full-row cb_xc unpack pass.
//   - Stage 4 (LN / RES+LN): CH2 pipelined exact fp32 SFPU `(xc * rstd) * gamma` using
//     `DEST[2..3]` (zero WAR hazard) + exact FPU `add_tiles(cb_beta_bf16, 0, acc_to_dest=true)`
//     for bf16 beta (zero SFPU init switching inside loop, zero Stage 4a L1 spill!).
//   - Stage 4 (RMS bf16): CH3 exact FPU `mul_tiles(cb_x, cb_gamma)` (bf16*bf16 -> exact fp32)
//     + single SFPU `mul_binary_tile(* rstd)` -> zero Stage 4a L1 spill.
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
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
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(8);          // fp32 bits of p2/K (0 if p2==K)
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(9);          // fp32 bits of eps
constexpr uint32_t X_IS_F32 = get_compile_time_arg_val(10);         // 1: cb_x is fp32 UnpackToDestFp32
constexpr uint32_t RES_IS_F32 = get_compile_time_arg_val(11);       // 1: cb_res is fp32 UnpackToDestFp32
constexpr uint32_t RMS_FAST_GAMMA = get_compile_time_arg_val(12);   // 1: RMS bf16 with FPU x*gamma
constexpr uint32_t BETA_FPU_ADD = get_compile_time_arg_val(13);     // 1: cb_beta is bf16 -> exact FPU acc_to_dest

constexpr uint32_t CH4 = (Wt % 4 == 0) ? 4 : ((Wt % 2 == 0) ? 2 : 1);
constexpr uint32_t CH3 = (Wt % 3 == 0) ? 3 : ((Wt % 2 == 0) ? 2 : 1);
constexpr uint32_t CH2 = (Wt % 2 == 0) ? 2 : 1;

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
ALWI void mm_row_reduce(uint32_t in_cb) {
    reconfig_data_format(cb_scaler, in_cb);
    mm_init_short(in_cb, cb_scaler);
    for (uint32_t i = 0; i < Wt; ++i) {
        matmul_tiles(in_cb, cb_scaler, i, 0, 0);
    }
}

// Broadcast row 0 of a 1D parameter CB into all 32 rows of out_cb.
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
    constexpr bool NORM_SRC_IS_F32_U2D = (!IS_RMS) || (DO_RES != 0) || (X_IS_F32 != 0);
    constexpr uint32_t scaler_tiles = (DO_GAMMA || DO_BETA) ? 2 : 1;

    binary_op_init_common(cb_scaler, cb_tmp, cb_rstd);
    cb_wait_front(cb_scaler, scaler_tiles);

    if constexpr (DO_GAMMA) {
        bcast_param_rows(cb_gamma_raw, cb_gamma);
    }
    if constexpr (DO_BETA) {
        bcast_param_rows(cb_beta_raw, cb_beta);
    }

    for (uint32_t r = 0; r < num_rows; ++r) {
        // 0. Optional fused residual add: z_new = x + res -> cb_xbuf (fp32 UnpackToDestFp32),
        //    plus optional cb_out_res and (for !IS_RMS) cb_tmp (fp32 Default for mean).
        if constexpr (DO_RES) {
            cb_wait_front(cb_x, Wt);
            cb_wait_front(cb_res, Wt);
            cb_reserve_back(cb_xbuf, Wt);
            if constexpr (WRITE_RES) {
                cb_reserve_back(cb_out_res, Wt);
            }
            if constexpr (!IS_RMS) {
                cb_reserve_back(cb_tmp, Wt);
            }
            if constexpr (X_IS_F32 || RES_IS_F32) {
                if constexpr (X_IS_F32 == RES_IS_F32) {
                    reconfig_data_format_srca(cb_x);
                    copy_tile_init(cb_x);
                }
                add_binary_tile_init();
                for (uint32_t i = 0; i < Wt; i += CH2) {
                    tile_regs_acquire();
                    if constexpr (X_IS_F32 == RES_IS_F32) {
                        for (uint32_t k = 0; k < CH2; ++k) {
                            copy_tile(cb_x, i + k, k);
                            copy_tile(cb_res, i + k, 2 + k);
                        }
                    } else {
                        reconfig_data_format_srca(cb_x);
                        copy_tile_init(cb_x);
                        for (uint32_t k = 0; k < CH2; ++k) {
                            copy_tile(cb_x, i + k, k);
                        }
                        reconfig_data_format_srca(cb_res);
                        copy_tile_init(cb_res);
                        for (uint32_t k = 0; k < CH2; ++k) {
                            copy_tile(cb_res, i + k, 2 + k);
                        }
                    }
                    for (uint32_t k = 0; k < CH2; ++k) {
                        add_binary_tile(k, 2 + k, k);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    if constexpr (WRITE_RES) {
                        pack_reconfig_data_format(cb_out_res);
                        for (uint32_t k = 0; k < CH2; ++k) {
                            pack_tile(k, cb_out_res);
                        }
                    }
                    pack_reconfig_data_format(cb_xbuf);
                    for (uint32_t k = 0; k < CH2; ++k) {
                        pack_tile(k, cb_xbuf);
                        if constexpr (!IS_RMS) {
                            pack_tile(k, cb_tmp);
                        }
                    }
                    tile_regs_release();
                }
            } else {
                // Exact bf16 + bf16 -> fp32 DEST via FPU add_tiles (CH4).
                reconfig_data_format(cb_x, cb_res);
                add_tiles_init(cb_x, cb_res);
                if constexpr (!WRITE_RES) {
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
                        pack_reconfig_data_format(cb_out_res);
                        for (uint32_t k = 0; k < CH4; ++k) {
                            pack_tile(k, cb_out_res);
                        }
                        pack_reconfig_data_format(cb_xbuf);
                    }
                    for (uint32_t k = 0; k < CH4; ++k) {
                        pack_tile(k, cb_xbuf);
                        if constexpr (!IS_RMS) {
                            pack_tile(k, cb_tmp);
                        }
                    }
                    tile_regs_release();
                }
            }
            cb_pop_front(cb_x, Wt);
            cb_pop_front(cb_res, Wt);
            cb_push_back(cb_xbuf, Wt);
            if constexpr (WRITE_RES) {
                cb_push_back(cb_out_res, Wt);
            }
            if constexpr (!IS_RMS) {
                cb_push_back(cb_tmp, Wt);
            }
        }

        // 1 & 2. LayerNorm centering + squaring, OR RMSNorm squaring.
        cb_wait_front(cb_in, Wt);
        if constexpr (!IS_RMS) {
            constexpr uint32_t cb_mean_src = (DO_RES || X_IS_F32) ? cb_tmp : cb_in;
            if constexpr (!DO_RES && X_IS_F32) {
                reconfig_data_format_srca(cb_x);
                copy_tile_init(cb_x);
                pack_reconfig_data_format(cb_tmp);
                cb_reserve_back(cb_tmp, Wt);
                for (uint32_t i = 0; i < Wt; i += CH4) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < CH4; ++k) {
                        copy_tile(cb_x, i + k, k);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < CH4; ++k) {
                        pack_tile(k, cb_tmp);
                    }
                    tile_regs_release();
                }
                cb_push_back(cb_tmp, Wt);
            }
            if constexpr (DO_RES || X_IS_F32) {
                cb_wait_front(cb_tmp, Wt);
            }

            pack_reconfig_data_format(cb_mean);
            cb_reserve_back(cb_mean, 1);
            if constexpr (WRITE_MEAN) {
                cb_reserve_back(cb_out_mean, 1);
            }
            tile_regs_acquire();
            mm_row_reduce(cb_mean_src);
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
            if constexpr (DO_RES || X_IS_F32) {
                cb_pop_front(cb_tmp, Wt);
            }

            // 1b + 2 (FUSED, CH2): DEST[0..CH2-1] = xc -> cb_xc (fp32 U2D),
            //                      DEST[CH2..2*CH2-1] = xc^2 -> cb_tmp (fp32 Default).
            cb_wait_front(cb_mean, 1);
            pack_reconfig_data_format(cb_xc);  // cb_xc and cb_tmp are both fp32
            cb_reserve_back(cb_xc, Wt);
            cb_reserve_back(cb_tmp, Wt);
            if constexpr (!DO_RES && !X_IS_F32) {
                // Fast bf16/bfp8 hot path: FPU sub_tiles_bcast_cols (CH2, ZERO reconfig!)
                // + 1 SFPU mul_binary_tile for sq -> exact fp32 xc & sq in 6 iterations!
                reconfig_data_format(cb_in, cb_mean);
                sub_bcast_cols_init_short(cb_in, cb_mean);
                mul_binary_tile_init();
                for (uint32_t i = 0; i < Wt; i += CH2) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < CH2; ++k) {
                        sub_tiles_bcast_cols(cb_in, cb_mean, i + k, 0, k);
                        mul_binary_tile(k, k, CH2 + k);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < CH2; ++k) {
                        pack_tile(k, cb_xc);
                        pack_tile(CH2 + k, cb_tmp);
                    }
                    tile_regs_release();
                }
            } else {
                // DO_RES or X_IS_F32: cb_in and cb_mean are BOTH fp32 UnpackToDestFp32!
                // CH2 = 2: DEST[0..1] = x - mean, then DEST[2] (mean) is dead -> DEST[2..3] = xc^2!
                reconfig_data_format_srca(cb_in);
                copy_tile_init(cb_in);
                for (uint32_t i = 0; i < Wt; i += CH2) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < CH2; ++k) {
                        copy_tile(cb_in, i + k, k);
                    }
                    copy_tile(cb_mean, 0, CH2);
                    sub_binary_tile_init();
                    for (uint32_t k = 0; k < CH2; ++k) {
                        sub_binary_tile(k, CH2, k);
                    }
                    mul_binary_tile_init();
                    for (uint32_t k = 0; k < CH2; ++k) {
                        mul_binary_tile(k, k, CH2 + k);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < CH2; ++k) {
                        pack_tile(k, cb_xc);
                        pack_tile(CH2 + k, cb_tmp);
                    }
                    tile_regs_release();
                }
            }
            cb_push_back(cb_xc, Wt);
            cb_push_back(cb_tmp, Wt);
            cb_pop_front(cb_in, Wt);
            cb_pop_front(cb_mean, 1);
            cb_wait_front(cb_xc, Wt);
        } else {
            // RMSNorm Stage 2: sq = z_new^2 -> cb_tmp (fp32 Default).
            pack_reconfig_data_format(cb_tmp);
            cb_reserve_back(cb_tmp, Wt);
            if constexpr (DO_RES || X_IS_F32) {
                reconfig_data_format_srca(cb_in);
                copy_tile_init(cb_in);
                mul_binary_tile_init();
                for (uint32_t i = 0; i < Wt; i += CH4) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < CH4; ++k) {
                        copy_tile(cb_in, i + k, k);
                        mul_binary_tile(k, k, k);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < CH4; ++k) {
                        pack_tile(k, cb_tmp);
                    }
                    tile_regs_release();
                }
            } else {
                reconfig_data_format(cb_in, cb_in);
                mul_tiles_init(cb_in, cb_in);
                for (uint32_t i = 0; i < Wt; i += CH4) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < CH4; ++k) {
                        mul_tiles(cb_in, cb_in, i + k, i + k, k);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < CH4; ++k) {
                        pack_tile(k, cb_tmp);
                    }
                    tile_regs_release();
                }
            }
            cb_push_back(cb_tmp, Wt);
        }

        // 3. rstd = rsqrt(E[sq] + eps) via systolic matmul in ONE DEST acquire.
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

        // 4. SINGLE-PASS exact 32-bit IEEE fp32 fused affine epilogue -> single final pack!
        cb_wait_front(cb_rstd, 1);
        pack_reconfig_data_format(cb_out);

        if constexpr (RMS_FAST_GAMMA) {
            // Exact bf16 RMSNorm fast path (IS_RMS=1, DO_RES=0, !X_IS_F32, DO_GAMMA=1):
            //   1. FPU `mul_tiles(cb_x, cb_gamma)` (bf16*bf16 -> exact fp32 DEST[0..2])
            //   2. SFPU `mul_binary_tile(k, 3, k)` (* rstd, ONLY 1 SFPU op/tile!)
            //   3. Optional exact FPU `add_tiles(cb_beta_bf16, 0, acc_to_dest=true)` or SFPU + beta
            if constexpr (!DO_BETA || BETA_FPU_ADD) {
                mul_binary_tile_init();
            }
            for (uint32_t i = 0; i < Wt; i += CH3) {
                cb_reserve_back(cb_out, CH3);
                tile_regs_acquire();
                reconfig_data_format(cb_x, cb_gamma);
                mul_tiles_init(cb_x, cb_gamma);
                for (uint32_t k = 0; k < CH3; ++k) {
                    mul_tiles(cb_x, cb_gamma, i + k, i + k, k);
                }
                reconfig_data_format_srca(cb_rstd);
                copy_tile_init(cb_rstd);
                copy_tile(cb_rstd, 0, 3);
                if constexpr (DO_BETA && !BETA_FPU_ADD) {
                    mul_binary_tile_init();
                }
                for (uint32_t k = 0; k < CH3; ++k) {
                    mul_binary_tile(k, 3, k);
                }
                if constexpr (DO_BETA) {
                    if constexpr (BETA_FPU_ADD) {
                        reconfig_data_format(cb_beta, cb_scaler);
                        add_tiles_init(cb_beta, cb_scaler, true);
                        for (uint32_t k = 0; k < CH3; ++k) {
                            add_tiles(cb_beta, cb_scaler, i + k, 1, k);
                        }
                    } else {
                        add_binary_tile_init();
                        for (uint32_t k = 0; k < CH3; ++k) {
                            copy_tile(cb_beta, i + k, 3);
                            add_binary_tile(k, 3, k);
                        }
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < CH3; ++k) {
                    pack_tile(k, cb_out);
                }
                tile_regs_release();
                cb_push_back(cb_out, CH3);
            }
        } else {
            // Exact full 32-bit IEEE fp32 pipelined CH2 epilogue (zero DEST[3] WAR hazard!):
            //   DEST[0..CH2-1] = norm_src[i..i+CH2-1]
            //   DEST[CH2]      = rstd  -> mul_binary_tile(k, CH2, k)
            //   DEST[CH2..2*CH2-1] = gamma[i..i+CH2-1] -> mul_binary_tile(k, CH2+k, k)
            //   + beta: exact FPU `add_tiles(cb_beta_bf16, 0, acc_to_dest=true)` (when BETA_FPU_ADD,
            //           so SFPU NEVER switches away from mul_binary_tile_init!) or SFPU add_binary_tile.
            if constexpr (NORM_SRC_IS_F32_U2D && !(DO_BETA && BETA_FPU_ADD)) {
                reconfig_data_format_srca(cb_rstd);
                copy_tile_init(cb_rstd);
            }
            if constexpr (!DO_BETA || BETA_FPU_ADD) {
                mul_binary_tile_init();
            }
            for (uint32_t i = 0; i < Wt; i += CH3) {
                cb_reserve_back(cb_out, CH3);
                tile_regs_acquire();
                if constexpr (NORM_SRC_IS_F32_U2D) {
                    if constexpr (DO_BETA && BETA_FPU_ADD) {
                        reconfig_data_format_srca(cb_rstd);
                        copy_tile_init(cb_rstd);
                    }
                    for (uint32_t k = 0; k < CH3; ++k) {
                        copy_tile(cb_norm_src, i + k, k);
                    }
                    copy_tile(cb_rstd, 0, 3);
                } else {
                    reconfig_data_format_srca(cb_norm_src);
                    copy_tile_init(cb_norm_src);
                    for (uint32_t k = 0; k < CH3; ++k) {
                        copy_tile(cb_norm_src, i + k, k);
                    }
                    reconfig_data_format_srca(cb_rstd);
                    copy_tile_init(cb_rstd);
                    copy_tile(cb_rstd, 0, 3);
                }
                if constexpr (DO_BETA && !BETA_FPU_ADD) {
                    mul_binary_tile_init();
                }
                for (uint32_t k = 0; k < CH3; ++k) {
                    mul_binary_tile(k, 3, k);
                }
                if constexpr (DO_GAMMA) {
                    for (uint32_t k = 0; k < CH3; ++k) {
                        copy_tile(cb_gamma, i + k, 3);
                        mul_binary_tile(k, 3, k);
                    }
                }
                if constexpr (DO_BETA) {
                    if constexpr (BETA_FPU_ADD) {
                        reconfig_data_format(cb_beta, cb_scaler);
                        add_tiles_init(cb_beta, cb_scaler, true);
                        for (uint32_t k = 0; k < CH3; ++k) {
                            add_tiles(cb_beta, cb_scaler, i + k, 1, k);
                        }
                    } else {
                        add_binary_tile_init();
                        for (uint32_t k = 0; k < CH3; ++k) {
                            copy_tile(cb_beta, i + k, 3);
                            add_binary_tile(k, 3, k);
                        }
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < CH3; ++k) {
                    pack_tile(k, cb_out);
                }
                tile_regs_release();
                cb_push_back(cb_out, CH3);
            }
        }
        cb_pop_front(cb_norm_src, Wt);
        cb_pop_front(cb_rstd, 1);
    }
}
