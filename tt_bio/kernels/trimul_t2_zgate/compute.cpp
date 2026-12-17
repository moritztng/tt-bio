// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// trimul tail T2 z-gate (Blackhole): z += (LN_out(x) @ Wp) * sigmoid(LN_in(z) @ Wg)
// Eliminates the 67 MB g_out DRAM tensor completely (T1 skips g_out, T2 reads z once and computes
// both LN_in(z)->g and LN_out(x)->p in one kernel).
//
// Host folds gamma/beta into Wp, Wg, bp, bg:
//   FOLD == 0 (centered, zero cancellation):
//     Wp_g = diag(out_gamma) @ Wp,  bp = out_beta @ Wp
//     Wg_g = diag(in_gamma)  @ Wg,  bg = in_beta  @ Wg
//     LN computes (u - mean) and rstd = rsqrt(var + eps); GEMM runs rstd * ((u - mean) @ W_g) + bias in DST.
//   FOLD == 1 (one-pass variance + centered weights):
//     Wp_c = (I - 11^T/K) diag(out_gamma) @ Wp,  bp = out_beta @ Wp
//     Wg_c = (I - 11^T/K) diag(in_gamma)  @ Wg,  bg = in_beta  @ Wg
//     LN computes rstd = rsqrt(E[u^2] - mean^2 + eps); GEMM runs rstd * (u @ W_c) + bias in DST.
//
// Packer sigmoid overlaps 100% with the next row's g GEMM and LN_out(x)'s FPU phases; cb_wait_front(cb_sg)
// serializes packer sigmoid cleanly before LN_out(x)'s rsqrt_tile_init().
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#define T2_PSIG 1
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#include "../trimul_gin_moved/sigmoid_lut2.hpp"
#if defined(TRISC_PACK)
#include "llk_math_eltwise_unary_sfpu_silu.h"
#endif
#include "../common/mm_fid.hpp"

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t Nt = get_compile_time_arg_val(1);
constexpr uint32_t Mb = get_compile_time_arg_val(2);
constexpr uint32_t SIGPOLY = get_compile_time_arg_val(3);  // 1: deg-8, 2: deg-6, 3: lut2
constexpr uint32_t FOLD = get_compile_time_arg_val(4);     // 0: two-pass centered xc, 1: one-pass E[u^2]-mean^2
constexpr uint32_t ABL = get_compile_time_arg_val(5);      // bench only: 1=no LNz, 2=no gMM, 4=no LNx, 8=no pMM, 16=no sig

static_assert(Kt == 4 && Nt == 4, "trimul_t2_zgate is specialized for Kt == Nt == 4 (c_z = 128)");
static_assert(Mb == 2 || Mb == 4, "trimul_t2_zgate supports Mb in {2, 4}");

#ifdef T2Z_LN_RFID
constexpr auto LN_RFID = static_cast<MathFidelity>(T2Z_LN_RFID);
#else
constexpr auto LN_RFID = MathFidelity::HiFi2;  // exact for 1/128 = 2^-7
#endif
#ifdef T2Z_LN_QFID
constexpr auto LN_QFID = static_cast<MathFidelity>(T2Z_LN_QFID);
#else
constexpr auto LN_QFID = MathFidelity::HiFi4;
#endif
#ifdef T2Z_LN_CFID
constexpr auto LN_CFID = static_cast<MathFidelity>(T2Z_LN_CFID);
#else
constexpr auto LN_CFID = MathFidelity::HiFi4;
#endif
#ifdef T2Z_G_MM_FID
constexpr auto G_MM_FID = static_cast<MathFidelity>(T2Z_G_MM_FID);
#else
constexpr auto G_MM_FID = MathFidelity::HiFi4;
#endif
#ifdef T2Z_P_MM_FID
constexpr auto P_MM_FID = static_cast<MathFidelity>(T2Z_P_MM_FID);
#else
constexpr auto P_MM_FID = MathFidelity::HiFi4;
#endif
#ifndef T2Z_XC_BF16
#define T2Z_XC_BF16 0
#endif

constexpr uint32_t cb_x = tt::CBIndex::c_0;       // x_out rows, bfp8/bf16, 2 * Mb * Kt
constexpr uint32_t cb_w = tt::CBIndex::c_1;       // Wp (0..15) then Wg (16..31), bf16, resident
constexpr uint32_t cb_out = tt::CBIndex::c_2;     // z + update, bf16, 2 * Mb * Nt
constexpr uint32_t cb_ln = tt::CBIndex::c_3;      // centered xc for GEMM, bf16, Mb * Kt (FOLD == 0)
constexpr uint32_t cb_bias = tt::CBIndex::c_4;    // bp (0..3) then bg (4..7), bf16, resident
constexpr uint32_t cb_sg = tt::CBIndex::c_5;      // sigmoid(g), bf16, Mb * Nt
constexpr uint32_t cb_z = tt::CBIndex::c_7;       // z rows from DRAM, bf16, 2 * Mb * Nt
constexpr uint32_t cb_scaler = tt::CBIndex::c_10; // 1/K scaler, bf16, 1 tile
constexpr uint32_t cb_eps = tt::CBIndex::c_11;    // eps, fp32, 1 tile
constexpr uint32_t cb_mean = tt::CBIndex::c_12;   // fp32, Mb tiles
constexpr uint32_t cb_var = tt::CBIndex::c_13;    // fp32, Mb tiles
constexpr uint32_t cb_rstd = tt::CBIndex::c_14;   // fp32, Mb tiles
constexpr uint32_t cb_xc = tt::CBIndex::c_16;     // fp32, Mb * Kt tiles (FOLD == 0 && !T2Z_XC_BF16)
constexpr uint32_t cb_tmp = tt::CBIndex::c_17;    // fp32, Mb * Kt tiles

template <MathFidelity FID>
ALWI void mul_math_init_none(uint32_t a, uint32_t b) {
    MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, BroadcastType::NONE, FID>(a, b)));
}

template <MathFidelity FID>
ALWI void mul_none(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t d) {
    MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, FID, EltwiseBinaryReuseDestType::NONE>(
        a, b, d, true)));
    UNPACK((llk_unpack_AB<BroadcastType::NONE>(a, b, ia, ib)));
}

template <MathFidelity FID>
ALWI void dest_mul_bcast_col_init(uint32_t icb) {
    UNPACK((llk_unpack_A_init<BroadcastType::COL, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false, false, icb)));
    MATH((llk_math_eltwise_binary_init<ELWMUL, BroadcastType::COL, FID, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false)));
}

template <MathFidelity FID>
ALWI void dest_mul_bcast_col(uint32_t icb, uint32_t itile, uint32_t idst) {
    UNPACK((llk_unpack_A<BroadcastType::COL, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, itile)));
    MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::COL, DST_ACCUM_MODE, FID, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
        idst, true)));
}

// Compute row_mean of Mb * Kt tiles at front of cb_in -> Mb tiles in cb_out.
ALWI void block_row_mean(uint32_t cb_in, uint32_t cb_out) {
    reconfig_data_format(cb_in, cb_scaler);
    pack_reconfig_data_format(cb_out);
    cb_reserve_back(cb_out, Mb);
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(cb_in, cb_scaler, cb_out);
    MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
    tile_regs_acquire();
    for (uint32_t j = 0; j < Mb; ++j) {
        const uint32_t base = j * Kt;
        for (uint32_t i = 0; i < Kt; ++i) {
            MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(cb_in, cb_scaler, j)));
            UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(cb_in, cb_scaler, base + i, 0)));
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < Mb; ++j) pack_tile(j, cb_out);
    tile_regs_release();
    reduce_uninit<true>();
    cb_push_back(cb_out, Mb);
}

// FPU-only phases of LN (no SFPU touched!):
//   FOLD == 0: produces cb_ln (bf16 xc, Mb*Kt) and cb_var (fp32 var, Mb).
//   FOLD == 1: produces cb_mean (fp32 mean, Mb) and cb_var (fp32 E[u^2], Mb).
// Does NOT pop cb_in (z is still needed for the final residual add).
ALWI void ln_fpu_phases(uint32_t cb_in) {
    constexpr uint32_t MK = Mb * Kt;
    // Phase 1: row means (1 DST acquire for Mb <= 4 rows).
    block_row_mean(cb_in, cb_mean);

    if constexpr (FOLD) {
        // One-pass: tmp = u^2, var = E[u^2]. Keeps cb_mean alive for rstd_finish.
        reconfig_data_format(cb_in, cb_in);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_in, cb_in);
        mul_math_init_none<LN_QFID>(cb_in, cb_in);
        cb_reserve_back(cb_tmp, MK);
        for (uint32_t mi = 0; mi < Mb; ++mi) {
            const uint32_t base = mi * Kt;
            tile_regs_acquire();
            for (uint32_t j = 0; j < Kt; ++j) mul_none<LN_QFID>(cb_in, cb_in, base + j, base + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < Kt; ++j) pack_tile(j, cb_tmp);
            tile_regs_release();
        }
        cb_push_back(cb_tmp, MK);
        cb_wait_front(cb_tmp, MK);
        block_row_mean(cb_tmp, cb_var);
        cb_pop_front(cb_tmp, MK);
    } else {
        // Two-pass centered: xc = u - mean -> cb_ln (bf16) [and cb_xc (fp32) when !T2Z_XC_BF16].
        cb_wait_front(cb_mean, Mb);
        reconfig_data_format(cb_in, cb_mean);
        sub_bcast_cols_init_short(cb_in, cb_mean);
        cb_reserve_back(cb_ln, MK);
#if T2Z_XC_BF16
        pack_reconfig_data_format(cb_ln);
        for (uint32_t mi = 0; mi < Mb; ++mi) {
            const uint32_t base = mi * Kt;
            tile_regs_acquire();
            for (uint32_t j = 0; j < Kt; ++j) sub_tiles_bcast_cols(cb_in, cb_mean, base + j, mi, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < Kt; ++j) pack_tile(j, cb_ln);
            tile_regs_release();
        }
        cb_push_back(cb_ln, MK);
        cb_pop_front(cb_mean, Mb);

        // Square cb_ln (bf16) -> cb_tmp (fp32).
        cb_wait_front(cb_ln, MK);
        reconfig_data_format(cb_ln, cb_ln);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_ln, cb_ln);
        mul_math_init_none<LN_QFID>(cb_ln, cb_ln);
        cb_reserve_back(cb_tmp, MK);
        for (uint32_t mi = 0; mi < Mb; ++mi) {
            const uint32_t base = mi * Kt;
            tile_regs_acquire();
            for (uint32_t j = 0; j < Kt; ++j) mul_none<LN_QFID>(cb_ln, cb_ln, base + j, base + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < Kt; ++j) pack_tile(j, cb_tmp);
            tile_regs_release();
        }
        cb_push_back(cb_tmp, MK);
        cb_wait_front(cb_tmp, MK);
        block_row_mean(cb_tmp, cb_var);
        cb_pop_front(cb_tmp, MK);
#else
        cb_reserve_back(cb_xc, MK);
        for (uint32_t mi = 0; mi < Mb; ++mi) {
            const uint32_t base = mi * Kt;
            tile_regs_acquire();
            for (uint32_t j = 0; j < Kt; ++j) sub_tiles_bcast_cols(cb_in, cb_mean, base + j, mi, j);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_ln);
            for (uint32_t j = 0; j < Kt; ++j) pack_tile(j, cb_ln);
            pack_reconfig_data_format(cb_xc);
            for (uint32_t j = 0; j < Kt; ++j) pack_tile(j, cb_xc);
            tile_regs_release();
        }
        cb_push_back(cb_ln, MK);
        cb_push_back(cb_xc, MK);
        cb_pop_front(cb_mean, Mb);

        // Square cb_xc (fp32) -> cb_tmp (fp32).
        cb_wait_front(cb_xc, MK);
        reconfig_data_format(cb_xc, cb_xc);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_xc, cb_xc);
        mul_math_init_none<LN_QFID>(cb_xc, cb_xc);
        cb_reserve_back(cb_tmp, MK);
        for (uint32_t mi = 0; mi < Mb; ++mi) {
            const uint32_t base = mi * Kt;
            tile_regs_acquire();
            for (uint32_t j = 0; j < Kt; ++j) mul_none<LN_QFID>(cb_xc, cb_xc, base + j, base + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < Kt; ++j) pack_tile(j, cb_tmp);
            tile_regs_release();
        }
        cb_push_back(cb_tmp, MK);
        cb_pop_front(cb_xc, MK);

        cb_wait_front(cb_tmp, MK);
        block_row_mean(cb_tmp, cb_var);
        cb_pop_front(cb_tmp, MK);
#endif
    }
}

// SFPU phase of LN: produces cb_rstd (Mb fp32 tiles) and pops cb_var (and cb_mean if FOLD).
ALWI void ln_rstd_finish() {
    cb_wait_front(cb_var, Mb);
    pack_reconfig_data_format(cb_rstd);
    cb_reserve_back(cb_rstd, Mb);
    if constexpr (FOLD) {
        cb_wait_front(cb_mean, Mb);
        reconfig_data_format(cb_mean, cb_mean);
        tile_regs_acquire();
        mul_tiles_init(cb_mean, cb_mean);
        for (uint32_t j = 0; j < Mb; ++j) mul_tiles(cb_mean, cb_mean, j, j, j);
        reconfig_data_format(cb_var, cb_var);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWSUB, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_var);
        for (uint32_t j = 0; j < Mb; ++j)
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWSUB, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_var, j, j);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_eps);
        for (uint32_t j = 0; j < Mb; ++j)
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_eps, 0, j);
        rsqrt_tile_init();
        for (uint32_t j = 0; j < Mb; ++j) rsqrt_tile(j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < Mb; ++j) pack_tile(j, cb_rstd);
        tile_regs_release();
        cb_pop_front(cb_mean, Mb);
    } else {
        reconfig_data_format(cb_var, cb_eps);
        add_tiles_init(cb_var, cb_eps);
        tile_regs_acquire();
        for (uint32_t j = 0; j < Mb; ++j) add_tiles(cb_var, cb_eps, j, 0, j);
        rsqrt_tile_init();
        for (uint32_t j = 0; j < Mb; ++j) rsqrt_tile(j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < Mb; ++j) pack_tile(j, cb_rstd);
        tile_regs_release();
    }
    cb_push_back(cb_rstd, Mb);
    cb_pop_front(cb_var, Mb);
}

void kernel_main() {
    const uint32_t nblocks = get_arg_val<uint32_t>(0);
    constexpr uint32_t MK = Mb * Kt;
    constexpr uint32_t MN = Mb * Nt;

    mm_init(cb_z, cb_w, cb_out);
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));
    cb_wait_front(cb_w, 2 * Kt * Nt);
    cb_wait_front(cb_bias, 2 * Nt);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t b = 0; b < nblocks; ++b) {
        // 1. LN_in(z) -> cb_rstd (and cb_ln if FOLD == 0). z stays in cb_z for the final residual add.
        cb_wait_front(cb_z, MN);
        if constexpr (!(ABL & 1)) {
            ln_fpu_phases(cb_z);
            ln_rstd_finish();
        } else {
            if constexpr (!FOLD) { cb_reserve_back(cb_ln, MK); cb_push_back(cb_ln, MK); }
            cb_reserve_back(cb_rstd, Mb);
            cb_push_back(cb_rstd, Mb);
        }

        // 2. g = sigmoid(rstd_z * (z_a @ Wg) + bg) directly in DST -> packer runs sigmoid nostall -> cb_sg.
        constexpr uint32_t cb_ga = FOLD ? cb_z : cb_ln;
        if constexpr (!FOLD) cb_wait_front(cb_ln, MK);
        cb_wait_front(cb_rstd, Mb);
        cb_reserve_back(cb_sg, MN);
        if constexpr (!(ABL & 2)) {
            for (uint32_t mi = 0; mi < Mb; ++mi) {
                mm_fid::block_init_short<G_MM_FID>(cb_ga, cb_w, Nt, 1, Kt);
                reconfig_data_format(cb_w, cb_ga);
                tile_regs_acquire();
                uint32_t i0 = mi * Kt;
                uint32_t i1 = Kt * Nt;  // Wg sits after Wp in cb_w
                for (uint32_t k = 0; k < Kt; ++k) {
                    mm_fid::block<G_MM_FID>(cb_ga, cb_w, i0, i1, 0, Nt, 1, Kt);
                    i0++;
                    i1 += Nt;
                }
                reconfig_data_format(cb_rstd, cb_rstd);
                dest_mul_bcast_col_init<LN_CFID>(cb_rstd);
                for (uint32_t j = 0; j < Nt; ++j) dest_mul_bcast_col<LN_CFID>(cb_rstd, mi, j);
                reconfig_data_format(cb_rstd, cb_bias);
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_bias);
                for (uint32_t j = 0; j < Nt; ++j)
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                        cb_bias, Nt + j, j);
                tile_regs_commit();

                // Packer runs sigmoid on DST 0..3 while Math starts the next row's GEMM (or LN_out FPU phases!).
                PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
                                 semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
                PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                if constexpr (!(ABL & 16)) {
                    if constexpr (SIGPOLY == 3) {
                        if (mi == 0) sigmoid_lut2_init_pack();
                        sigmoid_lut2_tiles_pack_nostall<Nt>(0);
                    } else {
                        if (mi == 0) sigmoid_poly_pack_init<SIGPOLY>();
                        sigmoid_poly_tiles_pack_nostall<SIGPOLY, Nt, false>(0);
                    }
                }
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                pack_reconfig_data_format(cb_sg);
                for (uint32_t j = 0; j < Nt; ++j) pack_tile(j, cb_sg);
                tile_regs_release();
            }
        }
        cb_push_back(cb_sg, MN);
        if constexpr (!FOLD) cb_pop_front(cb_ln, MK);
        cb_pop_front(cb_rstd, Mb);

        // 3. LN_out(x): FPU phases run completely overlapped with packer's sigmoid on g row Mb-1!
        cb_wait_front(cb_x, MK);
        if constexpr (!(ABL & 4)) {
            ln_fpu_phases(cb_x);
            // Guarantee packer finished sigmoid on g row Mb-1 before Math touches SFPU for rsqrt!
            cb_wait_front(cb_sg, MN);
            ln_rstd_finish();
        } else {
            cb_wait_front(cb_sg, MN);
            if constexpr (!FOLD) { cb_reserve_back(cb_ln, MK); cb_push_back(cb_ln, MK); }
            cb_reserve_back(cb_rstd, Mb);
            cb_push_back(cb_rstd, Mb);
        }

        // 4. out = z + (rstd_x * (x_a @ Wp) + bp) * cb_sg, fused completely in DST -> cb_out!
        constexpr uint32_t cb_pa = FOLD ? cb_x : cb_ln;
        if constexpr (!FOLD) cb_wait_front(cb_ln, MK);
        cb_wait_front(cb_rstd, Mb);
        cb_reserve_back(cb_out, MN);
        pack_reconfig_data_format(cb_out);
        if constexpr (!(ABL & 8)) {
            for (uint32_t mi = 0; mi < Mb; ++mi) {
                mm_fid::block_init_short<P_MM_FID>(cb_pa, cb_w, Nt, 1, Kt);
                reconfig_data_format(cb_w, cb_pa);
                tile_regs_acquire();
                uint32_t i0 = mi * Kt;
                uint32_t i1 = 0;  // Wp sits at 0..15 in cb_w
                for (uint32_t k = 0; k < Kt; ++k) {
                    mm_fid::block<P_MM_FID>(cb_pa, cb_w, i0, i1, 0, Nt, 1, Kt);
                    i0++;
                    i1 += Nt;
                }
                reconfig_data_format(cb_rstd, cb_rstd);
                dest_mul_bcast_col_init<LN_CFID>(cb_rstd);
                for (uint32_t j = 0; j < Nt; ++j) dest_mul_bcast_col<LN_CFID>(cb_rstd, mi, j);
                reconfig_data_format(cb_rstd, cb_bias);
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_bias);
                for (uint32_t j = 0; j < Nt; ++j)
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                        cb_bias, j, j);
                reconfig_data_format(cb_sg, cb_rstd);
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                    cb_sg);
                for (uint32_t j = 0; j < Nt; ++j)
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                        cb_sg, mi * Nt + j, j);
                reconfig_data_format(cb_rstd, cb_z);
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_z);
                for (uint32_t j = 0; j < Nt; ++j)
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                        cb_z, mi * Nt + j, j);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < Nt; ++j) pack_tile(j, cb_out);
                tile_regs_release();
            }
        }
        cb_push_back(cb_out, MN);
        if constexpr (!FOLD) cb_pop_front(cb_ln, MK);
        cb_pop_front(cb_rstd, Mb);
        cb_pop_front(cb_sg, MN);
        cb_pop_front(cb_x, MK);
        cb_pop_front(cb_z, MN);
    }
}
