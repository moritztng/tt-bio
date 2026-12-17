// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// trimul tail T2 z-gate (Blackhole): z += (LN_out(x) @ Wp) * sigmoid(LN_in(z) @ Wg)
// Eliminates the 67 MB g_out DRAM tensor completely (T1 skips g_out, T2 reads z once and computes
// both LN_in(z)->g and LN_out(x)->p in one kernel).
//
// Fast LN (v2):
//   - Row means via matmul_block(u, cb_scaler[1/K], ct=1, rt=Mb) -> mean replicated across all 32 cols!
//   - Sum of squares across Kt tiles accumulated directly in fp32 DST via ELWMUL -> packs only Mb tiles
//     (4x less L1 traffic), then E[u^2] = 1-step matmul_block(cb_tmp, cb_scaler) (only Mb tile-muls!).
//   - Because mean and rstd are replicated across all 32 columns, centering (u - mean) and scaling
//     (u * rstd) use plain BroadcastType::NONE eltwise ops (no BroadcastType::COL overhead!).
//   - Bias (bg/bp) is copied into DST before GEMM (all bf16, zero reconfig_data_format in row loops).
//   - Packer sigmoid runs nostall on g rows while Math starts the next row's g GEMM and LN_out(x) FPU.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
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
constexpr auto LN_RFID = MathFidelity::HiFi2;  // exact for bf16/bfp8 * (1/128 = 2^-7)
#endif
#ifdef T2Z_LN_VFID
constexpr auto LN_VFID = static_cast<MathFidelity>(T2Z_LN_VFID);
#else
constexpr auto LN_VFID = MathFidelity::HiFi3;  // tf32 10-bit mantissa * 2^-7 on 4 tiles
#endif
#ifdef T2Z_LN_QFID
constexpr auto LN_QFID = static_cast<MathFidelity>(T2Z_LN_QFID);
#else
constexpr auto LN_QFID = MathFidelity::HiFi3;  // exact for bf16 * bf16 (7-bit mantissa)
#endif
#ifdef T2Z_LN_CFID
constexpr auto LN_CFID = static_cast<MathFidelity>(T2Z_LN_CFID);
#else
constexpr auto LN_CFID = MathFidelity::HiFi2;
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
#ifdef T2Z_EPI_FID
constexpr auto EPI_FID = static_cast<MathFidelity>(T2Z_EPI_FID);
#else
constexpr auto EPI_FID = MathFidelity::HiFi2;
#endif
#ifndef T2Z_SEP_P
#define T2Z_SEP_P 1
#endif

constexpr uint32_t cb_x = tt::CBIndex::c_0;       // x_out rows, bfp8/bf16, 2 * Mb * Kt
constexpr uint32_t cb_w = tt::CBIndex::c_1;       // Wp (0..15) then Wg (16..31), bf16, resident
constexpr uint32_t cb_out = tt::CBIndex::c_2;     // z + update, bf16, 2 * Mb * Nt
constexpr uint32_t cb_ln = tt::CBIndex::c_3;      // scaled input for GEMM (bf16, Mb * Kt)
constexpr uint32_t cb_bias = tt::CBIndex::c_4;    // bp (0..3) then bg (4..7), bf16, resident
constexpr uint32_t cb_sg = tt::CBIndex::c_5;      // sigmoid(g), bf16, Mb * Nt
constexpr uint32_t cb_p = tt::CBIndex::c_6;       // p = LN_out(x) @ Wp, bf16, Mb * Nt (T2Z_SEP_P)
constexpr uint32_t cb_z = tt::CBIndex::c_7;       // z rows from DRAM, bf16, 2 * Mb * Nt
constexpr uint32_t cb_scaler = tt::CBIndex::c_10; // all-1/K tile, bf16, 1 tile
constexpr uint32_t cb_eps = tt::CBIndex::c_11;    // eps, fp32, 1 tile
constexpr uint32_t cb_mean = tt::CBIndex::c_12;   // fp32, Mb tiles (replicated across all 32 cols)
constexpr uint32_t cb_var = tt::CBIndex::c_13;    // fp32, Mb tiles (replicated across all 32 cols)
constexpr uint32_t cb_rstd = tt::CBIndex::c_14;   // fp32/bf16, Mb tiles (replicated across all 32 cols)
constexpr uint32_t cb_xc = tt::CBIndex::c_16;     // bf16, Mb * Kt tiles (FOLD == 0 scratch for u - mean)
constexpr uint32_t cb_tmp = tt::CBIndex::c_17;    // fp32, Mb tiles (sum_k u_k^2)

template <MathFidelity FID>
ALWI void mul_math_init_none(uint32_t a, uint32_t b) {
    MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, BroadcastType::NONE, FID>(a, b)));
}

template <MathFidelity FID>
ALWI void mul_none(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t d) {
    MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, FID, EltwiseBinaryReuseDestType::NONE>(
        a, b, d, false)));
    UNPACK((llk_unpack_AB<BroadcastType::NONE>(a, b, ia, ib)));
}

template <MathFidelity FID>
ALWI void dest_mul_none_init(uint32_t icb) {
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false, false, icb)));
    MATH((llk_math_eltwise_binary_init<ELWMUL, BroadcastType::NONE, FID, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
}

template <MathFidelity FID>
ALWI void dest_mul_none(uint32_t icb, uint32_t itile, uint32_t idst) {
    UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(icb, itile)));
    MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, FID, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
        idst, true)));
}

// Compute row_mean of Mb * KT_IN tiles at front of cb_in via matmul_block against all-(1/K) cb_scaler.
// Output cb_out[0..Mb-1] holds row_mean replicated across ALL 32 columns!
template <MathFidelity FID, uint32_t KT_IN>
ALWI void block_row_mean_mm(uint32_t cb_in, uint32_t cb_out) {
    mm_fid::block_init_short<FID>(cb_in, cb_scaler, 1, Mb, KT_IN);
    reconfig_data_format(cb_scaler, cb_in);
    pack_reconfig_data_format(cb_out);
    cb_reserve_back(cb_out, Mb);
    tile_regs_acquire();
    for (uint32_t k = 0; k < KT_IN; ++k) {
        mm_fid::block<FID>(cb_in, cb_scaler, k, 0, 0, 1, Mb, KT_IN);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < Mb; ++j) pack_tile(j, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, Mb);
}

// Compute sum_k u[mi, k]^2 directly in fp32 DST -> Mb tiles in cb_tmp, then E[u^2] -> Mb tiles in cb_var.
ALWI void block_row_sq_mean(uint32_t cb_in, uint32_t cb_out) {
    reconfig_data_format(cb_in, cb_in);
    pack_reconfig_data_format(cb_tmp);
    mul_tiles_init(cb_in, cb_in);
    mul_math_init_none<LN_QFID>(cb_in, cb_in);
    cb_reserve_back(cb_tmp, Mb);
    tile_regs_acquire();
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        const uint32_t base = mi * Kt;
        for (uint32_t k = 0; k < Kt; ++k) mul_none<LN_QFID>(cb_in, cb_in, base + k, base + k, mi);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t mi = 0; mi < Mb; ++mi) pack_tile(mi, cb_tmp);
    tile_regs_release();
    cb_push_back(cb_tmp, Mb);

    cb_wait_front(cb_tmp, Mb);
    block_row_mean_mm<LN_VFID, 1>(cb_tmp, cb_out);
    cb_pop_front(cb_tmp, Mb);
}

// FPU-only phases of LN (no SFPU touched!):
//   FOLD == 1: produces cb_mean (Mb fp32) and cb_var (Mb fp32).
//   FOLD == 0: produces cb_xc (Mb*Kt bf16 = u - mean) and cb_var (Mb fp32 = E[xc^2]).
ALWI void ln_fpu_phases(uint32_t cb_in) {
    constexpr uint32_t MK = Mb * Kt;
    block_row_mean_mm<LN_RFID, Kt>(cb_in, cb_mean);
    if constexpr (FOLD) {
        block_row_sq_mean(cb_in, cb_var);
    } else {
        cb_wait_front(cb_mean, Mb);
        reconfig_data_format(cb_in, cb_mean);
        pack_reconfig_data_format(cb_xc);
        sub_tiles_init(cb_in, cb_mean);
        cb_reserve_back(cb_xc, MK);
        for (uint32_t mi = 0; mi < Mb; ++mi) {
            const uint32_t base = mi * Kt;
            tile_regs_acquire();
            for (uint32_t j = 0; j < Kt; ++j) sub_tiles(cb_in, cb_mean, base + j, mi, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < Kt; ++j) pack_tile(j, cb_xc);
            tile_regs_release();
        }
        cb_push_back(cb_xc, MK);
        cb_pop_front(cb_mean, Mb);

        cb_wait_front(cb_xc, MK);
        block_row_sq_mean(cb_xc, cb_var);
    }
}

// SFPU + scale phase of LN: produces cb_ln (Mb*Kt bf16 = u_src * rstd).
ALWI void ln_finish_and_scale(uint32_t cb_in) {
    constexpr uint32_t MK = Mb * Kt;
    cb_wait_front(cb_var, Mb);
    pack_reconfig_data_format(cb_rstd);
    cb_reserve_back(cb_rstd, Mb);
    if constexpr (FOLD) {
        cb_wait_front(cb_mean, Mb);
        reconfig_data_format(cb_mean, cb_mean);
        mul_tiles_init(cb_mean, cb_mean);
        tile_regs_acquire();
        for (uint32_t j = 0; j < Mb; ++j) mul_tiles(cb_mean, cb_mean, j, j, j);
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

    // Scale cb_src * cb_rstd -> cb_ln (plain BroadcastType::NONE since rstd is in every column!).
    const uint32_t cb_src = FOLD ? cb_in : cb_xc;
    cb_wait_front(cb_rstd, Mb);
    reconfig_data_format(cb_src, cb_rstd);
    pack_reconfig_data_format(cb_ln);
    mul_tiles_init(cb_src, cb_rstd);
    mul_math_init_none<LN_CFID>(cb_src, cb_rstd);
    cb_reserve_back(cb_ln, MK);
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        const uint32_t base = mi * Kt;
        tile_regs_acquire();
        for (uint32_t j = 0; j < Kt; ++j) mul_none<LN_CFID>(cb_src, cb_rstd, base + j, mi, j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < Kt; ++j) pack_tile(j, cb_ln);
        tile_regs_release();
    }
    cb_push_back(cb_ln, MK);
    cb_pop_front(cb_rstd, Mb);
    if constexpr (!FOLD) cb_pop_front(cb_xc, MK);
}

void kernel_main() {
    const uint32_t nblocks = get_arg_val<uint32_t>(0);
    constexpr uint32_t MK = Mb * Kt;
    constexpr uint32_t MN = Mb * Nt;

    mm_init(cb_ln, cb_w, cb_out);
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));
    cb_wait_front(cb_w, 2 * Kt * Nt);
    cb_wait_front(cb_bias, 2 * Nt);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t b = 0; b < nblocks; ++b) {
        // 1. LN_in(z) -> cb_ln (bf16, scaled by rstd_z). z stays in cb_z for the final residual add.
        cb_wait_front(cb_z, MN);
        if constexpr (!(ABL & 1)) {
            ln_fpu_phases(cb_z);
            ln_finish_and_scale(cb_z);
        } else {
            cb_reserve_back(cb_ln, MK);
            cb_push_back(cb_ln, MK);
        }

        // 2. g = sigmoid(bg + cb_ln @ Wg) -> packer runs sigmoid nostall -> cb_sg.
        // All operands (cb_bias, cb_ln, cb_w) are bf16 -> ONE reconfig_data_format before loop!
        cb_wait_front(cb_ln, MK);
        cb_reserve_back(cb_sg, MN);
        if constexpr (!(ABL & 2)) {
            reconfig_data_format(cb_w, cb_ln);
            pack_reconfig_data_format(cb_sg);
            for (uint32_t mi = 0; mi < Mb; ++mi) {
                tile_regs_acquire();
                copy_tile_to_dst_init_short(cb_bias);
                for (uint32_t j = 0; j < Nt; ++j) copy_tile(cb_bias, Nt + j, j);
                mm_fid::block_init_short<G_MM_FID>(cb_ln, cb_w, Nt, 1, Kt);
                uint32_t i0 = mi * Kt;
                uint32_t i1 = Kt * Nt;
                for (uint32_t k = 0; k < Kt; ++k) {
                    mm_fid::block<G_MM_FID>(cb_ln, cb_w, i0, i1, 0, Nt, 1, Kt);
                    i0++;
                    i1 += Nt;
                }
                tile_regs_commit();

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
                for (uint32_t j = 0; j < Nt; ++j) pack_tile(j, cb_sg);
                tile_regs_release();
            }
        }
        cb_push_back(cb_sg, MN);
        cb_pop_front(cb_ln, MK);

        // 3. LN_out(x): FPU phases overlap 100% with packer's sigmoid on g row Mb-1!
        // Half-sync DST forces PACK to finish g row Mb-1 before ln_fpu_phases's 2nd acquire -> SFPU free!
        cb_wait_front(cb_x, MK);
        if constexpr (!(ABL & 4)) {
            ln_fpu_phases(cb_x);
            cb_wait_front(cb_sg, MN);
            ln_finish_and_scale(cb_x);
        } else {
            cb_wait_front(cb_sg, MN);
            cb_reserve_back(cb_ln, MK);
            cb_push_back(cb_ln, MK);
        }

        // 4. out = z + (bp + cb_ln @ Wp) * cb_sg -> cb_out. All bf16 -> ZERO reconfigs inside loop!
        cb_wait_front(cb_ln, MK);
        if constexpr (!(ABL & 8)) {
#if T2Z_SEP_P
            cb_reserve_back(cb_p, MN);
            reconfig_data_format(cb_w, cb_ln);
            pack_reconfig_data_format(cb_p);
            for (uint32_t mi = 0; mi < Mb; ++mi) {
                tile_regs_acquire();
                copy_tile_to_dst_init_short(cb_bias);
                for (uint32_t j = 0; j < Nt; ++j) copy_tile(cb_bias, j, j);
                mm_fid::block_init_short<P_MM_FID>(cb_ln, cb_w, Nt, 1, Kt);
                uint32_t i0 = mi * Kt;
                uint32_t i1 = 0;
                for (uint32_t k = 0; k < Kt; ++k) {
                    mm_fid::block<P_MM_FID>(cb_ln, cb_w, i0, i1, 0, Nt, 1, Kt);
                    i0++;
                    i1 += Nt;
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < Nt; ++j) pack_tile(j, cb_p);
                tile_regs_release();
            }
            cb_push_back(cb_p, MN);
            cb_wait_front(cb_p, MN);

            cb_reserve_back(cb_out, MN);
            reconfig_data_format(cb_p, cb_sg);
            pack_reconfig_data_format(cb_out);
            for (uint32_t mi = 0; mi < Mb; ++mi) {
                const uint32_t base = mi * Nt;
                tile_regs_acquire();
                mul_tiles_init(cb_p, cb_sg);
                mul_math_init_none<EPI_FID>(cb_p, cb_sg);
                for (uint32_t j = 0; j < Nt; ++j) mul_none<EPI_FID>(cb_p, cb_sg, base + j, base + j, j);
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_z);
                for (uint32_t j = 0; j < Nt; ++j)
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                        cb_z, base + j, j);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < Nt; ++j) pack_tile(j, cb_out);
                tile_regs_release();
            }
            cb_push_back(cb_out, MN);
            cb_pop_front(cb_p, MN);
#else
            cb_reserve_back(cb_out, MN);
            reconfig_data_format(cb_w, cb_ln);
            pack_reconfig_data_format(cb_out);
            for (uint32_t mi = 0; mi < Mb; ++mi) {
                const uint32_t base = mi * Nt;
                tile_regs_acquire();
                copy_tile_to_dst_init_short(cb_bias);
                for (uint32_t j = 0; j < Nt; ++j) copy_tile(cb_bias, j, j);
                mm_fid::block_init_short<P_MM_FID>(cb_ln, cb_w, Nt, 1, Kt);
                uint32_t i0 = mi * Kt;
                uint32_t i1 = 0;
                for (uint32_t k = 0; k < Kt; ++k) {
                    mm_fid::block<P_MM_FID>(cb_ln, cb_w, i0, i1, 0, Nt, 1, Kt);
                    i0++;
                    i1 += Nt;
                }
                dest_mul_none_init<EPI_FID>(cb_sg);
                for (uint32_t j = 0; j < Nt; ++j) dest_mul_none<EPI_FID>(cb_sg, base + j, j);
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_z);
                for (uint32_t j = 0; j < Nt; ++j)
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                        cb_z, base + j, j);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < Nt; ++j) pack_tile(j, cb_out);
                tile_regs_release();
            }
            cb_push_back(cb_out, MN);
#endif
        } else {
            cb_reserve_back(cb_out, MN);
            cb_push_back(cb_out, MN);
        }
        cb_pop_front(cb_ln, MK);
        cb_pop_front(cb_sg, MN);
        cb_pop_front(cb_x, MK);
        cb_pop_front(cb_z, MN);
    }
}
