// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// trimul tail T2 z-gate (Blackhole, v4): z += (LN_out(x) @ Wp) * sigmoid(LN_in(z) @ Wg)
// Eliminates the 67 MB g_out DRAM tensor completely (T1 skips g_out and optionally writes 1-2 MB
// ROW_MAJOR fp32 z row-stats; T2 reads z once and computes g and p in one kernel).
//
// T2Z_EXT_RSTD:
//   0: self-contained (T2 computes LN_in(z) itself)
//   1: T1 provides rstd_z in c_18 (col 0, fp32) -> skips LN_in(z) completely, uses FOLD=1 centered Wg
//   2: T1 provides mean_z (c_20) and rstd_z (c_18) -> skips LN_in(z) stats, exact FOLD=0 centered z
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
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
constexpr uint32_t FOLD = get_compile_time_arg_val(4);     // 0: centered xc, 1: centered W (no sub mean)
constexpr uint32_t ABL = get_compile_time_arg_val(5);      // bench only: 1=no LNz, 2=no gMM, 4=no LNx, 8=no pMM, 16=no sig

static_assert(Kt == 4 && Nt == 4, "trimul_t2_zgate is specialized for Kt == Nt == 4 (c_z = 128)");
static_assert(Mb == 2 || Mb == 4, "trimul_t2_zgate supports Mb in {2, 4}");

#ifndef T2Z_EXT_RSTD
#define T2Z_EXT_RSTD 0
#endif
#ifdef T2Z_LN_RFID
constexpr auto LN_RFID = static_cast<MathFidelity>(T2Z_LN_RFID);
#else
constexpr auto LN_RFID = MathFidelity::HiFi2;  // exact for bf16/bfp8 * (1/128 = 2^-7)
#endif
#ifdef T2Z_LN_VFID
constexpr auto LN_VFID = static_cast<MathFidelity>(T2Z_LN_VFID);
#else
constexpr auto LN_VFID = MathFidelity::HiFi2;  // exact for fp32 * (1/128 = 2^-7, SrcB_lo == 0)
#endif
#ifdef T2Z_LN_QFID
constexpr auto LN_QFID = static_cast<MathFidelity>(T2Z_LN_QFID);
#else
constexpr auto LN_QFID = MathFidelity::HiFi3;  // exact for bf16 * bf16
#endif
#ifdef T2Z_LN_CFID
constexpr auto LN_CFID = static_cast<MathFidelity>(T2Z_LN_CFID);
#else
constexpr auto LN_CFID = MathFidelity::HiFi3;  // exact for fp32 rstd * bf16/bfp8
#endif
#ifdef T2Z_G_MM_FID
constexpr auto G_MM_FID = static_cast<MathFidelity>(T2Z_G_MM_FID);
#else
constexpr auto G_MM_FID = MathFidelity::HiFi3;  // exact for bf16 * bf16 (rel64 diff 0.000009 vs HiFi4)
#endif
#ifdef T2Z_P_MM_FID
constexpr auto P_MM_FID = static_cast<MathFidelity>(T2Z_P_MM_FID);
#else
constexpr auto P_MM_FID = MathFidelity::HiFi3;
#endif
#ifdef T2Z_EPI_FID
constexpr auto EPI_FID = static_cast<MathFidelity>(T2Z_EPI_FID);
#else
constexpr auto EPI_FID = MathFidelity::HiFi3;
#endif

constexpr uint32_t cb_x = tt::CBIndex::c_0;       // x_out rows, bfp8/bf16, 2 * Mb * Kt
constexpr uint32_t cb_w = tt::CBIndex::c_1;       // Wp (0..15) then Wg (16..31), bf16, resident
constexpr uint32_t cb_out = tt::CBIndex::c_2;     // z + update, bf16, 2 * Mb * Nt
constexpr uint32_t cb_lnz = tt::CBIndex::c_3;     // scaled z for g GEMM, bf16, Mb * Kt
constexpr uint32_t cb_bias = tt::CBIndex::c_4;    // bp (0..3) then bg (4..7), bf16, resident
constexpr uint32_t cb_sg = tt::CBIndex::c_5;      // streaming sigmoid(g), bf16, 2 * Nt
constexpr uint32_t cb_lnx = tt::CBIndex::c_6;     // scaled x for p GEMM, bf16, Mb * Kt
constexpr uint32_t cb_z = tt::CBIndex::c_7;       // z rows from DRAM, bf16, 2 * Mb * Nt
constexpr uint32_t cb_scaler = tt::CBIndex::c_10; // all-1/K tile, bf16, 1 tile
constexpr uint32_t cb_eps = tt::CBIndex::c_11;    // eps, fp32, 1 tile
constexpr uint32_t cb_mean = tt::CBIndex::c_12;   // fp32, Mb tiles
constexpr uint32_t cb_var = tt::CBIndex::c_13;    // fp32, Mb tiles
constexpr uint32_t cb_rstd = tt::CBIndex::c_14;   // fp32, Mb tiles
constexpr uint32_t cb_xc = tt::CBIndex::c_16;     // bf16, Mb * Kt tiles (FOLD == 0 scratch)
constexpr uint32_t cb_tmp = tt::CBIndex::c_17;    // fp32, Mb tiles (sum_k u_k^2)
constexpr uint32_t cb_rz = tt::CBIndex::c_18;     // external rstd_z from T1, fp32, 2 * Mb tiles (col 0)
constexpr uint32_t cb_mz = tt::CBIndex::c_20;     // external mean_z from T1, fp32, 2 * Mb tiles (col 0)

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
ALWI void mul_bcast_col_math_init(uint32_t a, uint32_t b) {
    MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, BroadcastType::COL, FID>(a, b)));
}

template <MathFidelity FID>
ALWI void mul_bcast_col(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t d) {
    MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::COL, DST_ACCUM_MODE, FID, EltwiseBinaryReuseDestType::NONE>(
        a, b, d, false)));
    UNPACK((llk_unpack_AB<BroadcastType::COL>(a, b, ia, ib)));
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

ALWI void ln_finish_and_scale(uint32_t cb_in, uint32_t cb_dst) {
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

    const uint32_t cb_src = FOLD ? cb_in : cb_xc;
    cb_wait_front(cb_rstd, Mb);
    reconfig_data_format(cb_rstd, cb_src);
    pack_reconfig_data_format(cb_dst);
    mul_tiles_init(cb_rstd, cb_src);
    mul_math_init_none<LN_CFID>(cb_rstd, cb_src);
    cb_reserve_back(cb_dst, MK);
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        const uint32_t base = mi * Kt;
        tile_regs_acquire();
        for (uint32_t j = 0; j < Kt; ++j) mul_none<LN_CFID>(cb_rstd, cb_src, mi, base + j, j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < Kt; ++j) pack_tile(j, cb_dst);
        tile_regs_release();
    }
    cb_push_back(cb_dst, MK);
    cb_pop_front(cb_rstd, Mb);
    if constexpr (!FOLD) cb_pop_front(cb_xc, MK);
}

ALWI void launch_g_row(uint32_t mi, bool do_sig_init) {
    cb_reserve_back(cb_sg, Nt);
    if constexpr (!(ABL & 2)) {
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_bias);
        for (uint32_t j = 0; j < Nt; ++j) copy_tile(cb_bias, Nt + j, j);
        mm_fid::block_init_short<G_MM_FID>(cb_lnz, cb_w, Nt, 1, Kt);
        uint32_t i0 = mi * Kt;
        uint32_t i1 = Kt * Nt;
        for (uint32_t k = 0; k < Kt; ++k) {
            mm_fid::block<G_MM_FID>(cb_lnz, cb_w, i0, i1, 0, Nt, 1, Kt);
            i0++;
            i1 += Nt;
        }
        tile_regs_commit();

        PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
                         semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
        if constexpr (!(ABL & 16)) {
            if constexpr (SIGPOLY == 3) {
                if (do_sig_init) sigmoid_lut2_init_pack();
                sigmoid_lut2_tiles_pack_nostall<Nt>(0);
            } else {
                if (do_sig_init) sigmoid_poly_pack_init<SIGPOLY>();
                sigmoid_poly_tiles_pack_nostall<SIGPOLY, Nt, false>(0);
            }
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        for (uint32_t j = 0; j < Nt; ++j) pack_tile(j, cb_sg);
        tile_regs_release();
    }
    cb_push_back(cb_sg, Nt);
}

ALWI void run_p_row(uint32_t mi) {
    cb_wait_front(cb_sg, Nt);
    cb_reserve_back(cb_out, Nt);
    if constexpr (!(ABL & 8)) {
        const uint32_t zbase = mi * Nt;
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_bias);
        for (uint32_t j = 0; j < Nt; ++j) copy_tile(cb_bias, j, j);
        mm_fid::block_init_short<P_MM_FID>(cb_lnx, cb_w, Nt, 1, Kt);
        uint32_t i0 = mi * Kt;
        uint32_t i1 = 0;
        for (uint32_t k = 0; k < Kt; ++k) {
            mm_fid::block<P_MM_FID>(cb_lnx, cb_w, i0, i1, 0, Nt, 1, Kt);
            i0++;
            i1 += Nt;
        }
        dest_mul_none_init<EPI_FID>(cb_sg);
        for (uint32_t j = 0; j < Nt; ++j) dest_mul_none<EPI_FID>(cb_sg, j, j);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_z);
        for (uint32_t j = 0; j < Nt; ++j)
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                cb_z, zbase + j, j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < Nt; ++j) pack_tile(j, cb_out);
        tile_regs_release();
    }
    cb_push_back(cb_out, Nt);
    cb_pop_front(cb_sg, Nt);
}

void kernel_main() {
    const uint32_t nblocks = get_arg_val<uint32_t>(0);
    constexpr uint32_t MK = Mb * Kt;
    constexpr uint32_t MN = Mb * Nt;

    mm_init(cb_lnz, cb_w, cb_out);
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));
    cb_wait_front(cb_w, 2 * Kt * Nt);
    cb_wait_front(cb_bias, 2 * Nt);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t b = 0; b < nblocks; ++b) {
        // 1. Scale (and optionally center) z -> cb_lnz (bf16, Mb * Kt).
        cb_wait_front(cb_z, MN);
#if T2Z_EXT_RSTD == 1
        cb_wait_front(cb_rz, Mb);
        if constexpr (!(ABL & 1)) {
            reconfig_data_format(cb_z, cb_rz);
            pack_reconfig_data_format(cb_lnz);
            mul_bcast_cols_init_short(cb_z, cb_rz);
            mul_bcast_col_math_init<LN_CFID>(cb_z, cb_rz);
            cb_reserve_back(cb_lnz, MK);
            for (uint32_t mi = 0; mi < Mb; ++mi) {
                const uint32_t base = mi * Kt;
                tile_regs_acquire();
                for (uint32_t j = 0; j < Kt; ++j) mul_bcast_col<LN_CFID>(cb_z, cb_rz, base + j, mi, j);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < Kt; ++j) pack_tile(j, cb_lnz);
                tile_regs_release();
            }
            cb_push_back(cb_lnz, MK);
        } else {
            cb_reserve_back(cb_lnz, MK);
            cb_push_back(cb_lnz, MK);
        }
        cb_pop_front(cb_rz, Mb);
#elif T2Z_EXT_RSTD == 2
        cb_wait_front(cb_mz, Mb);
        cb_wait_front(cb_rz, Mb);
        if constexpr (!(ABL & 1)) {
            reconfig_data_format(cb_z, cb_mz);
            pack_reconfig_data_format(cb_lnz);
            cb_reserve_back(cb_lnz, MK);
            for (uint32_t mi = 0; mi < Mb; ++mi) {
                const uint32_t base = mi * Kt;
                tile_regs_acquire();
                sub_bcast_cols_init_short(cb_z, cb_mz);
                for (uint32_t j = 0; j < Kt; ++j) sub_tiles_bcast_cols(cb_z, cb_mz, base + j, mi, j);
                dest_mul_bcast_col_init<LN_CFID>(cb_rz);
                for (uint32_t j = 0; j < Kt; ++j) dest_mul_bcast_col<LN_CFID>(cb_rz, mi, j);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < Kt; ++j) pack_tile(j, cb_lnz);
                tile_regs_release();
            }
            cb_push_back(cb_lnz, MK);
        } else {
            cb_reserve_back(cb_lnz, MK);
            cb_push_back(cb_lnz, MK);
        }
        cb_pop_front(cb_mz, Mb);
        cb_pop_front(cb_rz, Mb);
#else
        if constexpr (!(ABL & 1)) {
            ln_fpu_phases(cb_z);
            ln_finish_and_scale(cb_z, cb_lnz);
        } else {
            cb_reserve_back(cb_lnz, MK);
            cb_push_back(cb_lnz, MK);
        }
#endif
        cb_wait_front(cb_lnz, MK);

        // 2. Launch g row 0 -> packer sigmoid overlaps 100% with LN_out(x) FPU phases!
        reconfig_data_format(cb_w, cb_lnz);
        pack_reconfig_data_format(cb_sg);
        launch_g_row(0, true);

        // 3. LN_out(x) -> cb_lnx (bf16, Mb * Kt).
        cb_wait_front(cb_x, MK);
        if constexpr (!(ABL & 4)) {
            ln_fpu_phases(cb_x);
            ln_finish_and_scale(cb_x, cb_lnx);
        } else {
            cb_reserve_back(cb_lnx, MK);
            cb_push_back(cb_lnx, MK);
        }
        cb_wait_front(cb_lnx, MK);

        // 4. Interleaved g(mi+1) + p(mi): all operands bf16 -> single reconfig before loop!
        reconfig_data_format(cb_w, cb_lnz);
        pack_reconfig_data_format(cb_out);
        for (uint32_t mi = 0; mi < Mb - 1; ++mi) {
            launch_g_row(mi + 1, mi == 0);
            run_p_row(mi);
        }
        run_p_row(Mb - 1);

        cb_pop_front(cb_lnz, MK);
        cb_pop_front(cb_lnx, MK);
        cb_pop_front(cb_x, MK);
        cb_pop_front(cb_z, MN);
    }
}
