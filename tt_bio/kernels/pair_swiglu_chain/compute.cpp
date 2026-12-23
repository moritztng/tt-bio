// SPDX-License-Identifier: Apache-2.0
//
// pair_swiglu_chain compute: 4 sequential RMSNorm + SwiGLU + fp32-dest residual stages
// per 32-row tile (bit-exact to 4 separate pair_swiglu_ws calls with WS_RMS + WS_RES_X):
//   Stage 0 (tr2[0]):       c_20 -> c_5
//   Stage 1 (tr2[1]):       c_5  -> c_19
//   Stage 2 (pf[0].z_tr):   c_19 -> c_5 AND c_16 (Z3 written to DRAM)
//   Stage 3 (pf[1].z_tr):   c_5  -> c_16 (Z4 written to DRAM)
//
// Compile-time args:
//   0: KT (4)
//   1: CT (4)
//   2..5: NH0, NH1, NH2, NH3
//   6: SILU_POLY (2 or 3)
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW

#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#if defined(TRISC_PACK)
#include "llk_math_eltwise_unary_sfpu_silu.h"
#endif

#include "../trimul_gin_moved/sigmoid_poly.hpp"
#ifndef GATE_FID
#define GATE_FID MathFidelity::HiFi4
#endif
#ifndef MM_THROTTLE
#define MM_THROTTLE 0
#endif
#include "../common/ln_prologue.hpp"

#if defined(CHAIN_FAST_RSQRT)
#include "api/compute/eltwise_unary/rsqrt.h"
#if defined(TRISC_MATH)
namespace psc_sfpu {
template <uint32_t EPS_U32>
ALWI void init_rstd_fast() {
    union { uint32_t u; float f; } eb{EPS_U32};
    sfpi::vConstIntPrgm0 = 0x5f0b3892;
    sfpi::vConstFloatPrgm1 = 1.89099014875f;
    sfpi::vConstFloatPrgm2 = eb.f;
}
ALWI void rstd_fast_rows() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::vFloat lo = 0.0f;
        sfpi::vec_min_max(lo, v);
        v = v + sfpi::vConstFloatPrgm2;
        sfpi::vInt i = sfpi::reinterpret<sfpi::vInt>(sfpi::reinterpret<sfpi::vUInt>(v) >> 1);
        sfpi::vFloat y = sfpi::reinterpret<sfpi::vFloat>(sfpi::vConstIntPrgm0 - i);
        sfpi::vFloat c = v * y;
        sfpi::vFloat ny = -y;
        y = y * (sfpi::vConstFloatPrgm1 + ny * c);
        sfpi::vFloat xy = v * y;
        ny = -y;
        sfpi::vFloat err = sfpi::vConst1 + ny * xy;
        sfpi::vFloat half_y = sfpi::addexp(y, -1);
        sfpi::dst_reg[0] = err * half_y + y;
        sfpi::dst_reg++;
    }
}
}  // namespace psc_sfpu
#endif
template <uint32_t EPS_U32>
ALWI void rstd_fast_vec_c(uint32_t idst) {
    rsqrt_tile_init();
    MATH((psc_sfpu::init_rstd_fast<EPS_U32>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { psc_sfpu::rstd_fast_rows(); },
        idst, (int)VectorMode::C)));
}
#endif

#if defined(TRISC_PACK) && defined(WS_PACK_SILU) && defined(WS_SILU_LUT2) && defined(CHAIN_W1_HALF)
// Software-pipelined 4-tile fused SFPLUTFP32 SiLU on TRISC_PACK with W1 pre-scaled by 0.5.
ALWI void _silu_lut2_4tiles_half_pack_nostall_() {
    ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
#ifndef ARCH_BLACKHOLE
    ckernel::math::set_addr_mod_base();
#endif
    TTI_STALLWAIT(p_stall::STALL_SFPU, ckernel::sfpu::SIG_PACK_STALL);
#pragma GCC unroll 0
    for (int face = 0; face < 16; ++face) {
#ifdef ARCH_BLACKHOLE
#define _PSC_WH_NOP() ((void)0)
#else
#define _PSC_WH_NOP() TTI_SFPNOP
#endif
        TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 0);
        _PSC_WH_NOP();
        TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
        _PSC_WH_NOP();
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

        TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 2);
        TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 0);
        TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
        _PSC_WH_NOP();
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

        TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 4);
        TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 2);
        TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
        _PSC_WH_NOP();
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

        TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 6);
        TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 4);
        TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
        _PSC_WH_NOP();
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

        TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 8);
        TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 6);
        TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
        _PSC_WH_NOP();
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

        TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 10);
        TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 8);
        TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
        _PSC_WH_NOP();
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

        TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 12);
        TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 10);
        TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
        _PSC_WH_NOP();
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

        TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 14);
        TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 12);
        TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
        _PSC_WH_NOP();
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

        _PSC_WH_NOP();
        TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 14);
#undef _PSC_WH_NOP
        ckernel::math::inc_dst_addr<8>();
        ckernel::math::inc_dst_addr<8>();
    }
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
#ifndef ARCH_BLACKHOLE
    ckernel::math::clear_addr_mod_base();
#endif
    ckernel::math::clear_dst_reg_addr();
}
#endif

struct ChainLnCbs {
    static constexpr uint32_t Kt = get_compile_time_arg_val(0);
    static constexpr uint32_t x = 5, gamma = 8, beta = 9, scaler = 10, eps = 11,
                              mean = 12, var = 13, rstd = 14, xc = 17, tmp = 18;
};

constexpr uint32_t CB_X = 0, CB_W12 = 1, CB_W3 = 2, CB_GATE = 3, CB_HID = 4, CB_OUT = 16;
constexpr uint32_t CB_ZA = 5, CB_ZB = 19, CB_IN = 20;
constexpr uint32_t SW = 4;

// RMSNorm row with explicit input CB and gamma tile offset.
// Optional fast paths:
//   CHAIN_FAST_VAR_V2: single-acquire sum(x^2) into 1 tile + LN_MMRED/LN_FUSE_RSTD into rstd.
//   CHAIN_NO_GAMMA:    gamma folded into W12; mul_bcast_cols(cb_in, rstd) packs straight into `out` (CB_X).
//   CHAIN_ALL_BF16:    C::tmp and C::rstd are bf16 (zero reconfig_data_format across the whole kernel).
//   CHAIN_FAST_RSQRT:  VectorMode::C 1-Newton rsqrt fused with +eps (replaces binop_with_scalar + full-tile rsqrt).
template <class C>
ALWI void rms_norm_row_off(uint32_t cb_in, uint32_t out, uint32_t g_off) {
    constexpr uint32_t BLK = (C::Kt >= 4) ? 4 : C::Kt;
    cb_wait_front(cb_in, C::Kt);
#if defined(CHAIN_FAST_VAR_V2)
    // Pass 1: collapse sum_{i=0}^{Kt-1} x_i^2 into 1 tile in C::tmp (saves 3 packs + reads).
#ifndef CHAIN_ALL_BF16
    reconfig_data_format(cb_in, cb_in);
    pack_reconfig_data_format(C::tmp);
#endif
    cb_reserve_back(C::tmp, 1);
    tile_regs_acquire();
    mul_tiles_init(cb_in, cb_in);
    MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, LN_QFID>(cb_in, cb_in, false)));
    ln_prologue::mul<BroadcastType::NONE, LN_QFID>(cb_in, cb_in, 0, 0, 0);
    if constexpr (C::Kt > 1) {
        MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, LN_QFID>(cb_in, cb_in, true)));
        for (uint32_t i = 1; i < C::Kt; ++i) {
            ln_prologue::mul<BroadcastType::NONE, LN_QFID>(cb_in, cb_in, i, i, 0);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, C::tmp);
    tile_regs_release();
    cb_push_back(C::tmp, 1);
#if LN_FUSE_RSTD && LN_MMRED
    // Pass 2: fused mean(x^2) via 1-tile matmul with 1/K scaler + add(eps) + rsqrt -> C::rstd.
#ifndef CHAIN_ALL_BF16
    reconfig_data_format(C::scaler, C::tmp);
    pack_reconfig_data_format(C::rstd);
#endif
    cb_wait_front(C::tmp, 1);
    cb_reserve_back(C::rstd, 1);
    tile_regs_acquire();
    UNPACK((llk_unpack_AB_matmul_init(C::tmp, C::scaler, 0)));
    MATH((llk_math_matmul_init<LN_RFID, MM_THROTTLE>(C::tmp, C::scaler, 0)));
    UNPACK((llk_unpack_AB_matmul(C::tmp, C::scaler, 0, 0)));
    MATH((llk_math_matmul<LN_RFID, MM_THROTTLE>(0)));
#if defined(CHAIN_FAST_RSQRT)
    rstd_fast_vec_c<LN_EPS_BITS>(0);
#else
    binop_with_scalar_tile_init();
    add_unary_tile(0, LN_EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
#endif
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, C::rstd);
    tile_regs_release();
    cb_push_back(C::rstd, 1);
    cb_pop_front(C::tmp, 1);
    cb_wait_front(C::rstd, 1);
#else
    ln_prologue::row_mean_1<C>(C::tmp, C::var);
    ln_prologue::rstd<C>();
#endif
#else
    ln_prologue::stage<C, ln_prologue::MUL, BLK>(cb_in, cb_in, C::tmp);
    ln_prologue::row_mean<C>(C::tmp, C::var, true);
    ln_prologue::rstd<C>();
#endif
#if defined(CHAIN_NO_GAMMA)
#ifndef CHAIN_ALL_BF16
    reconfig_data_format(cb_in, C::rstd);
    pack_reconfig_data_format(out);
#endif
    mul_bcast_cols_init_short(cb_in, C::rstd);
    ln_prologue::mul_math_init<BroadcastType::COL, LN_CFID>(cb_in, C::rstd);
    cb_reserve_back(out, C::Kt);
    for (uint32_t i0 = 0; i0 < C::Kt; i0 += BLK) {
        const uint32_t n = (C::Kt - i0 < BLK) ? (C::Kt - i0) : BLK;
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            ln_prologue::mul<BroadcastType::COL, LN_CFID>(cb_in, C::rstd, i0 + j, 0, j);
        }
        tile_regs_commit();
        tile_regs_wait();
#if defined(CHAIN_ALL_BF16)
        pack_tile_block(0, out, n);
#else
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile<true>(j, out, i0 + j);
        }
#endif
        tile_regs_release();
    }
    cb_push_back(out, C::Kt);
    cb_pop_front(C::rstd, 1);
#else
    ln_prologue::stage<C, ln_prologue::MUL_COL, BLK>(cb_in, C::rstd, C::tmp);
    cb_pop_front(C::rstd, 1);
    cb_wait_front(C::tmp, C::Kt);
    reconfig_data_format(C::tmp, C::gamma);
    pack_reconfig_data_format(out);
    mul_bcast_rows_init_short(C::tmp, C::gamma);
    ln_prologue::mul_math_init<BroadcastType::ROW, LN_GFID>(C::tmp, C::gamma);
    cb_reserve_back(out, C::Kt);
    for (uint32_t i0 = 0; i0 < C::Kt; i0 += BLK) {
        const uint32_t n = (C::Kt - i0 < BLK) ? (C::Kt - i0) : BLK;
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            ln_prologue::mul<BroadcastType::ROW, LN_GFID>(C::tmp, C::gamma, i0 + j, g_off + i0 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile<true>(j, out, i0 + j);
        }
        tile_regs_release();
    }
    cb_push_back(out, C::Kt);
    cb_pop_front(C::tmp, C::Kt);
#endif
}

template <uint32_t KT, uint32_t SILU_POLY>
ALWI void fc1_gate(uint32_t nh, uint32_t w12_off, uint32_t j) {
    mm_block_init_short(CB_X, CB_W12, false, SW, 1, KT);
#ifndef CHAIN_HOIST_RECONFIG
    reconfig_data_format(CB_W12, CB_X);
#endif
    tile_regs_acquire();
    for (uint32_t k = 0; k < KT; ++k) {
        matmul_block(CB_X, CB_W12, k, w12_off + k * 2 * nh + j, 0, false, SW, 1, KT);
    }
    tile_regs_commit();
    cb_reserve_back(CB_GATE, SW);
#ifdef WS_PSILU_NOSTALL
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
        semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
#else
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
#endif
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
#if defined(WS_SILU_LUT2) && defined(WS_PSILU_NOSTALL) && defined(CHAIN_W1_HALF)
    PACK((_silu_lut2_4tiles_half_pack_nostall_()));
#elif defined(WS_SILU_LUT2) && defined(WS_PSILU_NOSTALL) && defined(CHAIN_SILU_BATCH)
    silu_lut2_tiles_pack_nostall<SW>(0);
#else
    for (uint32_t i = 0; i < SW; ++i) {
#ifdef WS_SILU_LUT2
#ifdef WS_PSILU_NOSTALL
        silu_lut2_tile_pack_nostall(i);
#else
        silu_lut2_tile_pack(i);
#endif
#elif defined(WS_PSILU_NOSTALL)
        silu_poly_v_tile_pack_nostall<SILU_POLY>(i);
#else
        silu_poly_v_tile_pack<SILU_POLY>(i);
#endif
    }
#endif
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    pack_tile_block(0, CB_GATE, SW);
    tile_regs_release();
    cb_push_back(CB_GATE, SW);
}

template <uint32_t KT, uint32_t CT, uint32_t SILU_POLY>
__attribute__((noinline)) void run_stage(uint32_t nh, uint32_t w12_off, uint32_t w3_off, uint32_t g_off,
                                         uint32_t cb_z_in, uint32_t cb_z_out, uint32_t cb_z_out2,
                                         bool double_pack) {
    static_assert(CT <= 4, "single fc3 pass requires CT <= 4");
    constexpr uint32_t OG = CT;

    rms_norm_row_off<ChainLnCbs>(cb_z_in, CB_X, g_off);
#ifdef WS_PSILU_NOSTALL
#ifdef WS_SILU_LUT2
    silu_lut2_init_pack();
#else
    silu_poly_v_init_pack<SILU_POLY>();
#endif
#endif

    cb_wait_front(CB_X, KT);
#ifdef CHAIN_HOIST_RECONFIG
    reconfig_data_format(CB_W12, CB_X);
    pack_reconfig_data_format(CB_GATE);
#endif
    fc1_gate<KT, SILU_POLY>(nh, w12_off, 0);
    for (uint32_t j = 0; j < nh; j += SW) {
        if (j + SW < nh) {
            fc1_gate<KT, SILU_POLY>(nh, w12_off, j + SW);
        } else {
            mm_block_init_short(CB_X, CB_W12, false, SW, 1, KT);
#ifndef CHAIN_HOIST_RECONFIG
            reconfig_data_format(CB_W12, CB_X);
#endif
        }
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; ++k) {
            matmul_block(CB_X, CB_W12, k, w12_off + k * 2 * nh + nh + j, 0, false, SW, 1, KT);
        }
        cb_wait_front(CB_GATE, SW);
#ifndef CHAIN_HOIST_RECONFIG
        reconfig_data_format_srca(CB_W12, CB_GATE);
#endif
        UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
            false, false, CB_GATE)));
        MATH((llk_math_eltwise_binary_init<ELWMUL, NONE, GATE_FID,
                                           EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
        for (uint32_t i = 0; i < SW; ++i) {
            UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_GATE, i)));
            MATH((llk_math_eltwise_binary<ELWMUL, NONE, DST_ACCUM_MODE, GATE_FID,
                                          EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_GATE, CB_GATE, i, true)));
        }
        cb_pop_front(CB_GATE, SW);
        tile_regs_commit();
        cb_reserve_back(CB_HID, SW);
        tile_regs_wait();
        pack_tile_block(0, CB_HID, SW);
        tile_regs_release();
        cb_push_back(CB_HID, SW);
    }
    cb_pop_front(CB_X, KT);

    cb_wait_front(CB_HID, nh);
#ifndef CHAIN_HOIST_RECONFIG
    reconfig_data_format(CB_W3, CB_HID);
#endif
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_z_in);
#ifndef CHAIN_HOIST_RECONFIG
    reconfig_data_format_srca(cb_z_in);
#endif
    for (uint32_t i = 0; i < OG; ++i) {
        copy_tile(cb_z_in, i, i);
    }
    mm_block_init_short(CB_HID, CB_W3, false, OG, 1, nh);
#ifndef CHAIN_HOIST_RECONFIG
    reconfig_data_format_srca(CB_W3);
#endif
    for (uint32_t k = 0; k < nh; ++k) {
        matmul_block(CB_HID, CB_W3, k, w3_off + k * CT, 0, false, OG, 1, nh);
    }
    tile_regs_commit();
    cb_reserve_back(cb_z_out, OG);
    if (double_pack) {
        cb_reserve_back(cb_z_out2, OG);
    }
    tile_regs_wait();
    for (uint32_t i = 0; i < OG; ++i) {
        pack_tile<true>(i, cb_z_out, i);
    }
    if (double_pack) {
        for (uint32_t i = 0; i < OG; ++i) {
            pack_tile<true>(i, cb_z_out2, i);
        }
    }
    tile_regs_release();
    cb_push_back(cb_z_out, OG);
    if (double_pack) {
        cb_push_back(cb_z_out2, OG);
    }
    cb_pop_front(CB_HID, nh);
    cb_pop_front(cb_z_in, KT);
}

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0);
    uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }
#ifdef WS_ROWLIST
    const uint32_t n = get_common_arg_val<uint32_t>(0);
    const uint32_t nc = get_common_arg_val<uint32_t>(1);
    count = n / nc + (first < n % nc ? 1 : 0);
    if (count == 0) {
        return;
    }
#endif

    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t CT = get_compile_time_arg_val(1);
    constexpr uint32_t NH0 = get_compile_time_arg_val(2);
    constexpr uint32_t NH1 = get_compile_time_arg_val(3);
    constexpr uint32_t NH2 = get_compile_time_arg_val(4);
    constexpr uint32_t NH3 = get_compile_time_arg_val(5);
    constexpr uint32_t SILU_POLY = get_compile_time_arg_val(6);

    constexpr uint32_t W12_0 = 0;
    constexpr uint32_t W12_1 = W12_0 + KT * 2 * NH0;
    constexpr uint32_t W12_2 = W12_1 + KT * 2 * NH1;
    constexpr uint32_t W12_3 = W12_2 + KT * 2 * NH2;
    constexpr uint32_t TOT_W12 = W12_3 + KT * 2 * NH3;

    constexpr uint32_t W3_0 = 0;
    constexpr uint32_t W3_1 = W3_0 + NH0 * CT;
    constexpr uint32_t W3_2 = W3_1 + NH1 * CT;
    constexpr uint32_t W3_3 = W3_2 + NH2 * CT;
    constexpr uint32_t TOT_W3 = W3_3 + NH3 * CT;

    mm_block_init(CB_X, CB_W12, CB_GATE, false, SW, 1, KT);
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));

    cb_wait_front(CB_W12, TOT_W12);
    cb_wait_front(CB_W3, TOT_W3);
#ifndef CHAIN_NO_GAMMA
    cb_wait_front(ChainLnCbs::gamma, 4 * KT);
#endif
    cb_wait_front(ChainLnCbs::scaler, 1);
    cb_wait_front(ChainLnCbs::eps, 1);

    for (uint32_t r = 0; r < count; ++r) {
        run_stage<KT, CT, SILU_POLY>(NH0, W12_0, W3_0, 0 * KT, CB_IN, CB_ZA, 0, false);
        run_stage<KT, CT, SILU_POLY>(NH1, W12_1, W3_1, 1 * KT, CB_ZA, CB_ZB, 0, false);
        run_stage<KT, CT, SILU_POLY>(NH2, W12_2, W3_2, 2 * KT, CB_ZB, CB_ZA, CB_OUT, true);
        run_stage<KT, CT, SILU_POLY>(NH3, W12_3, W3_3, 3 * KT, CB_ZA, CB_OUT, 0, false);
    }
}
