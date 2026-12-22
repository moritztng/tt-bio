// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_trans_pb compute (tt_bio/pair_trans_pb.py):
//   Stage-major batched fused Transition(z) + optional APB._pair_bias.
//   v5 optimizations:
//     - Per-matmul explicit MathFidelity (FC1_FID, FC2_FID, FC3_FID, PB_FID, MEAN_FID)
//       using direct llk_math_matmul<FID, 0> (no dynamic_throttle MMIO read).
//     - W1_HALF=1: pre-scaled 0.5*W1 removes SFPMUL from SiLU; software-pipelined
//       4-instruction/row fused-4-tile SFPLUTFP32 on TRISC_PACK.
//     - ALL_BF16=1: all intermediate CBs in bfloat16 -> ZERO reconfig_data_format calls.
//     - rstd_1p_fast: eliminates cb_m1sq via ELWSUB(DEST_TO_SRCB), fuses clamp+eps+rsqrt
//       into one VectorMode::C SFPU pass (faces 0 & 2 only).
//     - LN1P: 0=2-pass LN, 1=1-pass + fused in-DST affine (COL+DEST_TO_SRCA for rstd),
//             4=reduce-mean + centered variance + batched affine (one DRAM pass, exact E[z]),
//             3=like 2 but rsqrt(mean(xc^2)) instead of rsqrt(E[z^2]-E[z]^2) (no cancellation),
//             2=1-pass + batched affine (pack_tile_block, COL for rstd).
//     - B_MODE: 0=interleaved 1x4, 1=in-DST gate (ws-style, no cb_fc2), 2=interleaved 2x2.
//     - FC3_SEP: 0=seed_res in DST (no cb_fc3), 1=batched fc3 + add_tiles.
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
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/transpose_wh.h"
#include "../common/ln_prologue.hpp"

#define WS_PACK_SILU 1
#define WS_SILU_LUT2 1
#if defined(TRISC_PACK)
#include "llk_math_eltwise_unary_sfpu_silu.h"
#endif
#include "../trimul_gin_moved/sigmoid_poly.hpp"

#ifndef HM
#define HM 0
#endif
#ifndef PB_FOLD
#define PB_FOLD 1
#endif
#ifndef LN1P
#define LN1P 1
#endif
#ifndef SQ_BF16
#define SQ_BF16 1
#endif
#ifndef ALL_BF16
#define ALL_BF16 0
#endif
#ifndef W1_HALF
#define W1_HALF 0
#endif
#ifndef FAST_RSQRT
#define FAST_RSQRT 1
#endif
#ifndef CMP_BATCH
#define CMP_BATCH 4
#endif
#ifndef J_CHUNK
#define J_CHUNK 16
#endif
#ifndef B_MODE
#define B_MODE 1
#endif
#ifndef FC3_SEP
#define FC3_SEP 0
#endif
#ifndef MM2X2_FC3
#define MM2X2_FC3 0
#endif
#ifndef MM2X2_FC12
#define MM2X2_FC12 0
#endif
#ifndef GATE_FID
#define GATE_FID MathFidelity::HiFi2
#endif
#ifndef FC1_FID
#define FC1_FID MathFidelity::HiFi2
#endif
#ifndef FC2_FID
#define FC2_FID MathFidelity::HiFi2
#endif
#ifndef FC3_FID
#define FC3_FID MathFidelity::HiFi2
#endif
#ifndef PB_FID
#define PB_FID MathFidelity::HiFi3
#endif
#ifndef MEAN_FID
#define MEAN_FID MathFidelity::HiFi2
#endif
#ifndef DO_RESID
#define DO_RESID 1
#endif
#ifndef ABL
#define ABL 0
#endif
#ifndef STAGE_MASK
#define STAGE_MASK 63
#endif

#ifndef Z_B8
#define Z_B8 0
#endif
#ifndef W_B8
#define W_B8 0
#endif
#ifndef ACT8
#define ACT8 0
#endif

#if ALL_BF16 && !Z_B8 && !W_B8 && !ACT8
#define RECFG(a, b) ((void)0)
#define RECFG_A(a, b) ((void)0)
#define RECFG_B(b) ((void)0)
#define PRECFG(c) ((void)0)
#else
#define RECFG(a, b) reconfig_data_format(a, b)
#define RECFG_A(a, b) reconfig_data_format_srca(a, b)
#define RECFG_B(b) reconfig_data_format_srcb(b)
#define PRECFG(c) pack_reconfig_data_format(c)
#endif

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t NH = get_compile_time_arg_val(1);
constexpr uint32_t CT = get_compile_time_arg_val(2);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(3);

constexpr uint32_t cb_w12 = 0;
constexpr uint32_t cb_w3 = 1;
constexpr uint32_t cb_out = 2;
constexpr uint32_t cb_gate = 3;
constexpr uint32_t cb_fc2 = 4;
constexpr uint32_t cb_hid = 5;
constexpr uint32_t cb_x = 6;
constexpr uint32_t cb_xraw = 7;
constexpr uint32_t cb_gamma = 8;
constexpr uint32_t cb_beta = 9;
constexpr uint32_t cb_scaler = 10;
constexpr uint32_t cb_eps = 11;
constexpr uint32_t cb_mean = 12;
constexpr uint32_t cb_var = 13;
constexpr uint32_t cb_rstd = 14;
constexpr uint32_t cb_xc = 16;
constexpr uint32_t cb_tmp = 17;
constexpr uint32_t cb_fc3 = 18;
constexpr uint32_t cb_zb = 19;
constexpr uint32_t cb_wpb = 20;
constexpr uint32_t cb_gpb = 21;
constexpr uint32_t cb_bpb = 22;
constexpr uint32_t cb_pbtmp = 23;
constexpr uint32_t cb_pbout = 24;
constexpr uint32_t cb_pb2 = 25;

// Direct per-call-site MathFidelity matmul helpers (bypasses BH dynamic_throttle MMIO read).
template <MathFidelity FID>
ALWI void mm_init_fid(uint32_t in0, uint32_t in1, uint32_t ct, uint32_t rt, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, ct, rt, kt)));
    MATH((llk_math_matmul_init<FID, 0>(in0, in1, 0, ct, rt)));
}

template <MathFidelity FID>
ALWI void mm_block_fid(
    uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t idst, uint32_t ct, uint32_t rt, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, rt, kt)));
    MATH((llk_math_matmul<FID, 0>(idst, ct, rt)));
}

// Fused 1-pass SFPU: v <- rsqrt(max(v, 0) + eps), VectorMode::C (faces 0 & 2 only).
#if defined(TRISC_MATH)
namespace ptpb_sfpu {
template <uint32_t EPS_U32, bool FAST>
ALWI void init_rstd() {
    union {
        uint32_t u;
        float f;
    } eb{EPS_U32};
    if constexpr (FAST) {
        sfpi::vConstIntPrgm0 = 0x5f0b3892;
        sfpi::vConstFloatPrgm1 = 1.89099014875f;
        sfpi::vConstFloatPrgm2 = eb.f;
    } else {
        sfpi::vConstIntPrgm0 = 0x5f1110a0;
        sfpi::vConstFloatPrgm1 = 2.2825186f;
        sfpi::vConstFloatPrgm2 = 2.2533049f;
    }
}

template <uint32_t EPS_U32, bool FAST>
__attribute__((always_inline)) inline void rstd_rows() {
    union {
        uint32_t u;
        float f;
    } eb{EPS_U32};
#pragma GCC unroll 0
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::vFloat lo = 0.0f;
        sfpi::vec_min_max(lo, v);
        if constexpr (FAST) {
            v = v + sfpi::vConstFloatPrgm2;
            sfpi::vInt i = sfpi::reinterpret<sfpi::vInt>(sfpi::reinterpret<sfpi::vUInt>(v) >> 1);
            sfpi::vFloat y = sfpi::reinterpret<sfpi::vFloat>(sfpi::vConstIntPrgm0 - i);
            sfpi::vFloat c = v * y;
            sfpi::vFloat ny = -y;
            y = y * (sfpi::vConstFloatPrgm1 + ny * c);
            // One Newton step: ~20-bit fp32 accuracy
            sfpi::vFloat xy = v * y;
            ny = -y;
            sfpi::vFloat err = sfpi::vConst1 + ny * xy;
            sfpi::vFloat half_y = sfpi::addexp(y, -1);
            sfpi::dst_reg[0] = err * half_y + y;
        } else {
            sfpi::vFloat eps = eb.f;
            v = v + eps;
            sfpi::vInt i = sfpi::reinterpret<sfpi::vInt>(sfpi::reinterpret<sfpi::vUInt>(v) >> 1);
            sfpi::vFloat y = sfpi::reinterpret<sfpi::vFloat>(sfpi::vConstIntPrgm0 - i);
            sfpi::vFloat xy = v * y;
            sfpi::vFloat ny = -y;
            sfpi::vFloat c = ny * xy;
            y = y * (sfpi::vConstFloatPrgm1 + c * (sfpi::vConstFloatPrgm2 + c));
            xy = v * y;
            ny = -y;
            sfpi::vFloat err = sfpi::vConst1 + ny * xy;
            sfpi::vFloat half_y = sfpi::addexp(y, -1);
            sfpi::dst_reg[0] = err * half_y + y;
        }
        sfpi::dst_reg++;
    }
}
}  // namespace ptpb_sfpu
#endif

template <uint32_t EPS_U32, bool FAST>
ALWI void rstd_1p_sfpu_init() {
    // The SFPU config register, the addrmod programming and the MATH counters are per-core state, not
    // per-program: a kernel that uses the SFPU has to program them itself. Running only
    // `init_rstd` (which sets the three programmable constants) inherited whatever the last SFPU op on
    // that core had left, so on an input whose fold reaches this kernel before any stock LayerNorm has
    // run - a single-sequence, empty-MSA fold - `rstd` came out garbage and |z| left call 0 at 7.6e6.
    rsqrt_tile_init();
    MATH((ptpb_sfpu::init_rstd<EPS_U32, FAST>()));
}

template <uint32_t EPS_U32, bool FAST>
ALWI void rstd_1p_sfpu_vec_c(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ptpb_sfpu::rstd_rows<EPS_U32, FAST>(); },
        idst,
        (int)VectorMode::C)));
}

// Software-pipelined 4-tile fused SFPLUTFP32 SiLU on TRISC_PACK.
#if defined(TRISC_PACK) && defined(WS_PACK_SILU)
template <bool HALF_W1>
ALWI void _silu_lut2_4tiles_pack_nostall_() {
    ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
#ifndef ARCH_BLACKHOLE
    ckernel::math::set_addr_mod_base();
#endif
    TTI_STALLWAIT(p_stall::STALL_SFPU, ckernel::sfpu::SIG_PACK_STALL);
#pragma GCC unroll 0
    for (int face = 0; face < 16; ++face) {
        if constexpr (HALF_W1) {
            // DST holds u = 0.5 * (x @ W1); silu(2u) = u * tanh(u) + u.
            // On WH B0, SFPU has no RAW scoreboard: keep >=1 instruction between SFPLOAD/SFPLUTFP32/SFPMAD/SFPSTORE.
#ifdef ARCH_BLACKHOLE
#define _PTPB_WH_NOP() ((void)0)
#else
#define _PTPB_WH_NOP() TTI_SFPNOP
#endif
            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 0);
            _PTPB_WH_NOP();
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 2);
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 0);
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 4);
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 2);
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 6);
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 4);
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 8);
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 6);
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 10);
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 8);
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 12);
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 10);
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 14);
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 12);
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            _PTPB_WH_NOP();
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 14);
        } else {
#ifdef ARCH_BLACKHOLE
#define _PTPB_WH_NOP() ((void)0)
#else
#define _PTPB_WH_NOP() TTI_SFPNOP
#endif
            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 0);
            TTI_SFPMUL(p_sfpu::LREG3, 12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
            _PTPB_WH_NOP();
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 2);
            TTI_SFPMUL(p_sfpu::LREG3, 12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 0);
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 4);
            TTI_SFPMUL(p_sfpu::LREG3, 12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 2);
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 6);
            TTI_SFPMUL(p_sfpu::LREG3, 12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 4);
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 8);
            TTI_SFPMUL(p_sfpu::LREG3, 12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 6);
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 10);
            TTI_SFPMUL(p_sfpu::LREG3, 12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 8);
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 12);
            TTI_SFPMUL(p_sfpu::LREG3, 12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 10);
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPLOAD(p_sfpu::LREG3, 0, ckernel::sfpu::SILU_LUT2_AMOD, 14);
            TTI_SFPMUL(p_sfpu::LREG3, 12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 12);
            TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
            _PTPB_WH_NOP();
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            _PTPB_WH_NOP();
            TTI_SFPSTORE(p_sfpu::LREG7, 0, ckernel::sfpu::SILU_LUT2_AMOD, 14);
        }
#undef _PTPB_WH_NOP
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

ALWI void ones_mean_batch(uint32_t in_cb, uint32_t out_cb, uint32_t B, bool pop_in) {
    RECFG(cb_scaler, in_cb);
    PRECFG(out_cb);
    mm_init_fid<MEAN_FID>(in_cb, cb_scaler, 1, B, Kt);
    cb_wait_front(in_cb, B * Kt);
    cb_reserve_back(out_cb, B);
    tile_regs_acquire();
    for (uint32_t k = 0; k < Kt; ++k) {
        mm_block_fid<MEAN_FID>(in_cb, cb_scaler, k, 0, 0, 1, B, Kt);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile_block(0, out_cb, B);
    tile_regs_release();
    cb_push_back(out_cb, B);
    if (pop_in) cb_pop_front(in_cb, B * Kt);
}

// Fast 1-pass rstd(src_cb): NO cb_m1sq, ELWSUB(DEST_TO_SRCB), fused VectorMode::C rstd!
// Leaves cb_mean (if !pop_mean) with all 32 cols populated, and cb_rstd with faces 0 & 2 populated.
ALWI void rstd_1p_fast(uint32_t src_cb, uint32_t B, bool pop_src, bool pop_mean) {
    // 1. m1 = src_cb @ cb_scaler -> cb_mean
    ones_mean_batch(src_cb, cb_mean, B, false);

    // 2. sq = src_cb * src_cb -> cb_tmp (bf16 when SQ_BF16=1 or ALL_BF16=1)
    RECFG(src_cb, src_cb);
    PRECFG(cb_tmp);
    mul_tiles_init(src_cb, src_cb);
    ln_prologue::mul_math_init<BroadcastType::NONE, LN_QFID>(src_cb, src_cb);
    cb_reserve_back(cb_tmp, B * Kt);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t base = b * Kt;
        for (uint32_t c0 = 0; c0 < Kt; c0 += 4) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                ln_prologue::mul<BroadcastType::NONE, LN_QFID>(src_cb, src_cb, base + c0 + i, base + c0 + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_tmp, 4);
            tile_regs_release();
        }
    }
    cb_push_back(cb_tmp, B * Kt);
    if (pop_src) cb_pop_front(src_cb, B * Kt);

    // 3. m2 = cb_tmp @ cb_scaler -> cb_var (pops cb_tmp)
    ones_mean_batch(cb_tmp, cb_var, B, true);

    // 4. Single acquire: DST = m1^2 -> DST = cb_var - DST (= m2 - m1^2) -> VectorMode::C rstd -> cb_rstd!
    cb_wait_front(cb_mean, B);
    cb_wait_front(cb_var, B);
    RECFG(cb_mean, cb_mean);
    PRECFG(cb_rstd);
    mul_tiles_init(cb_mean, cb_mean);
    ln_prologue::mul_math_init<BroadcastType::NONE, LN_QFID>(cb_mean, cb_mean);
    cb_reserve_back(cb_rstd, B);
    tile_regs_acquire();
    for (uint32_t b = 0; b < B; ++b) {
        ln_prologue::mul<BroadcastType::NONE, LN_QFID>(cb_mean, cb_mean, b, b, b);
    }
    RECFG(cb_var, cb_mean);
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
        false, false, cb_var)));
    MATH((llk_math_eltwise_binary_init<ELWSUB, BroadcastType::NONE, MathFidelity::HiFi4,
                                       EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
    for (uint32_t b = 0; b < B; ++b) {
        UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_var, b)));
        MATH((llk_math_eltwise_binary<ELWSUB, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
                                      EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_var, cb_var, b, true)));
    }
    rstd_1p_sfpu_init<EPS_BITS, (FAST_RSQRT != 0)>();
    for (uint32_t b = 0; b < B; ++b) rstd_1p_sfpu_vec_c<EPS_BITS, (FAST_RSQRT != 0)>(b);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile_block(0, cb_rstd, B);
    tile_regs_release();
    cb_push_back(cb_rstd, B);
    cb_pop_front(cb_var, B);
    if (pop_mean) cb_pop_front(cb_mean, B);
}

#if (LN1P == 0) || (LN1P == 4) || (LN1P == 5) || (HM && !PB_FOLD)
ALWI void row_mean_batch(uint32_t in, uint32_t out, uint32_t B, bool pop) {
    RECFG(in, cb_scaler);
    PRECFG(out);
    cb_wait_front(in, B * Kt);
    cb_reserve_back(out, B);
    tile_regs_acquire();
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(in, cb_scaler, out);
    MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t i = 0; i < Kt; ++i) {
            MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(in, cb_scaler, b)));
            UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(in, cb_scaler, b * Kt + i, 0)));
        }
    }
    reduce_uninit<true>();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile_block(0, out, B);
    tile_regs_release();
    cb_push_back(out, B);
    if (pop) cb_pop_front(in, B * Kt);
}

enum BatchOp { B_SUB_COL, B_MUL, B_MUL_COL, B_MUL_ROW, B_ADD_ROW };

template <BatchOp OP>
ALWI void stage_batch(uint32_t a, uint32_t b_cb, uint32_t out, uint32_t B) {
    RECFG(a, b_cb);
    PRECFG(out);
    if constexpr (OP == B_SUB_COL) sub_bcast_cols_init_short(a, b_cb);
    if constexpr (OP == B_MUL) {
        mul_tiles_init(a, b_cb);
        ln_prologue::mul_math_init<BroadcastType::NONE, LN_QFID>(a, b_cb);
    }
    if constexpr (OP == B_MUL_COL) {
        mul_bcast_cols_init_short(a, b_cb);
        ln_prologue::mul_math_init<BroadcastType::COL, LN_CFID>(a, b_cb);
    }
    if constexpr (OP == B_MUL_ROW) {
        mul_bcast_rows_init_short(a, b_cb);
        ln_prologue::mul_math_init<BroadcastType::ROW, LN_GFID>(a, b_cb);
    }
    if constexpr (OP == B_ADD_ROW) add_bcast_rows_init_short(a, b_cb);
    cb_reserve_back(out, B * Kt);
    for (uint32_t row = 0; row < B; ++row) {
        const uint32_t base = row * Kt;
        for (uint32_t c0 = 0; c0 < Kt; c0 += 4) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t ci = c0 + i;
                if constexpr (OP == B_SUB_COL) sub_tiles_bcast_cols(a, b_cb, base + ci, row, i);
                if constexpr (OP == B_MUL) ln_prologue::mul<BroadcastType::NONE, LN_QFID>(a, b_cb, base + ci, base + ci, i);
                if constexpr (OP == B_MUL_COL) ln_prologue::mul<BroadcastType::COL, LN_CFID>(a, b_cb, base + ci, row, i);
                if constexpr (OP == B_MUL_ROW) ln_prologue::mul<BroadcastType::ROW, LN_GFID>(a, b_cb, base + ci, ci, i);
                if constexpr (OP == B_ADD_ROW) add_tiles_bcast_rows(a, b_cb, base + ci, ci, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, out, 4);
            tile_regs_release();
        }
    }
    cb_push_back(out, B * Kt);
}

ALWI void layer_norm_2p_batch(uint32_t src_cb, uint32_t g_cb, uint32_t b_cb, uint32_t dst_cb, uint32_t B, bool pop_src) {
    row_mean_batch(src_cb, cb_mean, B, false);
    cb_wait_front(cb_mean, B);
    stage_batch<B_SUB_COL>(src_cb, cb_mean, cb_xc, B);
    if (pop_src) cb_pop_front(src_cb, B * Kt);
    cb_pop_front(cb_mean, B);
    cb_wait_front(cb_xc, B * Kt);
    stage_batch<B_MUL>(cb_xc, cb_xc, cb_tmp, B);
    row_mean_batch(cb_tmp, cb_var, B, true);
    cb_wait_front(cb_var, B);
    RECFG(cb_var, cb_eps);
    PRECFG(cb_rstd);
    add_tiles_init(cb_var, cb_eps);
    cb_reserve_back(cb_rstd, B);
    tile_regs_acquire();
    for (uint32_t b = 0; b < B; ++b) add_tiles(cb_var, cb_eps, b, 0, b);
    rsqrt_tile_init();
    for (uint32_t b = 0; b < B; ++b) rsqrt_tile(b);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile_block(0, cb_rstd, B);
    tile_regs_release();
    cb_push_back(cb_rstd, B);
    cb_pop_front(cb_var, B);
    cb_wait_front(cb_rstd, B);
    stage_batch<B_MUL_COL>(cb_xc, cb_rstd, cb_tmp, B);
    cb_pop_front(cb_xc, B * Kt);
    cb_pop_front(cb_rstd, B);
    cb_wait_front(cb_tmp, B * Kt);
    stage_batch<B_MUL_ROW>(cb_tmp, g_cb, cb_xc, B);
    cb_pop_front(cb_tmp, B * Kt);
    cb_wait_front(cb_xc, B * Kt);
    stage_batch<B_ADD_ROW>(cb_xc, b_cb, dst_cb, B);
    cb_pop_front(cb_xc, B * Kt);
}
#endif

#if LN1P == 1
// 1-pass rstd_1p_fast + fused in-DST affine (COL+DEST_TO_SRCA for VectorMode::C rstd, ZERO reconfigs under ALL_BF16!)
ALWI void layer_norm_1p_indst(uint32_t src_cb, uint32_t g_cb, uint32_t b_cb, uint32_t dst_cb, uint32_t B, bool pop_src) {
    rstd_1p_fast(src_cb, B, /*pop_src=*/false, /*pop_mean=*/false);
    cb_wait_front(cb_rstd, B);
    PRECFG(dst_cb);
    cb_reserve_back(dst_cb, B * Kt);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t base = b * Kt;
        for (uint32_t c0 = 0; c0 < Kt; c0 += 4) {
            tile_regs_acquire();
            // 1. z - m1 (BroadcastType::NONE: all 32 cols of cb_mean hold m1)
            RECFG(src_cb, cb_mean);
            sub_tiles_init(src_cb, cb_mean);
            for (uint32_t i = 0; i < 4; ++i) sub_tiles(src_cb, cb_mean, base + c0 + i, b, i);

            // 2. * rstd (BroadcastType::COL + DEST_TO_SRCA: broadcasts col 0 of cb_rstd from VectorMode::C!)
            RECFG(g_cb, cb_rstd);
            UNPACK((llk_unpack_A_init<BroadcastType::COL, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                false, false, cb_rstd)));
            MATH((llk_math_eltwise_binary_init<ELWMUL, BroadcastType::COL, LN_CFID,
                                               EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false)));
            for (uint32_t i = 0; i < 4; ++i) {
                UNPACK((llk_unpack_A<BroadcastType::COL, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_rstd, b)));
                MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::COL, DST_ACCUM_MODE, LN_CFID,
                                              EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_rstd, cb_rstd, i, true)));
            }

            // 3. * gamma (bcast_row0_tiles filled all 32 rows -> BroadcastType::NONE!)
            RECFG_A(cb_rstd, g_cb);
            UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                false, false, g_cb)));
            MATH((llk_math_eltwise_binary_init<ELWMUL, BroadcastType::NONE, LN_GFID,
                                               EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
            for (uint32_t i = 0; i < 4; ++i) {
                UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(g_cb, c0 + i)));
                MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, LN_GFID,
                                              EltwiseBinaryReuseDestType::DEST_TO_SRCB>(g_cb, g_cb, i, true)));
            }

            // 4. + beta
            UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                false, false, b_cb)));
            MATH((llk_math_eltwise_binary_init<ELWADD, BroadcastType::NONE, MathFidelity::HiFi4,
                                               EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
            for (uint32_t i = 0; i < 4; ++i) {
                UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(b_cb, c0 + i)));
                MATH((llk_math_eltwise_binary<ELWADD, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
                                              EltwiseBinaryReuseDestType::DEST_TO_SRCB>(b_cb, b_cb, i, true)));
            }

            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, dst_cb, 4);
            tile_regs_release();
        }
    }
    cb_push_back(dst_cb, B * Kt);
    cb_pop_front(cb_mean, B);
    cb_pop_front(cb_rstd, B);
    if (pop_src) cb_pop_front(src_cb, B * Kt);
}
#endif

#if (LN1P == 2) || (LN1P == 3) || (LN1P == 4)
#if (LN1P == 3) || (LN1P == 4)
// rstd from the CENTERED values: rsqrt(mean(xc^2) + eps), where xc = z - mean(z) is already in L1.
// rstd_1p_fast's E[z^2] - E[z]^2 subtracts two numbers whose ratio is 1 + (mu/std)^2, so it loses
// log2(1 + (mu/std)^2) bits of the variance before the rsqrt ever runs. On real-MSA z that ratio is at most
// 1.35 (|mu|/std <= 0.594 over 10 live Pairformer checkpoints) and it costs nothing; on an empty-MSA fold it
// moved pLDDT from 0.338 to 0.725. Squaring xc instead of z cannot cancel at any |mu|/std, costs the same
// three L1 passes (subtract, square, scale) and still reads z from DRAM once.
ALWI void rstd_from_centered(uint32_t xc_cb, uint32_t B) {
    // m2 = mean(xc * xc)
    RECFG(xc_cb, xc_cb);
    PRECFG(cb_tmp);
    mul_tiles_init(xc_cb, xc_cb);
    ln_prologue::mul_math_init<BroadcastType::NONE, LN_QFID>(xc_cb, xc_cb);
    cb_reserve_back(cb_tmp, B * Kt);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t base = b * Kt;
        for (uint32_t c0 = 0; c0 < Kt; c0 += 4) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                ln_prologue::mul<BroadcastType::NONE, LN_QFID>(xc_cb, xc_cb, base + c0 + i, base + c0 + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_tmp, 4);
            tile_regs_release();
        }
    }
    cb_push_back(cb_tmp, B * Kt);
    ones_mean_batch(cb_tmp, cb_var, B, /*pop_in=*/true);

    // rstd = rsqrt(m2 + eps), same VectorMode::C layout rstd_1p_fast leaves behind.
    // FAST_RSQRT=2 swaps the hand-written SFPU rstd for the stock cb_eps add + rsqrt_tile the 2-pass path
    // uses, so the custom rsqrt can be ruled in or out without changing anything else.
    cb_wait_front(cb_var, B);
#if FAST_RSQRT == 2
    RECFG(cb_var, cb_eps);
    PRECFG(cb_rstd);
    add_tiles_init(cb_var, cb_eps);
    cb_reserve_back(cb_rstd, B);
    tile_regs_acquire();
    for (uint32_t b = 0; b < B; ++b) add_tiles(cb_var, cb_eps, b, 0, b);
    rsqrt_tile_init();
    for (uint32_t b = 0; b < B; ++b) rsqrt_tile(b);
#else
    RECFG(cb_var, cb_var);
    PRECFG(cb_rstd);
    cb_reserve_back(cb_rstd, B);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_var);
    for (uint32_t b = 0; b < B; ++b) copy_tile(cb_var, b, b);
    rstd_1p_sfpu_init<EPS_BITS, (FAST_RSQRT != 0)>();
    for (uint32_t b = 0; b < B; ++b) rstd_1p_sfpu_vec_c<EPS_BITS, (FAST_RSQRT != 0)>(b);
#endif
    tile_regs_commit();
    tile_regs_wait();
    pack_tile_block(0, cb_rstd, B);
    tile_regs_release();
    cb_push_back(cb_rstd, B);
    cb_pop_front(cb_var, B);
}
#endif

// 1-pass rstd + 4-stage batched affine (1 init/batch, pack_tile_block, COL for VectorMode::C rstd)
ALWI void layer_norm_1p_batched(uint32_t src_cb, uint32_t g_cb, uint32_t b_cb, uint32_t dst_cb, uint32_t B, bool pop_src) {
#if LN1P == 2
    rstd_1p_fast(src_cb, B, /*pop_src=*/false, /*pop_mean=*/false);
    cb_wait_front(cb_rstd, B);
#elif LN1P == 4
    // E[z] by reduce, NOT by the ones-matmul: a matmul accumulates all Kt*32 channels across tiles inside
    // DST and truncates the running sum, so E[z] carries a same-sign error ~2^-13 * |mu|. That is invisible
    // while std ~ |mu| and fatal once std << |mu| (an empty-MSA fold). Everything else stays one-pass.
    row_mean_batch(src_cb, cb_mean, B, /*pop=*/false);
    cb_wait_front(cb_mean, B);
#else
    ones_mean_batch(src_cb, cb_mean, B, /*pop_in=*/false);
#endif
#if LN1P == 4
    // reduce leaves E[z] in column 0 only -> subtract it with the COL broadcast
    stage_batch<B_SUB_COL>(src_cb, cb_mean, cb_xc, B);
    cb_pop_front(cb_mean, B);
    if (pop_src) cb_pop_front(src_cb, B * Kt);
#else
    // Stage 1: sub(z, m1) -> cb_xc
    RECFG(src_cb, cb_mean);
    PRECFG(cb_xc);
    sub_tiles_init(src_cb, cb_mean);
    cb_reserve_back(cb_xc, B * Kt);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t base = b * Kt;
        for (uint32_t c0 = 0; c0 < Kt; c0 += 4) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) sub_tiles(src_cb, cb_mean, base + c0 + i, b, i);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_xc, 4);
            tile_regs_release();
        }
    }
    cb_push_back(cb_xc, B * Kt);
    cb_pop_front(cb_mean, B);
    if (pop_src) cb_pop_front(src_cb, B * Kt);
#endif
#if (LN1P == 3) || (LN1P == 4)
    cb_wait_front(cb_xc, B * Kt);
    rstd_from_centered(cb_xc, B);
    cb_wait_front(cb_rstd, B);
#endif

    // Stage 2: mul_bcast_cols(cb_xc, cb_rstd) -> cb_tmp (reads col 0 from VectorMode::C rstd!)
    cb_wait_front(cb_xc, B * Kt);
    RECFG(cb_xc, cb_rstd);
    PRECFG(cb_tmp);
    mul_bcast_cols_init_short(cb_xc, cb_rstd);
    ln_prologue::mul_math_init<BroadcastType::COL, LN_CFID>(cb_xc, cb_rstd);
    cb_reserve_back(cb_tmp, B * Kt);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t base = b * Kt;
        for (uint32_t c0 = 0; c0 < Kt; c0 += 4) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                ln_prologue::mul<BroadcastType::COL, LN_CFID>(cb_xc, cb_rstd, base + c0 + i, b, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_tmp, 4);
            tile_regs_release();
        }
    }
    cb_push_back(cb_tmp, B * Kt);
    cb_pop_front(cb_xc, B * Kt);
    cb_pop_front(cb_rstd, B);

    // Stage 3: mul(cb_tmp, g_cb) -> cb_xc
    cb_wait_front(cb_tmp, B * Kt);
    RECFG(cb_tmp, g_cb);
    PRECFG(cb_xc);
    mul_tiles_init(cb_tmp, g_cb);
    ln_prologue::mul_math_init<BroadcastType::NONE, LN_GFID>(cb_tmp, g_cb);
    cb_reserve_back(cb_xc, B * Kt);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t base = b * Kt;
        for (uint32_t c0 = 0; c0 < Kt; c0 += 4) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                ln_prologue::mul<BroadcastType::NONE, LN_GFID>(cb_tmp, g_cb, base + c0 + i, c0 + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_xc, 4);
            tile_regs_release();
        }
    }
    cb_push_back(cb_xc, B * Kt);
    cb_pop_front(cb_tmp, B * Kt);

    // Stage 4: add(cb_xc, b_cb) -> dst_cb
    cb_wait_front(cb_xc, B * Kt);
    RECFG(cb_xc, b_cb);
    PRECFG(dst_cb);
    add_tiles_init(cb_xc, b_cb);
    cb_reserve_back(dst_cb, B * Kt);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t base = b * Kt;
        for (uint32_t c0 = 0; c0 < Kt; c0 += 4) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) add_tiles(cb_xc, b_cb, base + c0 + i, c0 + i, i);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, dst_cb, 4);
            tile_regs_release();
        }
    }
    cb_push_back(dst_cb, B * Kt);
    cb_pop_front(cb_xc, B * Kt);
}
#endif

#if LN1P == 5
// Exact centered-variance LN with NO cb_xc allocation (requires DO_RESID=1 so src_cb stays live):
//   1. row_mean_batch(src_cb -> cb_mean)
//   2. fused (src_cb - cb_mean)^2 -> cb_tmp (in-DST sub_bcast_cols + SFPU square_tile)
//   3. ones_mean_batch(cb_tmp -> cb_var) -> rstd -> cb_rstd
//   4. fused in-DST ((src_cb - cb_mean) * rstd) * gamma + beta -> dst_cb
// Saves B*Kt*sizeof(inter) L1 (32 KiB at B=2, 64 KiB at B=4) and eliminates 2 full L1 passes vs LN1P=4.
ALWI void layer_norm_1p_ln5(uint32_t src_cb, uint32_t g_cb, uint32_t b_cb, uint32_t dst_cb, uint32_t B) {
    row_mean_batch(src_cb, cb_mean, B, /*pop=*/false);
    cb_wait_front(cb_mean, B);

    // 2. sq = (z - mean)^2 -> cb_tmp
    RECFG(src_cb, cb_mean);
    PRECFG(cb_tmp);
    cb_reserve_back(cb_tmp, B * Kt);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t base = b * Kt;
        for (uint32_t c0 = 0; c0 < Kt; c0 += 4) {
            tile_regs_acquire();
            sub_bcast_cols_init_short(src_cb, cb_mean);
            for (uint32_t i = 0; i < 4; ++i) sub_tiles_bcast_cols(src_cb, cb_mean, base + c0 + i, b, i);
            square_tile_init();
            for (uint32_t i = 0; i < 4; ++i) square_tile(i);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_tmp, 4);
            tile_regs_release();
        }
    }
    cb_push_back(cb_tmp, B * Kt);

    // 3. m2 = mean(sq) -> rstd
    ones_mean_batch(cb_tmp, cb_var, B, /*pop_in=*/true);
    cb_wait_front(cb_var, B);
#if FAST_RSQRT == 2
    RECFG(cb_var, cb_eps);
    PRECFG(cb_rstd);
    add_tiles_init(cb_var, cb_eps);
    cb_reserve_back(cb_rstd, B);
    tile_regs_acquire();
    for (uint32_t b = 0; b < B; ++b) add_tiles(cb_var, cb_eps, b, 0, b);
    rsqrt_tile_init();
    for (uint32_t b = 0; b < B; ++b) rsqrt_tile(b);
#else
    RECFG(cb_var, cb_var);
    PRECFG(cb_rstd);
    cb_reserve_back(cb_rstd, B);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_var);
    for (uint32_t b = 0; b < B; ++b) copy_tile(cb_var, b, b);
    rstd_1p_sfpu_init<EPS_BITS, (FAST_RSQRT != 0)>();
    for (uint32_t b = 0; b < B; ++b) rstd_1p_sfpu_vec_c<EPS_BITS, (FAST_RSQRT != 0)>(b);
#endif
    tile_regs_commit();
    tile_regs_wait();
    pack_tile_block(0, cb_rstd, B);
    tile_regs_release();
    cb_push_back(cb_rstd, B);
    cb_pop_front(cb_var, B);
    cb_wait_front(cb_rstd, B);

    // 4. Fused in-DST affine: ((z - mean) * rstd) * gamma + beta -> dst_cb
    PRECFG(dst_cb);
    cb_reserve_back(dst_cb, B * Kt);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t base = b * Kt;
        for (uint32_t c0 = 0; c0 < Kt; c0 += 4) {
            tile_regs_acquire();
            RECFG(src_cb, cb_mean);
            sub_bcast_cols_init_short(src_cb, cb_mean);
            for (uint32_t i = 0; i < 4; ++i) sub_tiles_bcast_cols(src_cb, cb_mean, base + c0 + i, b, i);

            RECFG(g_cb, cb_rstd);
            UNPACK((llk_unpack_A_init<BroadcastType::COL, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                false, false, cb_rstd)));
            MATH((llk_math_eltwise_binary_init<ELWMUL, BroadcastType::COL, LN_CFID,
                                               EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false)));
            for (uint32_t i = 0; i < 4; ++i) {
                UNPACK((llk_unpack_A<BroadcastType::COL, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_rstd, b)));
                MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::COL, DST_ACCUM_MODE, LN_CFID,
                                              EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_rstd, cb_rstd, i, true)));
            }

            RECFG_A(cb_rstd, g_cb);
            UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                false, false, g_cb)));
            MATH((llk_math_eltwise_binary_init<ELWMUL, BroadcastType::NONE, LN_GFID,
                                               EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
            for (uint32_t i = 0; i < 4; ++i) {
                UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(g_cb, c0 + i)));
                MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, LN_GFID,
                                              EltwiseBinaryReuseDestType::DEST_TO_SRCB>(g_cb, g_cb, i, true)));
            }

            UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                false, false, b_cb)));
            MATH((llk_math_eltwise_binary_init<ELWADD, BroadcastType::NONE, MathFidelity::HiFi4,
                                               EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
            for (uint32_t i = 0; i < 4; ++i) {
                UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(b_cb, c0 + i)));
                MATH((llk_math_eltwise_binary<ELWADD, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
                                              EltwiseBinaryReuseDestType::DEST_TO_SRCB>(b_cb, b_cb, i, true)));
            }

            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, dst_cb, 4);
            tile_regs_release();
        }
    }
    cb_push_back(dst_cb, B * Kt);
    cb_pop_front(cb_mean, B);
    cb_pop_front(cb_rstd, B);
}
#endif

ALWI void pack_silu_block4(uint32_t dst_cb, bool do_init) {
    cb_reserve_back(dst_cb, 4);
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
        semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    if (do_init) {
        silu_lut2_init_pack();
    }
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    PACK((_silu_lut2_4tiles_pack_nostall_<(W1_HALF != 0)>()));
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    pack_tile_block(0, dst_cb, 4);
    tile_regs_release();
    cb_push_back(dst_cb, 4);
}

void kernel_main() {
    static_assert(Kt >= 4 && Kt % 4 == 0 && CT == Kt && NH % 4 == 0 && J_CHUNK % 4 == 0 && NH % J_CHUNK == 0);
    const uint32_t nrows = get_arg_val<uint32_t>(0);
    if (nrows == 0) return;

    mm_block_init(cb_x, cb_w12, cb_gate, false, 4, 1, Kt);
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));

    cb_wait_front(cb_w12, Kt * 2 * NH);
    cb_wait_front(cb_w3, NH * CT);
    cb_wait_front(cb_gamma, Kt);
    cb_wait_front(cb_beta, Kt);
    cb_wait_front(cb_scaler, 1);
#if (LN1P == 0) || (FAST_RSQRT == 2) || (HM && !PB_FOLD)
    // Matches the reader's fill condition: FAST_RSQRT=2 adds cb_eps before the stock rsqrt, and
    // waiting only on the first two conditions let it read the tile before the reader wrote it.
    cb_wait_front(cb_eps, 1);
#endif
#if HM
    cb_wait_front(cb_wpb, Kt);
#if PB_FOLD
    cb_wait_front(cb_bpb, 1);
#else
    cb_wait_front(cb_gpb, Kt);
    cb_wait_front(cb_bpb, Kt);
#endif
#endif

    for (uint32_t r = 0; r < nrows; r += CMP_BATCH) {
        const uint32_t B = (nrows - r < CMP_BATCH) ? (nrows - r) : CMP_BATCH;

        if constexpr (ABL & 1) {
            cb_wait_front(cb_xraw, B * Kt);
            cb_pop_front(cb_xraw, B * Kt);
            cb_reserve_back(cb_out, B * CT);
            cb_push_back(cb_out, B * CT);
#if HM
            cb_reserve_back(cb_pbout, B);
            cb_push_back(cb_pbout, B);
#endif
            continue;
        }

        // ============================================================
        // STAGE A: LayerNorm(z) (cb_xraw -> cb_x; keep cb_xraw if DO_RESID!)
        // ============================================================
        if constexpr (STAGE_MASK & 1) {
#if LN1P == 1
            layer_norm_1p_indst(cb_xraw, cb_gamma, cb_beta, cb_x, B, /*pop_src=*/!(DO_RESID));
#elif LN1P == 5
            static_assert(DO_RESID != 0, "LN1P=5 requires DO_RESID=1");
            layer_norm_1p_ln5(cb_xraw, cb_gamma, cb_beta, cb_x, B);
#elif (LN1P == 2) || (LN1P == 3) || (LN1P == 4)
            layer_norm_1p_batched(cb_xraw, cb_gamma, cb_beta, cb_x, B, /*pop_src=*/!(DO_RESID));
#else
            layer_norm_2p_batch(cb_xraw, cb_gamma, cb_beta, cb_x, B, /*pop_src=*/!(DO_RESID));
#endif
        } else {
            cb_wait_front(cb_xraw, B * Kt);
            if constexpr (!DO_RESID) cb_pop_front(cb_xraw, B * Kt);
            cb_reserve_back(cb_x, B * Kt);
            cb_push_back(cb_x, B * Kt);
        }
        cb_wait_front(cb_x, B * Kt);

        // ============================================================
        // STAGE B: SwiGLU (fc1 + silu + fc2 + gate -> cb_hid)
        // ============================================================
        if constexpr (STAGE_MASK & 14) {
#if B_MODE == 1
#if MM2X2_FC12
            if ((B & 1) == 0) {
                const uint32_t ng2 = NH >> 1;
                const uint32_t nblk2 = (B >> 1) * ng2;
                auto do_fc1_2x2 = [&](uint32_t idx) {
                    const uint32_t bg = idx / ng2;
                    const uint32_t b = bg << 1;
                    const uint32_t j = (idx - bg * ng2) << 1;
                    const uint32_t xbase = b * Kt;
                    mm_init_fid<FC1_FID>(cb_x, cb_w12, 2, 2, Kt);
                    RECFG(cb_w12, cb_x);
                    tile_regs_acquire();
                    if constexpr (STAGE_MASK & 2) {
                        for (uint32_t k = 0; k < Kt; ++k) {
                            mm_block_fid<FC1_FID>(cb_x, cb_w12, xbase + k, k * 2 * NH + j, 0, 2, 2, Kt);
                        }
                    }
                    tile_regs_commit();
                    PRECFG(cb_gate);
                    pack_silu_block4(cb_gate, idx == 0);
                };
                cb_reserve_back(cb_hid, B * NH);
                PRECFG(cb_gate);
                do_fc1_2x2(0);
                for (uint32_t idx = 0; idx < nblk2; ++idx) {
                    if (idx + 1 < nblk2) {
                        do_fc1_2x2(idx + 1);
                    } else {
                        RECFG(cb_w12, cb_x);
                    }
                    if (idx + 1 >= nblk2 || FC2_FID != FC1_FID) {
                        mm_init_fid<FC2_FID>(cb_x, cb_w12, 2, 2, Kt);
                    }
                    const uint32_t bg = idx / ng2;
                    const uint32_t b = bg << 1;
                    const uint32_t j = (idx - bg * ng2) << 1;
                    const uint32_t xbase = b * Kt;
                    tile_regs_acquire();
                    if constexpr (STAGE_MASK & 4) {
                        for (uint32_t k = 0; k < Kt; ++k) {
                            mm_block_fid<FC2_FID>(cb_x, cb_w12, xbase + k, k * 2 * NH + NH + j, 0, 2, 2, Kt);
                        }
                    }
                    cb_wait_front(cb_gate, 4);
                    if constexpr (STAGE_MASK & 8) {
                        RECFG_A(cb_w12, cb_gate);
                        UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                            false, false, cb_gate)));
                        MATH((llk_math_eltwise_binary_init<ELWMUL, BroadcastType::NONE, GATE_FID,
                                                           EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
                        for (uint32_t i = 0; i < 4; ++i) {
                            UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                                cb_gate, i)));
                            MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, GATE_FID,
                                                          EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gate, cb_gate, i,
                                                                                                    true)));
                        }
                    }
                    cb_pop_front(cb_gate, 4);
                    tile_regs_commit();
                    tile_regs_wait();
                    PRECFG(cb_hid);
                    pack_tile<true>(0, cb_hid, b * NH + j);
                    pack_tile<true>(1, cb_hid, b * NH + j + 1);
                    pack_tile<true>(2, cb_hid, (b + 1) * NH + j);
                    pack_tile<true>(3, cb_hid, (b + 1) * NH + j + 1);
                    tile_regs_release();
                }
                cb_push_back(cb_hid, B * NH);
            } else
#endif
            {
            const uint32_t ng = NH >> 2;
            const uint32_t nblk = B * ng;
            auto do_fc1 = [&](uint32_t idx) {
                const uint32_t b = idx / ng;
                const uint32_t j = (idx - b * ng) << 2;
                const uint32_t xbase = b * Kt;
                mm_init_fid<FC1_FID>(cb_x, cb_w12, 4, 1, Kt);
                RECFG(cb_w12, cb_x);
                tile_regs_acquire();
                if constexpr (STAGE_MASK & 2) {
                    for (uint32_t k = 0; k < Kt; ++k) {
                        mm_block_fid<FC1_FID>(cb_x, cb_w12, xbase + k, k * 2 * NH + j, 0, 4, 1, Kt);
                    }
                }
                tile_regs_commit();
                PRECFG(cb_gate);
                pack_silu_block4(cb_gate, idx == 0);
            };
            PRECFG(cb_gate);
            do_fc1(0);
            for (uint32_t idx = 0; idx < nblk; ++idx) {
                if (idx + 1 < nblk) {
                    do_fc1(idx + 1);
                } else {
                    RECFG(cb_w12, cb_x);
                }
                // Prior iteration ends with ELWMUL; when idx + 1 == nblk, do_fc1 is skipped so
                // FC2 must re-initialize matmul even when FC2_FID == FC1_FID.
                if (idx + 1 >= nblk || FC2_FID != FC1_FID) {
                    mm_init_fid<FC2_FID>(cb_x, cb_w12, 4, 1, Kt);
                }
                const uint32_t b = idx / ng;
                const uint32_t j = (idx - b * ng) << 2;
                const uint32_t xbase = b * Kt;
                tile_regs_acquire();
                if constexpr (STAGE_MASK & 4) {
                    for (uint32_t k = 0; k < Kt; ++k) {
                        mm_block_fid<FC2_FID>(cb_x, cb_w12, xbase + k, k * 2 * NH + NH + j, 0, 4, 1, Kt);
                    }
                }
                cb_wait_front(cb_gate, 4);
                if constexpr (STAGE_MASK & 8) {
                    RECFG_A(cb_w12, cb_gate);
                    UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                        false, false, cb_gate)));
                    MATH((llk_math_eltwise_binary_init<ELWMUL, BroadcastType::NONE, GATE_FID,
                                                       EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
                    for (uint32_t i = 0; i < 4; ++i) {
                        UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                            cb_gate, i)));
                        MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, GATE_FID,
                                                      EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gate, cb_gate, i,
                                                                                                true)));
                    }
                }
                cb_pop_front(cb_gate, 4);
                tile_regs_commit();
                cb_reserve_back(cb_hid, 4);
                tile_regs_wait();
                PRECFG(cb_hid);
                pack_tile_block(0, cb_hid, 4);
                tile_regs_release();
                cb_push_back(cb_hid, 4);
            }
            }
#else
            if constexpr (J_CHUNK < NH) {
                cb_reserve_back(cb_hid, B * NH);
            }
            for (uint32_t j0 = 0; j0 < NH; j0 += J_CHUNK) {
                const bool use2x2 = (B_MODE == 2) && ((B & 1) == 0);
                RECFG(cb_w12, cb_x);
                PRECFG(cb_gate);
                if (use2x2) {
                    mm_init_fid<FC1_FID>(cb_x, cb_w12, 2, 2, Kt);
                    for (uint32_t b = 0; b < B; b += 2) {
                        const uint32_t xbase = b * Kt;
                        for (uint32_t jj = 0; jj < J_CHUNK; jj += 2) {
                            const uint32_t j = j0 + jj;
                            if constexpr (STAGE_MASK & 2) {
                                if constexpr (FC1_FID != FC2_FID) mm_init_fid<FC1_FID>(cb_x, cb_w12, 2, 2, Kt);
                                tile_regs_acquire();
                                for (uint32_t k = 0; k < Kt; ++k) {
                                    mm_block_fid<FC1_FID>(cb_x, cb_w12, xbase + k, k * 2 * NH + j, 0, 2, 2, Kt);
                                }
                                tile_regs_commit();
                                pack_silu_block4(cb_gate, j0 == 0 && b == 0 && jj == 0);
                            } else {
                                cb_reserve_back(cb_gate, 4);
                                cb_push_back(cb_gate, 4);
                            }
                            if constexpr (STAGE_MASK & 4) {
                                if constexpr (FC1_FID != FC2_FID) mm_init_fid<FC2_FID>(cb_x, cb_w12, 2, 2, Kt);
                                tile_regs_acquire();
                                for (uint32_t k = 0; k < Kt; ++k) {
                                    mm_block_fid<FC2_FID>(cb_x, cb_w12, xbase + k, k * 2 * NH + NH + j, 0, 2, 2, Kt);
                                }
                                tile_regs_commit();
                                cb_reserve_back(cb_fc2, 4);
                                tile_regs_wait();
                                PRECFG(cb_fc2);
                                pack_tile_block(0, cb_fc2, 4);
                                tile_regs_release();
                                cb_push_back(cb_fc2, 4);
                            } else {
                                cb_reserve_back(cb_fc2, 4);
                                cb_push_back(cb_fc2, 4);
                            }
                        }
                    }
                } else {
                    mm_init_fid<FC1_FID>(cb_x, cb_w12, 4, 1, Kt);
                    for (uint32_t b = 0; b < B; ++b) {
                        const uint32_t xbase = b * Kt;
                        for (uint32_t jj = 0; jj < J_CHUNK; jj += 4) {
                            const uint32_t j = j0 + jj;
                            if constexpr (STAGE_MASK & 2) {
                                if constexpr (FC1_FID != FC2_FID) mm_init_fid<FC1_FID>(cb_x, cb_w12, 4, 1, Kt);
                                tile_regs_acquire();
                                for (uint32_t k = 0; k < Kt; ++k) {
                                    mm_block_fid<FC1_FID>(cb_x, cb_w12, xbase + k, k * 2 * NH + j, 0, 4, 1, Kt);
                                }
                                tile_regs_commit();
                                pack_silu_block4(cb_gate, j0 == 0 && b == 0 && jj == 0);
                            } else {
                                cb_reserve_back(cb_gate, 4);
                                cb_push_back(cb_gate, 4);
                            }
                            if constexpr (STAGE_MASK & 4) {
                                if constexpr (FC1_FID != FC2_FID) mm_init_fid<FC2_FID>(cb_x, cb_w12, 4, 1, Kt);
                                tile_regs_acquire();
                                for (uint32_t k = 0; k < Kt; ++k) {
                                    mm_block_fid<FC2_FID>(cb_x, cb_w12, xbase + k, k * 2 * NH + NH + j, 0, 4, 1, Kt);
                                }
                                tile_regs_commit();
                                cb_reserve_back(cb_fc2, 4);
                                tile_regs_wait();
                                PRECFG(cb_fc2);
                                pack_tile_block(0, cb_fc2, 4);
                                tile_regs_release();
                                cb_push_back(cb_fc2, 4);
                            } else {
                                cb_reserve_back(cb_fc2, 4);
                                cb_push_back(cb_fc2, 4);
                            }
                        }
                    }
                }

                cb_wait_front(cb_gate, B * J_CHUNK);
                cb_wait_front(cb_fc2, B * J_CHUNK);
                if constexpr (STAGE_MASK & 8) {
                    RECFG(cb_fc2, cb_gate);
                    PRECFG(cb_hid);
                    mul_tiles_init(cb_fc2, cb_gate);
                    ln_prologue::mul_math_init<BroadcastType::NONE, GATE_FID>(cb_fc2, cb_gate);
                    if (use2x2) {
                        if constexpr (J_CHUNK == NH) cb_reserve_back(cb_hid, B * NH);
                        uint32_t idx = 0;
                        for (uint32_t b = 0; b < B; b += 2) {
                            for (uint32_t jj = 0; jj < J_CHUNK; jj += 2, idx += 4) {
                                const uint32_t r0i = b * NH + j0 + jj;
                                const uint32_t r1i = (b + 1) * NH + j0 + jj;
                                tile_regs_acquire();
                                for (uint32_t i = 0; i < 4; ++i) {
                                    ln_prologue::mul<BroadcastType::NONE, GATE_FID>(
                                        cb_fc2, cb_gate, idx + i, idx + i, i);
                                }
                                tile_regs_commit();
                                tile_regs_wait();
                                pack_tile<true>(0, cb_hid, r0i);
                                pack_tile<true>(1, cb_hid, r0i + 1);
                                pack_tile<true>(2, cb_hid, r1i);
                                pack_tile<true>(3, cb_hid, r1i + 1);
                                tile_regs_release();
                            }
                        }
                        if constexpr (J_CHUNK == NH) cb_push_back(cb_hid, B * NH);
                    } else if constexpr (J_CHUNK == NH) {
                        const uint32_t n4 = (B * NH) >> 2;
                        for (uint32_t t = 0; t < n4; ++t) {
                            const uint32_t idx = t << 2;
                            tile_regs_acquire();
                            for (uint32_t i = 0; i < 4; ++i) {
                                ln_prologue::mul<BroadcastType::NONE, GATE_FID>(
                                    cb_fc2, cb_gate, idx + i, idx + i, i);
                            }
                            tile_regs_commit();
                            cb_reserve_back(cb_hid, 4);
                            tile_regs_wait();
                            pack_tile_block(0, cb_hid, 4);
                            tile_regs_release();
                            cb_push_back(cb_hid, 4);
                        }
                    } else {
                        for (uint32_t b = 0; b < B; ++b) {
                            for (uint32_t jj = 0; jj < J_CHUNK; jj += 4) {
                                const uint32_t idx = b * J_CHUNK + jj;
                                const uint32_t hidx = b * NH + j0 + jj;
                                tile_regs_acquire();
                                for (uint32_t i = 0; i < 4; ++i) {
                                    ln_prologue::mul<BroadcastType::NONE, GATE_FID>(
                                        cb_fc2, cb_gate, idx + i, idx + i, i);
                                }
                                tile_regs_commit();
                                tile_regs_wait();
                                for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, cb_hid, hidx + i);
                                tile_regs_release();
                            }
                        }
                    }
                } else if constexpr (J_CHUNK == NH) {
                    cb_reserve_back(cb_hid, B * NH);
                    cb_push_back(cb_hid, B * NH);
                }
                cb_pop_front(cb_gate, B * J_CHUNK);
                cb_pop_front(cb_fc2, B * J_CHUNK);
            }
            if constexpr (J_CHUNK < NH) {
                cb_push_back(cb_hid, B * NH);
            }
#endif
        } else {
            cb_reserve_back(cb_hid, B * NH);
            cb_push_back(cb_hid, B * NH);
        }
        cb_pop_front(cb_x, B * Kt);

        // ------------------------------------------------------------
        // fc3 + residual z (cb_xraw) -> cb_out [+ cb_zb when HM=1]
        // ------------------------------------------------------------
        cb_wait_front(cb_hid, B * NH);
        if constexpr (STAGE_MASK & 16) {
#if DO_RESID && FC3_SEP
            const bool use2x2 = (MM2X2_FC3 != 0) && ((B & 1) == 0);
            RECFG(cb_w3, cb_hid);
            PRECFG(cb_fc3);
            if (use2x2) {
                mm_init_fid<FC3_FID>(cb_hid, cb_w3, 2, 2, NH);
                cb_reserve_back(cb_fc3, B * CT);
                for (uint32_t b = 0; b < B; b += 2) {
                    const uint32_t hbase = b * NH;
                    for (uint32_t c = 0; c < CT; c += 2) {
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < NH; ++k) {
                            mm_block_fid<FC3_FID>(cb_hid, cb_w3, hbase + k, k * CT + c, 0, 2, 2, NH);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile<true>(0, cb_fc3, b * CT + c);
                        pack_tile<true>(1, cb_fc3, b * CT + c + 1);
                        pack_tile<true>(2, cb_fc3, (b + 1) * CT + c);
                        pack_tile<true>(3, cb_fc3, (b + 1) * CT + c + 1);
                        tile_regs_release();
                    }
                }
                cb_push_back(cb_fc3, B * CT);
            } else {
                mm_init_fid<FC3_FID>(cb_hid, cb_w3, 4, 1, NH);
                cb_reserve_back(cb_fc3, B * CT);
                for (uint32_t b = 0; b < B; ++b) {
                    const uint32_t hbase = b * NH;
                    for (uint32_t c0 = 0; c0 < CT; c0 += 4) {
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < NH; ++k) {
                            mm_block_fid<FC3_FID>(cb_hid, cb_w3, hbase + k, k * CT + c0, 0, 4, 1, NH);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile_block(0, cb_fc3, 4);
                        tile_regs_release();
                    }
                }
                cb_push_back(cb_fc3, B * CT);
            }
            cb_pop_front(cb_hid, B * NH);
            cb_wait_front(cb_fc3, B * CT);
            RECFG(cb_fc3, cb_xraw);
            PRECFG(cb_out);
            add_tiles_init(cb_fc3, cb_xraw);
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t base = b * CT;
                for (uint32_t c0 = 0; c0 < CT; c0 += 4) {
                    tile_regs_acquire();
                    for (uint32_t c = 0; c < 4; ++c) add_tiles(cb_fc3, cb_xraw, base + c0 + c, base + c0 + c, c);
                    tile_regs_commit();
                    cb_reserve_back(cb_out, 4);
#if HM
                    cb_reserve_back(cb_zb, 4);
#endif
                    tile_regs_wait();
                    PRECFG(cb_out);
                    pack_tile_block(0, cb_out, 4);
#if HM
                    PRECFG(cb_zb);
                    pack_tile_block(0, cb_zb, 4);
                    PRECFG(cb_out);
#endif
                    tile_regs_release();
                    cb_push_back(cb_out, 4);
#if HM
                    cb_push_back(cb_zb, 4);
#endif
                }
            }
            cb_pop_front(cb_fc3, B * CT);
            cb_pop_front(cb_xraw, B * Kt);
#else
            PRECFG(cb_out);
            const bool use2x2_ns = (MM2X2_FC3 != 0) && ((B & 1) == 0);
            if (use2x2_ns) {
#if !DO_RESID
                mm_init_fid<FC3_FID>(cb_hid, cb_w3, 2, 2, NH);
                RECFG(cb_w3, cb_hid);
#endif
                cb_reserve_back(cb_out, B * CT);
#if HM
                cb_reserve_back(cb_zb, B * CT);
#endif
                for (uint32_t b = 0; b < B; b += 2) {
                    const uint32_t hbase = b * NH;
                    const uint32_t r0 = b * CT;
                    const uint32_t r1 = (b + 1) * CT;
                    for (uint32_t c0 = 0; c0 < CT; c0 += 2) {
                        tile_regs_acquire();
#if DO_RESID
                        copy_tile_to_dst_init_short(cb_xraw);
#if !(ALL_BF16 && !Z_B8 && !W_B8 && !ACT8)
                        reconfig_data_format_srca(cb_xraw);
#endif
                        copy_tile(cb_xraw, r0 + c0, 0);
                        copy_tile(cb_xraw, r0 + c0 + 1, 1);
                        copy_tile(cb_xraw, r1 + c0, 2);
                        copy_tile(cb_xraw, r1 + c0 + 1, 3);
                        mm_init_fid<FC3_FID>(cb_hid, cb_w3, 2, 2, NH);
                        RECFG(cb_w3, cb_hid);
#endif
                        for (uint32_t k = 0; k < NH; ++k) {
                            mm_block_fid<FC3_FID>(cb_hid, cb_w3, hbase + k, k * CT + c0, 0, 2, 2, NH);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        PRECFG(cb_out);
                        pack_tile<true>(0, cb_out, r0 + c0);
                        pack_tile<true>(1, cb_out, r0 + c0 + 1);
                        pack_tile<true>(2, cb_out, r1 + c0);
                        pack_tile<true>(3, cb_out, r1 + c0 + 1);
#if HM
                        PRECFG(cb_zb);
                        pack_tile<true>(0, cb_zb, r0 + c0);
                        pack_tile<true>(1, cb_zb, r0 + c0 + 1);
                        pack_tile<true>(2, cb_zb, r1 + c0);
                        pack_tile<true>(3, cb_zb, r1 + c0 + 1);
                        PRECFG(cb_out);
#endif
                        tile_regs_release();
                    }
                }
                cb_push_back(cb_out, B * CT);
#if HM
                cb_push_back(cb_zb, B * CT);
#endif
            } else {
#if !DO_RESID
                mm_init_fid<FC3_FID>(cb_hid, cb_w3, 4, 1, NH);
                RECFG(cb_w3, cb_hid);
#endif
                for (uint32_t b = 0; b < B; ++b) {
                    const uint32_t hbase = b * NH;
                    const uint32_t rbase = b * CT;
                    for (uint32_t c0 = 0; c0 < CT; c0 += 4) {
                        tile_regs_acquire();
#if DO_RESID
                        copy_tile_to_dst_init_short(cb_xraw);
#if !(ALL_BF16 && !Z_B8 && !W_B8 && !ACT8)
                        reconfig_data_format_srca(cb_xraw);
#endif
                        for (uint32_t c = 0; c < 4; ++c) copy_tile(cb_xraw, rbase + c0 + c, c);
                        mm_init_fid<FC3_FID>(cb_hid, cb_w3, 4, 1, NH);
                        RECFG(cb_w3, cb_hid);
#endif
                        for (uint32_t k = 0; k < NH; ++k) {
                            mm_block_fid<FC3_FID>(cb_hid, cb_w3, hbase + k, k * CT + c0, 0, 4, 1, NH);
                        }
                        tile_regs_commit();
                        cb_reserve_back(cb_out, 4);
#if HM
                        cb_reserve_back(cb_zb, 4);
#endif
                        tile_regs_wait();
                        PRECFG(cb_out);
                        pack_tile_block(0, cb_out, 4);
#if HM
                        PRECFG(cb_zb);
                        pack_tile_block(0, cb_zb, 4);
                        PRECFG(cb_out);
#endif
                        tile_regs_release();
                        cb_push_back(cb_out, 4);
#if HM
                        cb_push_back(cb_zb, 4);
#endif
                    }
                }
            }
            cb_pop_front(cb_hid, B * NH);
#if DO_RESID
            cb_pop_front(cb_xraw, B * Kt);
#endif
#endif
        } else {
            cb_pop_front(cb_hid, B * NH);
#if DO_RESID
            cb_pop_front(cb_xraw, B * Kt);
#endif
            cb_reserve_back(cb_out, B * CT);
            cb_push_back(cb_out, B * CT);
#if HM
            cb_reserve_back(cb_zb, B * CT);
            cb_push_back(cb_zb, B * CT);
#endif
        }

        // ============================================================
        // STAGE C (HM == 1): Fused APB._pair_bias epilogue on cb_zb
        // ============================================================
#if HM
        if constexpr (STAGE_MASK & 32) {
#if PB_FOLD
            cb_wait_front(cb_zb, B * Kt);
            // 1. P = z' @ W_pb_c -> cb_pbtmp at PB_FID (HiFi3 even in LoFi kernel!)
            RECFG(cb_wpb, cb_zb);
            PRECFG(cb_pbtmp);
            mm_init_fid<PB_FID>(cb_zb, cb_wpb, 1, B, Kt);
            cb_reserve_back(cb_pbtmp, B);
            tile_regs_acquire();
            for (uint32_t k = 0; k < Kt; ++k) {
                mm_block_fid<PB_FID>(cb_zb, cb_wpb, k, k, 0, 1, B, Kt);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_pbtmp, B);
            tile_regs_release();
            cb_push_back(cb_pbtmp, B);

            // 2. rstd(z') via rstd_1p_fast (no cb_m1sq, VectorMode::C -> faces 0 & 2 hold all 16 heads!)
            rstd_1p_fast(cb_zb, B, /*pop_src=*/true, /*pop_mean=*/true);

            // 3. pb = P * rstd + b_pb -> cb_pb2 (BroadcastType::COL reads col 0 from VectorMode::C -> exact for H=1..32!)
            cb_wait_front(cb_pbtmp, B);
            cb_wait_front(cb_rstd, B);
            RECFG(cb_pbtmp, cb_rstd);
            PRECFG(cb_pb2);
            mul_bcast_cols_init_short(cb_pbtmp, cb_rstd);
            ln_prologue::mul_math_init<BroadcastType::COL, MathFidelity::HiFi4>(cb_pbtmp, cb_rstd);
            cb_reserve_back(cb_pb2, B);
            tile_regs_acquire();
            for (uint32_t b = 0; b < B; ++b) {
                ln_prologue::mul<BroadcastType::COL, MathFidelity::HiFi4>(cb_pbtmp, cb_rstd, b, b, b);
            }
            RECFG(cb_bpb, cb_pb2);
            UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                false, false, cb_bpb)));
            MATH((llk_math_eltwise_binary_init<ELWADD, BroadcastType::NONE, MathFidelity::HiFi4,
                                               EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
            for (uint32_t b = 0; b < B; ++b) {
                UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_bpb, 0)));
                MATH((llk_math_eltwise_binary<ELWADD, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
                                              EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_bpb, cb_bpb, b, true)));
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_pb2, B);
            tile_regs_release();
            cb_push_back(cb_pb2, B);
            cb_pop_front(cb_pbtmp, B);
            cb_pop_front(cb_rstd, B);

            // 4. transpose(cb_pb2) -> cb_pbout
            cb_wait_front(cb_pb2, B);
            cb_reserve_back(cb_pbout, B);
            RECFG(cb_pb2, cb_pb2);
            transpose_wh_init_short(cb_pb2);
            PRECFG(cb_pbout);
            tile_regs_acquire();
            for (uint32_t b = 0; b < B; ++b) transpose_wh_tile(cb_pb2, b, b);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_pbout, B);
            tile_regs_release();
            cb_pop_front(cb_pb2, B);
            cb_push_back(cb_pbout, B);
#else
            layer_norm_2p_batch(cb_zb, cb_gpb, cb_bpb, cb_x, B, /*pop_src=*/true);
            cb_wait_front(cb_x, B * Kt);
            cb_reserve_back(cb_pbtmp, B);
            RECFG(cb_wpb, cb_x);
            PRECFG(cb_pbtmp);
            mm_init_fid<PB_FID>(cb_x, cb_wpb, 1, B, Kt);
            tile_regs_acquire();
            for (uint32_t k = 0; k < Kt; ++k) {
                mm_block_fid<PB_FID>(cb_x, cb_wpb, k, k, 0, 1, B, Kt);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_pbtmp, B);
            tile_regs_release();
            cb_pop_front(cb_x, B * Kt);
            cb_push_back(cb_pbtmp, B);

            cb_wait_front(cb_pbtmp, B);
            cb_reserve_back(cb_pbout, B);
            transpose_wh_init_short(cb_pbtmp);
            PRECFG(cb_pbout);
            tile_regs_acquire();
            for (uint32_t b = 0; b < B; ++b) transpose_wh_tile(cb_pbtmp, b, b);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_pbout, B);
            tile_regs_release();
            cb_pop_front(cb_pbtmp, B);
            cb_push_back(cb_pbout, B);
#endif
        } else {
            cb_wait_front(cb_zb, B * Kt);
            cb_pop_front(cb_zb, B * Kt);
            cb_reserve_back(cb_pbout, B);
            cb_push_back(cb_pbout, B);
        }
#endif
    }
}
