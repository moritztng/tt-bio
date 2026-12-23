// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// SFPLUTFP32 6-entry TABLE1 piecewise-linear sigmoid(x) = 0.5 + sign(x) * h(|s * x|) (BH and WH B0).
// Hardware TABLE1 (mod0 = 6) breakpoints on |u| = |s * x|: [0, 0.5, 1.0, 1.5, 2.0, 3.0, inf].
// s = 0.650 (LREG14 = vConstFloatPrgm2) maps |x| up to 4.615 across 5 linear bins, saturated beyond:
// exact at x = 0 (B0 = 0), odd-symmetric around 0.5, max |err| = 0.00492, N(0,1) rms = 0.00190, N(0,2) rms = 0.00196.
// Software-pipelined 5 SFPU instructions/row (~172 SFPU cycles/tile vs 720 for degree-8 sigmoid_poly);
// SFPMUL fills the mandatory SFPMAD->SFPSTORE delay slot at 0 extra cycle cost.
#pragma once

#include "sigmoid_poly.hpp"

#if defined(TRISC_MATH) || (defined(TRISC_PACK) && (defined(T1_PSIG) || defined(T2_PSIG) || (defined(GATE_LUT2) && defined(GATE_PACK_THREAD))))
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// On Wormhole B0, TT_OP_SFPLOAD / TT_OP_SFPSTORE have a 2-bit sfpu_addr_mode at bit 14; passing ADDR_MOD_7
// overflows bit 2 into instr_mod0 (FP16A instead of DEFAULT). Select ADDR_MOD_7 via set_addr_mod_base() + ADDR_MOD_3.
#ifdef ARCH_BLACKHOLE
constexpr uint32_t SIG_LUT2_AMOD = ADDR_MOD_7;
#else
constexpr uint32_t SIG_LUT2_AMOD = ADDR_MOD_3;
#endif

ALWI void _sig_lut2_load_imm32_(uint32_t dest, uint32_t val) {
    TT_SFPLOADI(dest, 10, val & 0xFFFFu);
    TT_SFPLOADI(dest, 8, (val >> 16) & 0xFFFFu);
}

ALWI void _sig_lut2_init_() {
#ifndef ARCH_BLACKHOLE
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
#endif
    sfpi::vConstFloatPrgm0 = 0.5f;   // LREG12
    sfpi::vConstFloatPrgm1 = 1.0f;   // LREG13
    sfpi::vConstFloatPrgm2 = 0.65f;  // LREG14
    // Minimax fp16 coefficients for h(|u|) = sigmoid(|u|/0.65) - 0.5 on TABLE1 bins [0, 0.5, 1, 1.5, 2, 3, inf].
    // B0 = 0 (0x7C00) for exact continuity at x = 0; A5 = 0 (0x7C00), B5 = 0.4951 (0x37EC) for |x| >= 4.615.
    _sig_lut2_load_imm32_(0, 0x347A35F0u);  // A0=0.3711 (0x35F0), A1=0.2798 (0x347A)
    _sig_lut2_load_imm32_(4, 0x2A017C00u);  // B0=0.0    (0x7C00), B1=0.0469 (0x2A01)
    _sig_lut2_load_imm32_(1, 0x2DF33185u);  // A2=0.1725 (0x3185), A3=0.0929 (0x2DF3)
    _sig_lut2_load_imm32_(5, 0x345A30ECu);  // B2=0.1538 (0x30EC), B3=0.2720 (0x345A)
    _sig_lut2_load_imm32_(2, 0x7C002860u);  // A4=0.0342 (0x2860), A5=0.0    (0x7C00)
    _sig_lut2_load_imm32_(6, 0x37EC3640u);  // B4=0.3906 (0x3640), B5=0.4951 (0x37EC)
}

template <int ITERATIONS = 8>
__attribute__((always_inline)) inline void _sig_lut2_rows_() {
    static_assert(ITERATIONS == 8);
    // Software-pipelined across 8 rows (L3 carries row d+1 while L7 finishes row d) so every RAW has >= 2 cycles.
    // LREG14 holds the optimal scale s; SFPMUL fills the mandatory SFPMAD->SFPSTORE delay slot at 0 cycle cost.
    TTI_SFPLOAD(p_sfpu::LREG3, 0, SIG_LUT2_AMOD, 0);
    TTI_SFPMUL(p_sfpu::LREG3, 14, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPNOP;
    TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
#define _SIG_LUT2_STEP_(D)                                                          \
    TTI_SFPLOAD(p_sfpu::LREG3, 0, SIG_LUT2_AMOD, 2 * ((D) + 1));                    \
    TTI_SFPMAD(p_sfpu::LREG7, 13, 12, p_sfpu::LREG7, 0);                            \
    TTI_SFPMUL(p_sfpu::LREG3, 14, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);              \
    TTI_SFPSTORE(p_sfpu::LREG7, 0, SIG_LUT2_AMOD, 2 * (D));                         \
    TTI_SFPLUTFP32(p_sfpu::LREG7, 6)
    _SIG_LUT2_STEP_(0);
    _SIG_LUT2_STEP_(1);
    _SIG_LUT2_STEP_(2);
    _SIG_LUT2_STEP_(3);
    _SIG_LUT2_STEP_(4);
    _SIG_LUT2_STEP_(5);
    _SIG_LUT2_STEP_(6);
#undef _SIG_LUT2_STEP_
    TTI_SFPNOP;
    TTI_SFPMAD(p_sfpu::LREG7, 13, 12, p_sfpu::LREG7, 0);
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG7, 0, SIG_LUT2_AMOD, 14);
}

ALWI void _sig_lut2z60_tanh_init_() {
    // 2 * h(|u|) = tanh(|u| / 1.20) for p_half = 0.5 * p folded into wpT on host:
    // p * sigmoid(g) = p_half * (1 + sign(g) * tanh(|g|/2)) = SFPMAD(L7, p_half, p_half).
    sfpi::vConstFloatPrgm2 = 0.60f;  // LREG14
    _sig_lut2_load_imm32_(0, 0x389d3a72u);  // 2*A0, 2*A1
    _sig_lut2_load_imm32_(4, 0x2f777c00u);  // B0=0.0, 2*B1 (IEEE 0x0000 -> wait: use 0x7C00 for exact 0)
    _sig_lut2_load_imm32_(1, 0x3142354au);  // 2*A2, 2*A3
    _sig_lut2_load_imm32_(5, 0x38dc35c6u);  // 2*B2, 2*B3
    _sig_lut2_load_imm32_(2, 0x7c002ad4u);  // 2*A4, A5=0.0
    _sig_lut2_load_imm32_(6, 0x3c003aa9u);  // 2*B4, B5=1.0
}

ALWI void _sig_lut2z60_init_() {
#ifndef ARCH_BLACKHOLE
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
#endif
    sfpi::vConstFloatPrgm0 = 0.5f;   // LREG12
    sfpi::vConstFloatPrgm1 = 1.0f;   // LREG13
    sfpi::vConstFloatPrgm2 = 0.60f;  // LREG14
    // L2-optimal fp16 coefficients for h(|u|) = sigmoid(|u|/0.60) - 0.5 on TABLE1 bins [0, 0.5, 1, 1.5, 2, 3, inf].
    // Exact zero continuity at x = 0 (B0 = 0) and exact zero saturation leakage for |x| >= 5.0 (A5 = 0, B5 = 0.5).
    _sig_lut2_load_imm32_(0, 0x349D3672u);  // A0=0.4028 (0x3672), A1=0.2883 (0x349D)
    _sig_lut2_load_imm32_(4, 0x2B777C00u);  // B0=0.0    (0x7C00), B1=0.0583 (0x2B77)
    _sig_lut2_load_imm32_(1, 0x2D42314Au);  // A2=0.1653 (0x314A), A3=0.0822 (0x2D42)
    _sig_lut2_load_imm32_(5, 0x34DC31C6u);  // B2=0.1804 (0x31C6), B3=0.3037 (0x34DC)
    _sig_lut2_load_imm32_(2, 0x7C0026D4u);  // A4=0.0267 (0x26D4), A5=0.0    (0x7C00)
    _sig_lut2_load_imm32_(6, 0x380036A9u);  // B4=0.4163 (0x36A9), B5=0.5000 (0x3800)
}

template <uint32_t GAP, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _gate_lut2z_rows_() {
    static_assert(ITERATIONS == 8);
    constexpr uint32_t GBASE = 2 * GAP * 32;
    // Software-pipelined across 8 rows (8 SFPU instrs/row vs 9 unpipelined): SFPSTORE(out[d]) fills
    // the SFPMUL(u[d+1]) -> SFPLUTFP32(h[d+1]) delay slot at 0 extra cycle cost. Same ops, bit-exact.
    TTI_SFPLOAD(p_sfpu::LREG3, 0, SIG_LUT2_AMOD, GBASE);
    TTI_SFPMUL(p_sfpu::LREG3, 14, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPNOP;
#define _GATE_LUT2Z_STEP_(D)                                                                      \
    TTI_SFPLUTFP32(p_sfpu::LREG7, 6);                                                             \
    TTI_SFPLOAD(p_sfpu::LREG3, 0, SIG_LUT2_AMOD, 2 * (D));                                        \
    TTI_SFPMAD(p_sfpu::LREG7, 13, 12, p_sfpu::LREG7, 0);                                          \
    TTI_SFPNOP;                                                                                   \
    TTI_SFPMUL(p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LCONST_0, p_sfpu::LREG7, 0);                 \
    TTI_SFPLOAD(p_sfpu::LREG3, 0, SIG_LUT2_AMOD, GBASE + 2 * ((D) + 1));                          \
    TTI_SFPMUL(p_sfpu::LREG3, 14, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);                            \
    TTI_SFPSTORE(p_sfpu::LREG7, 0, SIG_LUT2_AMOD, 2 * (D))
    _GATE_LUT2Z_STEP_(0);
    _GATE_LUT2Z_STEP_(1);
    _GATE_LUT2Z_STEP_(2);
    _GATE_LUT2Z_STEP_(3);
    _GATE_LUT2Z_STEP_(4);
    _GATE_LUT2Z_STEP_(5);
    _GATE_LUT2Z_STEP_(6);
#undef _GATE_LUT2Z_STEP_
    TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
    TTI_SFPLOAD(p_sfpu::LREG3, 0, SIG_LUT2_AMOD, 14);
    TTI_SFPMAD(p_sfpu::LREG7, 13, 12, p_sfpu::LREG7, 0);
    TTI_SFPNOP;
    TTI_SFPMUL(p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LCONST_0, p_sfpu::LREG7, 0);
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG7, 0, SIG_LUT2_AMOD, 14);
}

template <uint32_t GAP, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _gate_lut2z_tanh_rows_() {
    static_assert(ITERATIONS == 8);
    constexpr uint32_t GBASE = 2 * GAP * 32;
    // 6-instr/row (or 7 with T1_LUT2Z_PHALF == 2 NOP guard) using only LREG0-2,4-6,3,7,14.
    TTI_SFPLOAD(p_sfpu::LREG3, 0, SIG_LUT2_AMOD, GBASE);
#if T1_LUT2Z_PHALF == 2
    TTI_SFPNOP;
#endif
    TTI_SFPMUL(p_sfpu::LREG3, 14, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPNOP;
    TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
    TTI_SFPLOAD(p_sfpu::LREG3, 0, SIG_LUT2_AMOD, 0);
    TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG3, p_sfpu::LREG7, 0);
    TTI_SFPLOAD(p_sfpu::LREG3, 0, SIG_LUT2_AMOD, GBASE + 2);
#define _GATE_TANH_STEP_(D)                                                                       \
    TTI_SFPMUL(p_sfpu::LREG3, 14, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);                            \
    TTI_SFPSTORE(p_sfpu::LREG7, 0, SIG_LUT2_AMOD, 2 * ((D) - 1));                                 \
    TTI_SFPLUTFP32(p_sfpu::LREG7, 6);                                                             \
    TTI_SFPLOAD(p_sfpu::LREG3, 0, SIG_LUT2_AMOD, 2 * (D));                                        \
    TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG3, p_sfpu::LREG7, 0);                    \
    TTI_SFPLOAD(p_sfpu::LREG3, 0, SIG_LUT2_AMOD, GBASE + 2 * ((D) + 1))
#if T1_LUT2Z_PHALF == 2
#define _GATE_TANH_ROW_(D) TTI_SFPNOP; _GATE_TANH_STEP_(D)
#elif T1_LUT2Z_PHALF == 3
#define _GATE_TANH_ROW_(D)                                                                        \
    TTI_SFPNOP;                                                                                   \
    TTI_SFPMUL(p_sfpu::LREG3, 14, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);                            \
    TTI_SFPSTORE(p_sfpu::LREG7, 0, SIG_LUT2_AMOD, 2 * ((D) - 1));                                 \
    TTI_SFPLUTFP32(p_sfpu::LREG7, 6);                                                             \
    TTI_SFPLOAD(p_sfpu::LREG3, 0, SIG_LUT2_AMOD, 2 * (D));                                        \
    TTI_SFPNOP;                                                                                   \
    TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG3, p_sfpu::LREG7, 0);                    \
    TTI_SFPLOAD(p_sfpu::LREG3, 0, SIG_LUT2_AMOD, GBASE + 2 * ((D) + 1))
#else
#define _GATE_TANH_ROW_(D) _GATE_TANH_STEP_(D)
#endif
    _GATE_TANH_ROW_(1);
    _GATE_TANH_ROW_(2);
    _GATE_TANH_ROW_(3);
    _GATE_TANH_ROW_(4);
    _GATE_TANH_ROW_(5);
    _GATE_TANH_ROW_(6);
#undef _GATE_TANH_ROW_
#undef _GATE_TANH_STEP_
#if T1_LUT2Z_PHALF >= 2
    TTI_SFPNOP;
#endif
    TTI_SFPMUL(p_sfpu::LREG3, 14, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPSTORE(p_sfpu::LREG7, 0, SIG_LUT2_AMOD, 12);
    TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
    TTI_SFPLOAD(p_sfpu::LREG3, 0, SIG_LUT2_AMOD, 14);
#if T1_LUT2Z_PHALF == 3
    TTI_SFPNOP;
#endif
    TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG3, p_sfpu::LREG7, 0);
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG7, 0, SIG_LUT2_AMOD, 14);
}

#if defined(TRISC_PACK) && (defined(T1_PSIG) || defined(T2_PSIG) || (defined(GATE_LUT2) && defined(GATE_PACK_THREAD)))
template <uint32_t NTILES = 1>
ALWI void _sig_lut2_tiles_pack_nostall_(uint32_t idst0) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(idst0);
#ifndef ARCH_BLACKHOLE
    math::set_addr_mod_base();
#endif
    TTI_STALLWAIT(p_stall::STALL_SFPU, SIG_PACK_STALL);
#pragma GCC unroll 0
    for (uint32_t f = 0; f < 4 * NTILES; ++f) {
        _sig_lut2_rows_<8>();
        math::inc_dst_addr<8>();
        math::inc_dst_addr<8>();
    }
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
#ifndef ARCH_BLACKHOLE
    math::clear_addr_mod_base();
#endif
    math::clear_dst_reg_addr();
}

template <uint32_t GAP, uint32_t NTILES = 2>
ALWI void _gate_lut2z_tiles_pack_nostall_(uint32_t ip0) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(ip0);
#ifndef ARCH_BLACKHOLE
    math::set_addr_mod_base();
#endif
    TTI_STALLWAIT(p_stall::STALL_SFPU, SIG_PACK_STALL);
#pragma GCC unroll 0
    for (uint32_t f = 0; f < 4 * NTILES; ++f) {
#if defined(T1_LUT2Z_PHALF) && T1_LUT2Z_PHALF
        _gate_lut2z_tanh_rows_<GAP, 8>();
#else
        _gate_lut2z_rows_<GAP, 8>();
#endif
        math::inc_dst_addr<8>();
        math::inc_dst_addr<8>();
    }
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
#ifndef ARCH_BLACKHOLE
    math::clear_addr_mod_base();
#endif
    math::clear_dst_reg_addr();
}
#endif

}  // namespace sfpu
}  // namespace ckernel
#endif

ALWI void sigmoid_lut2_init() {
    MATH((ckernel::sfpu::_sig_lut2_init_()));
}

ALWI void sigmoid_lut2_tile_noinit(uint32_t idst) {
    // _llk_math_eltwise_unary_sfpu_params_ calls _llk_math_eltwise_unary_sfpu_start_/_done_,
    // which already set/clear addr_mod_base on WH B0 so SIG_LUT2_AMOD (ADDR_MOD_3) maps to ADDR_MOD_7.
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_sig_lut2_rows_<8>(); }, idst, (int)VectorMode::RC)));
}

ALWI void gate_lut2z60_init() {
    MATH((ckernel::sfpu::_sig_lut2z60_init_()));
}

template <uint32_t GAP>
ALWI void gate_lut2z_tile(uint32_t idst) {
    // _llk_math_eltwise_unary_sfpu_params_ sets/clears addr_mod_base on WH B0 so SIG_LUT2_AMOD maps to ADDR_MOD_7.
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_gate_lut2z_rows_<GAP, 8>(); },
        idst, (int)VectorMode::RC)));
}

#if defined(T1_PSIG) || defined(T2_PSIG) || (defined(GATE_LUT2) && defined(GATE_PACK_THREAD))
ALWI void sigmoid_lut2_init_pack() {
    PACK((ckernel::sfpu::_sig_lut2_init_()));
}

template <uint32_t NTILES = 1>
ALWI void sigmoid_lut2_tiles_pack_nostall(uint32_t idst0) {
    PACK((ckernel::sfpu::_sig_lut2_tiles_pack_nostall_<NTILES>(idst0)));
}

ALWI void gate_lut2z60_init_pack() {
#if defined(T1_LUT2Z_PHALF) && T1_LUT2Z_PHALF
    PACK((ckernel::sfpu::_sig_lut2z60_tanh_init_()));
#else
    PACK((ckernel::sfpu::_sig_lut2z60_init_()));
#endif
}

template <uint32_t GAP, uint32_t NTILES = 2>
ALWI void gate_lut2z_tiles_pack_nostall(uint32_t ip0) {
    PACK((ckernel::sfpu::_gate_lut2z_tiles_pack_nostall_<GAP, NTILES>(ip0)));
}
#endif
