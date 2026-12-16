// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Blackhole SFPLUTFP32 6-entry TABLE1 piecewise-linear sigmoid(x) = 0.5 + sign(x) * h(|0.5 * x|).
// TABLE1 breakpoints on |u| = |0.5 * x|: [0, 0.5, 1.0, 1.5, 2.0, 3.0, inf] (|x| up to 6.0, saturated beyond).
// Exact at x = 0 (B0 = 0), odd-symmetric around 0.5, max |err| = 0.00582, N(0,2) rms = 0.00316.
// Software-pipelined 5 SFPU instructions/row (~172 SFPU cycles/tile vs 720 for degree-8 sigmoid_poly).
#pragma once

#if defined(TRISC_MATH) || (defined(TRISC_PACK) && (defined(T1_PSIG) || defined(T2_PSIG)))
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

ALWI void _sig_lut2_load_imm32_(uint32_t dest, uint32_t val) {
    TT_SFPLOADI(dest, 10, val & 0xFFFFu);
    TT_SFPLOADI(dest, 8, (val >> 16) & 0xFFFFu);
}

// SIGLUT2_MODE: 0=s=0.50 legacy, 1=s=0.615 (for bp4=3.0), 2=s=0.650 (for bp4=4.0).
#ifndef SIGLUT2_MODE
#define SIGLUT2_MODE 2
#endif

ALWI void _sig_lut2_init_() {
    sfpi::vConstFloatPrgm0 = 0.5f;   // LREG12
    sfpi::vConstFloatPrgm1 = 1.0f;   // LREG13
#if SIGLUT2_MODE == 1
    sfpi::vConstFloatPrgm2 = 0.615f; // LREG14 (bp4=3.0 minimax: max_err=0.00391, rms_N02=0.00212)
    _sig_lut2_load_imm32_(0, 0x34923640u);  // A0=0.3906 (0x3640), A1=0.2856 (0x3492)
    _sig_lut2_load_imm32_(4, 0x2AE47C00u);  // B0=0.0    (0x7C00), B1=0.0538 (0x2AE4)
    _sig_lut2_load_imm32_(1, 0x2D7E3162u);  // A2=0.1682 (0x3162), A3=0.0858 (0x2D7E)
    _sig_lut2_load_imm32_(5, 0x34B03176u);  // B2=0.1707 (0x3176), B3=0.2930 (0x34B0)
    _sig_lut2_load_imm32_(2, 0x7C002798u);  // A4=0.0297 (0x2798), A5=0.0    (0x7C00)
    _sig_lut2_load_imm32_(6, 0x37F13680u);  // B4=0.4062 (0x3680), B5=0.4963 (0x37F1)
#elif SIGLUT2_MODE == 2
    sfpi::vConstFloatPrgm2 = 0.65f;  // LREG14 (bp4=4.0 minimax: max_err=0.00704, rms_N01=0.00190, rms_N02=0.00245)
    _sig_lut2_load_imm32_(0, 0x347A35F0u);  // A0=0.3711 (0x35F0), A1=0.2798 (0x347A)
    _sig_lut2_load_imm32_(4, 0x2A017C00u);  // B0=0.0    (0x7C00), B1=0.0469 (0x2A01)
    _sig_lut2_load_imm32_(1, 0x2DF33185u);  // A2=0.1725 (0x3185), A3=0.0929 (0x2DF3)
    _sig_lut2_load_imm32_(5, 0x345A30ECu);  // B2=0.1538 (0x30EC), B3=0.2720 (0x345A)
    _sig_lut2_load_imm32_(2, 0x7C002560u);  // A4=0.0210 (0x2560), A5=0.0    (0x7C00)
    _sig_lut2_load_imm32_(6, 0x37FC36BCu);  // B4=0.4209 (0x36BC), B5=0.4990 (0x37FC)
#else
    sfpi::vConstFloatPrgm2 = 0.5f;   // LREG14
    // Minimax fp16 coefficients for h(|u|) = sigmoid(2|u|) - 0.5 on TABLE1 bins [0, 0.5, 1, 1.5, 2, 3, inf].
    // B0 = 0 (0x7C00) for exact continuity at x = 0; A5 = 0 (0x7C00), B5 = 0.49878 (0x37FB) for |x| >= 6.
    _sig_lut2_load_imm32_(0, 0x34CB378Cu);  // A0=0.4717 (0x378C), A1=0.2996 (0x34CB)
    _sig_lut2_load_imm32_(4, 0x2D937C00u);  // B0=0.0    (0x7C00), B1=0.0871 (0x2D93)
    _sig_lut2_load_imm32_(1, 0x2B893098u);  // A2=0.1436 (0x3098), A3=0.0589 (0x2B89)
    _sig_lut2_load_imm32_(5, 0x35DB33B6u);  // B2=0.2410 (0x33B6), B3=0.3660 (0x35DB)
    _sig_lut2_load_imm32_(2, 0x7C0023EDu);  // A4=0.0155 (0x23ED), A5=0.0    (0x7C00)
    _sig_lut2_load_imm32_(6, 0x37FB373Fu);  // B4=0.4529 (0x373F), B5=0.4988 (0x37FB)
#endif
}

template <int ITERATIONS = 8>
__attribute__((always_inline)) inline void _sig_lut2_rows_() {
    static_assert(ITERATIONS == 8);
    // Software-pipelined across 8 rows (L3 carries row d+1 while L7 finishes row d) so every RAW has >= 2 cycles.
    // LREG14 holds the optimal scale s; SFPMUL fills the mandatory SFPMAD->SFPSTORE delay slot at 0 cycle cost.
    TTI_SFPLOAD(p_sfpu::LREG3, 0, ADDR_MOD_7, 0);
    TTI_SFPMUL(p_sfpu::LREG3, 14, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPNOP;
    TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
#define _SIG_LUT2_STEP_(D)                                                          \
    TTI_SFPLOAD(p_sfpu::LREG3, 0, ADDR_MOD_7, 2 * ((D) + 1));                       \
    TTI_SFPMAD(p_sfpu::LREG7, 13, 12, p_sfpu::LREG7, 0);                            \
    TTI_SFPMUL(p_sfpu::LREG3, 14, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);              \
    TTI_SFPSTORE(p_sfpu::LREG7, 0, ADDR_MOD_7, 2 * (D));                            \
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
    TTI_SFPSTORE(p_sfpu::LREG7, 0, ADDR_MOD_7, 14);
}

#if defined(TRISC_PACK) && (defined(T1_PSIG) || defined(T2_PSIG))
template <uint32_t NTILES = 1>
ALWI void _sig_lut2_tiles_pack_nostall_(uint32_t idst0) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(idst0);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::CFGEXU);
#pragma GCC unroll 0
    for (uint32_t f = 0; f < 4 * NTILES; ++f) {
        _sig_lut2_rows_<8>();
        math::inc_dst_addr<8>();
        math::inc_dst_addr<8>();
    }
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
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
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_sig_lut2_rows_<8>(); }, idst, (int)VectorMode::RC)));
}

#if defined(T1_PSIG) || defined(T2_PSIG)
ALWI void sigmoid_lut2_init_pack() {
    PACK((ckernel::sfpu::_sig_lut2_init_()));
}

template <uint32_t NTILES = 1>
ALWI void sigmoid_lut2_tiles_pack_nostall(uint32_t idst0) {
    PACK((ckernel::sfpu::_sig_lut2_tiles_pack_nostall_<NTILES>(idst0)));
}
#endif
