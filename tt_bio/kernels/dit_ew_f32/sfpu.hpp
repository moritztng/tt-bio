// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Shared fp32-DST minimax-exp + Newton reciprocal + RNE bf16 SFPU helpers for dit_ew_f32 and
// sdpa_generic's DIT_GATE_FUSED epilogue (single source of truth so both are bit-identical).
#pragma once

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

inline void _dit_ew_sfpu_init_() {
    sfpi::vConstFloatPrgm0 = -1.4426950408889634f;  // -log2(e)
    sfpi::vConstFloatPrgm1 = 0.693123937f;
    sfpi::vConstFloatPrgm2 = 0.240241066f;
}

sfpi_inline sfpi::vFloat _dit_ew_mad_(sfpi::vFloat a, sfpi::vFloat b, sfpi::vFloat c) {
    return __builtin_rvtt_sfpmad(a.get(), b.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
}

template <uint32_t GOFF, uint32_t NEWTON>
__attribute__((always_inline)) inline void _dit_exp_inv1pe_pair_(
    sfpi::vFloat &e0, sfpi::vFloat &e1, sfpi::vFloat &y0, sfpi::vFloat &y1) {
    sfpi::vFloat z0 = sfpi::setsgn(sfpi::vFloat(sfpi::dst_reg[GOFF]), 0) * sfpi::vConstFloatPrgm0;
    sfpi::vFloat z1 = sfpi::setsgn(sfpi::vFloat(sfpi::dst_reg[GOFF + 1]), 0) * sfpi::vConstFloatPrgm0;
    sfpi::vFloat lo0 = -126.0f, lo1 = -126.0f;
    sfpi::vec_min_max(lo0, z0);
    sfpi::vec_min_max(lo1, z1);
    const sfpi::vFloat c231 = 12582912.0f;
    sfpi::vFloat t0 = z0 + c231;
    sfpi::vFloat t1 = z1 + c231;
    sfpi::vFloat q0 = _dit_ew_mad_(t0, sfpi::vConstNeg1, c231);
    sfpi::vFloat q1 = _dit_ew_mad_(t1, sfpi::vConstNeg1, c231);
    sfpi::vFloat r0 = z0 + q0;
    sfpi::vFloat r1 = z1 + q1;
    sfpi::vInt k0 = sfpi::reinterpret<sfpi::vInt>(t0) << 23;
    sfpi::vInt k1 = sfpi::reinterpret<sfpi::vInt>(t1) << 23;
    sfpi::vFloat c4 = 0.00958251953f, c3 = 0.0559082031f;
    sfpi::vFloat p0 = _dit_ew_mad_(c4, r0, c3);
    sfpi::vFloat p1 = _dit_ew_mad_(c4, r1, c3);
    p0 = p0 * r0 + sfpi::vConstFloatPrgm2;
    p1 = p1 * r1 + sfpi::vConstFloatPrgm2;
    p0 = p0 * r0 + sfpi::vConstFloatPrgm1;
    p1 = p1 * r1 + sfpi::vConstFloatPrgm1;
    p0 = p0 * r0 + sfpi::vConst1;
    p1 = p1 * r1 + sfpi::vConst1;
    e0 = sfpi::reinterpret<sfpi::vFloat>(sfpi::reinterpret<sfpi::vInt>(p0) + k0);
    e1 = sfpi::reinterpret<sfpi::vFloat>(sfpi::reinterpret<sfpi::vInt>(p1) + k1);
    sfpi::vFloat s2 = 0.322265625f, s1 = -0.80859375f;
    y0 = _dit_ew_mad_(s2, e0, s1);
    y1 = _dit_ew_mad_(s2, e1, s1);
    sfpi::vFloat s0 = 0.98828125f;
    y0 = _dit_ew_mad_(y0, e0, s0);
    y1 = _dit_ew_mad_(y1, e1, s0);
    sfpi::vFloat n0 = e0 * sfpi::vConstNeg1 + sfpi::vConstNeg1;
    sfpi::vFloat n1 = e1 * sfpi::vConstNeg1 + sfpi::vConstNeg1;
#pragma GCC unroll 2
    for (uint32_t i = 0; i < NEWTON; i++) {
        sfpi::vFloat u0 = n0 * y0 + sfpi::vConst1;
        sfpi::vFloat u1 = n1 * y1 + sfpi::vConst1;
        y0 = y0 * u0 + y0;
        y1 = y1 * u1 + y1;
    }
}

template <uint32_t OP_KIND, uint32_t GOFF, uint32_t NEWTON, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _dit_ew_rows_() {
    // OP_KIND: 0=sigmoid(g), 1=a*sigmoid(g), 2=a*silu(g), 3=(a*b)*silu(g) (b at dst+32)
    static_assert(ITERATIONS % 2 == 0);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; d++) {
        sfpi::vFloat e0, e1, y0, y1;
        _dit_exp_inv1pe_pair_<GOFF, NEWTON>(e0, e1, y0, y1);
        sfpi::vFloat g0 = sfpi::dst_reg[GOFF];
        sfpi::vFloat g1 = sfpi::dst_reg[GOFF + 1];
        v_if (g0 < 0.0f) { y0 = y0 * e0; }
        v_endif;
        v_if (g1 < 0.0f) { y1 = y1 * e1; }
        v_endif;
        sfpi::vFloat o0 = y0;
        sfpi::vFloat o1 = y1;
        if constexpr (OP_KIND >= 2) {
            o0 = g0 * o0;
            o1 = g1 * o1;
        }
        if constexpr (OP_KIND == 3) {
            sfpi::vFloat ab0 = sfpi::vFloat(sfpi::dst_reg[0]) * sfpi::vFloat(sfpi::dst_reg[32]);
            sfpi::vFloat ab1 = sfpi::vFloat(sfpi::dst_reg[1]) * sfpi::vFloat(sfpi::dst_reg[33]);
            o0 = ab0 * o0;
            o1 = ab1 * o1;
        } else if constexpr (OP_KIND >= 1) {
            o0 = sfpi::vFloat(sfpi::dst_reg[0]) * o0;
            o1 = sfpi::vFloat(sfpi::dst_reg[1]) * o1;
        }
        o0 = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(o0, sfpi::RoundMode::NearestEven));
        o1 = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(o1, sfpi::RoundMode::NearestEven));
        sfpi::dst_reg[0] = o0;
        sfpi::dst_reg[1] = o1;
        sfpi::dst_reg += 2;
    }
}

}  // namespace sfpu
}  // namespace ckernel
#endif

template <uint32_t OP_KIND, uint32_t GAP, uint32_t NEWTON>
ALWI void dit_ew_f32_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_dit_ew_rows_<OP_KIND, GAP * 32, NEWTON>(); },
        idst, (int)VectorMode::RC)));
}

