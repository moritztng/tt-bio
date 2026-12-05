// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fp32-DST SFPU kernels for RFD4 SwiGLU forward and backward:
//   - swiglu_fwd_f32_tile<GAP, RNE_BF16>(idst):
//       dst[idst] <- dst[idst] * silu(dst[idst + GAP])
//   - swiglu_bw_f32_tile<RNE_BF16>(idst):
//       from dst[idst]=d, dst[idst+1]=a, dst[idst+2]=g, computes in ONE sigmoid pass:
//         dst[idst]     <- d * silu(g)            (da)
//         dst[idst + 1] <- d * a * dsilu(g)       (dg)
//
// Uses the same 32-instruction minimax-exp + 2-step Newton reciprocal as silu_f32
// (relative error <= 6.5e-6 over [-88, 88]) with a cancellation-free dsilu formula:
//   e = exp(-|g|), y = 1 / (1 + e)
//   for g >= 0: s = y,     1 - s = e * y
//   for g <  0: s = e * y, 1 - s = y
//   silu  = g * s
//   dsilu = s + silu * (1 - s)
#pragma once

#include <cstdint>

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

inline void _rfd4_swiglu_sfpu_init_() {
    sfpi::vConstFloatPrgm0 = -1.4426950408889634f;  // -log2(e)
    sfpi::vConstFloatPrgm1 = 0.693123937f;
    sfpi::vConstFloatPrgm2 = 0.240241066f;
}

sfpi_inline sfpi::vFloat _rfd4_swiglu_mad_(sfpi::vFloat a, sfpi::vFloat b, sfpi::vFloat c) {
    return __builtin_rvtt_sfpmad(a.get(), b.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
}

// Compute e = exp(-|g|) and y = 1 / (1 + e) for two adjacent SFPU rows in lockstep.
template <uint32_t GOFF>
__attribute__((always_inline)) inline void _rfd4_exp_inv1pe_pair_(
    sfpi::vFloat &e0, sfpi::vFloat &e1, sfpi::vFloat &y0, sfpi::vFloat &y1) {
    sfpi::vFloat z0 = sfpi::setsgn(sfpi::vFloat(sfpi::dst_reg[GOFF]), 0) * sfpi::vConstFloatPrgm0;
    sfpi::vFloat z1 = sfpi::setsgn(sfpi::vFloat(sfpi::dst_reg[GOFF + 1]), 0) * sfpi::vConstFloatPrgm0;
    sfpi::vFloat lo0 = -126.0f, lo1 = -126.0f;
    sfpi::vec_min_max(lo0, z0);
    sfpi::vec_min_max(lo1, z1);
    const sfpi::vFloat c231 = 12582912.0f;
    sfpi::vFloat t0 = z0 + c231;
    sfpi::vFloat t1 = z1 + c231;
    sfpi::vFloat q0 = _rfd4_swiglu_mad_(t0, sfpi::vConstNeg1, c231);
    sfpi::vFloat q1 = _rfd4_swiglu_mad_(t1, sfpi::vConstNeg1, c231);
    sfpi::vFloat r0 = z0 + q0;
    sfpi::vFloat r1 = z1 + q1;
    sfpi::vInt k0 = sfpi::reinterpret<sfpi::vInt>(t0) << 23;
    sfpi::vInt k1 = sfpi::reinterpret<sfpi::vInt>(t1) << 23;
    sfpi::vFloat c4 = 0.00958251953f, c3 = 0.0559082031f;
    sfpi::vFloat p0 = _rfd4_swiglu_mad_(c4, r0, c3);
    sfpi::vFloat p1 = _rfd4_swiglu_mad_(c4, r1, c3);
    p0 = p0 * r0 + sfpi::vConstFloatPrgm2;
    p1 = p1 * r1 + sfpi::vConstFloatPrgm2;
    p0 = p0 * r0 + sfpi::vConstFloatPrgm1;
    p1 = p1 * r1 + sfpi::vConstFloatPrgm1;
    p0 = p0 * r0 + sfpi::vConst1;
    p1 = p1 * r1 + sfpi::vConst1;
    e0 = sfpi::reinterpret<sfpi::vFloat>(sfpi::reinterpret<sfpi::vInt>(p0) + k0);
    e1 = sfpi::reinterpret<sfpi::vFloat>(sfpi::reinterpret<sfpi::vInt>(p1) + k1);
    sfpi::vFloat s2 = 0.322265625f, s1 = -0.80859375f;
    y0 = _rfd4_swiglu_mad_(s2, e0, s1);
    y1 = _rfd4_swiglu_mad_(s2, e1, s1);
    sfpi::vFloat s0 = 0.98828125f;
    y0 = _rfd4_swiglu_mad_(y0, e0, s0);
    y1 = _rfd4_swiglu_mad_(y1, e1, s0);
    sfpi::vFloat n0 = e0 * sfpi::vConstNeg1 + sfpi::vConstNeg1;
    sfpi::vFloat n1 = e1 * sfpi::vConstNeg1 + sfpi::vConstNeg1;
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        sfpi::vFloat u0 = n0 * y0 + sfpi::vConst1;
        sfpi::vFloat u1 = n1 * y1 + sfpi::vConst1;
        y0 = y0 * u0 + y0;
        y1 = y1 * u1 + y1;
    }
}

template <uint32_t GOFF, bool RNE_BF16, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rfd4_swiglu_fwd_rows_() {
    static_assert(ITERATIONS % 2 == 0);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; d++) {
        sfpi::vFloat e0, e1, y0, y1;
        _rfd4_exp_inv1pe_pair_<GOFF>(e0, e1, y0, y1);
        sfpi::vFloat g0 = sfpi::dst_reg[GOFF];
        sfpi::vFloat g1 = sfpi::dst_reg[GOFF + 1];
        v_if (g0 < 0.0f) { y0 = y0 * e0; }
        v_endif;
        v_if (g1 < 0.0f) { y1 = y1 * e1; }
        v_endif;
        sfpi::vFloat silu0 = g0 * y0;
        sfpi::vFloat silu1 = g1 * y1;
        sfpi::vFloat a0 = sfpi::dst_reg[0];
        sfpi::vFloat a1 = sfpi::dst_reg[1];
        sfpi::vFloat o0 = a0 * silu0;
        sfpi::vFloat o1 = a1 * silu1;
        if constexpr (RNE_BF16) {
            o0 = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(o0, sfpi::RoundMode::NearestEven));
            o1 = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(o1, sfpi::RoundMode::NearestEven));
        }
        sfpi::dst_reg[0] = o0;
        sfpi::dst_reg[1] = o1;
        sfpi::dst_reg += 2;
    }
}

template <bool RNE_BF16, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rfd4_swiglu_bw_rows_() {
    static_assert(ITERATIONS % 2 == 0);
    constexpr uint32_t AOFF = 32;
    constexpr uint32_t GOFF = 64;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; d++) {
        sfpi::vFloat e0, e1, y0, y1;
        _rfd4_exp_inv1pe_pair_<GOFF>(e0, e1, y0, y1);
        {
            sfpi::vFloat g0 = sfpi::dst_reg[GOFF];
            sfpi::vFloat om0 = e0 * y0;
            sfpi::vFloat s0 = y0;
            v_if (g0 < 0.0f) {
                s0 = om0;
                om0 = y0;
            }
            v_endif;
            sfpi::vFloat silu0 = g0 * s0;
            sfpi::vFloat dsilu0 = silu0 * om0 + s0;
            sfpi::vFloat d0 = sfpi::dst_reg[0];
            sfpi::vFloat a0 = sfpi::dst_reg[AOFF];
            sfpi::vFloat da0 = d0 * silu0;
            sfpi::vFloat dg0 = (d0 * a0) * dsilu0;
            if constexpr (RNE_BF16) {
                da0 = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(da0, sfpi::RoundMode::NearestEven));
                dg0 = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(dg0, sfpi::RoundMode::NearestEven));
            }
            sfpi::dst_reg[0] = da0;
            sfpi::dst_reg[AOFF] = dg0;
        }
        {
            sfpi::vFloat g1 = sfpi::dst_reg[GOFF + 1];
            sfpi::vFloat om1 = e1 * y1;
            sfpi::vFloat s1 = y1;
            v_if (g1 < 0.0f) {
                s1 = om1;
                om1 = y1;
            }
            v_endif;
            sfpi::vFloat silu1 = g1 * s1;
            sfpi::vFloat dsilu1 = silu1 * om1 + s1;
            sfpi::vFloat d1 = sfpi::dst_reg[1];
            sfpi::vFloat a1 = sfpi::dst_reg[AOFF + 1];
            sfpi::vFloat da1 = d1 * silu1;
            sfpi::vFloat dg1 = (d1 * a1) * dsilu1;
            if constexpr (RNE_BF16) {
                da1 = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(da1, sfpi::RoundMode::NearestEven));
                dg1 = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(dg1, sfpi::RoundMode::NearestEven));
            }
            sfpi::dst_reg[1] = da1;
            sfpi::dst_reg[AOFF + 1] = dg1;
        }
        sfpi::dst_reg += 2;
    }
}

}  // namespace sfpu
}  // namespace ckernel
#endif  // TRISC_MATH

ALWI void rfd4_swiglu_sfpu_init() {
    MATH((ckernel::sfpu::_rfd4_swiglu_sfpu_init_()));
}

template <uint32_t GAP, bool RNE_BF16>
ALWI void rfd4_swiglu_fwd_f32_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_rfd4_swiglu_fwd_rows_<GAP * 32, RNE_BF16>(); },
        idst, (int)VectorMode::RC)));
}

template <bool RNE_BF16>
ALWI void rfd4_swiglu_bw_f32_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_rfd4_swiglu_bw_rows_<RNE_BF16>(); },
        idst, (int)VectorMode::RC)));
}
