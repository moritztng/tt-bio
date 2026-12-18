// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fp32-DST SFPU kernels for rms_adaln forward and backward:
//   - rms_adaln_fwd_sfpu_tile(idst):
//       from dst[idst]=xn, dst[idst+1]=g, dst[idst+2]=beta, computes:
//         dst[idst] <- xn * sigmoid(g) + beta  (RNE rounded to bf16)
//   - rms_adaln_bw_sfpu_tile(idst):
//       from dst[idst]=xn, dst[idst+1]=d, dst[idst+2]=g, computes in ONE sigmoid pass:
//         dst[idst+1] <- dxn = d * s
//         dst[idst+2] <- dg  = dxn * xn * (1 - s)  (RNE rounded to bf16)
//         dst[idst+3] <- tmp = dxn * xn
//
// Uses the 32-instruction minimax-exp + 2-step Newton reciprocal (rel err <= 6.5e-6 on [-88, 88]).
#pragma once

#include <cstdint>

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

inline void _rms_adaln_sfpu_init_() {
    sfpi::vConstFloatPrgm0 = -1.4426950408889634f;  // -log2(e)
    sfpi::vConstFloatPrgm1 = 0.693123937f;
    sfpi::vConstFloatPrgm2 = 0.240241066f;
}

sfpi_inline sfpi::vFloat _rms_adaln_mad_(sfpi::vFloat a, sfpi::vFloat b, sfpi::vFloat c) {
    return __builtin_rvtt_sfpmad(a.get(), b.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
}

template <uint32_t GOFF>
__attribute__((always_inline)) inline void _rms_adaln_exp_inv1pe_pair_(
    sfpi::vFloat &e0, sfpi::vFloat &e1, sfpi::vFloat &y0, sfpi::vFloat &y1) {
    sfpi::vFloat z0 = sfpi::setsgn(sfpi::vFloat(sfpi::dst_reg[GOFF]), 0) * sfpi::vConstFloatPrgm0;
    sfpi::vFloat z1 = sfpi::setsgn(sfpi::vFloat(sfpi::dst_reg[GOFF + 1]), 0) * sfpi::vConstFloatPrgm0;
    sfpi::vFloat lo0 = -126.0f, lo1 = -126.0f;
    sfpi::vec_min_max(lo0, z0);
    sfpi::vec_min_max(lo1, z1);
    const sfpi::vFloat c231 = 12582912.0f;
    sfpi::vFloat t0 = z0 + c231;
    sfpi::vFloat t1 = z1 + c231;
    sfpi::vFloat q0 = _rms_adaln_mad_(t0, sfpi::vConstNeg1, c231);
    sfpi::vFloat q1 = _rms_adaln_mad_(t1, sfpi::vConstNeg1, c231);
    sfpi::vFloat r0 = z0 + q0;
    sfpi::vFloat r1 = z1 + q1;
    sfpi::vInt k0 = sfpi::reinterpret<sfpi::vInt>(t0) << 23;
    sfpi::vInt k1 = sfpi::reinterpret<sfpi::vInt>(t1) << 23;
    sfpi::vFloat c4 = 0.00958251953f, c3 = 0.0559082031f;
    sfpi::vFloat p0 = _rms_adaln_mad_(c4, r0, c3);
    sfpi::vFloat p1 = _rms_adaln_mad_(c4, r1, c3);
    p0 = p0 * r0 + sfpi::vConstFloatPrgm2;
    p1 = p1 * r1 + sfpi::vConstFloatPrgm2;
    p0 = p0 * r0 + sfpi::vConstFloatPrgm1;
    p1 = p1 * r1 + sfpi::vConstFloatPrgm1;
    p0 = p0 * r0 + sfpi::vConst1;
    p1 = p1 * r1 + sfpi::vConst1;
    e0 = sfpi::reinterpret<sfpi::vFloat>(sfpi::reinterpret<sfpi::vInt>(p0) + k0);
    e1 = sfpi::reinterpret<sfpi::vFloat>(sfpi::reinterpret<sfpi::vInt>(p1) + k1);
    sfpi::vFloat s2 = 0.322265625f, s1 = -0.80859375f;
    y0 = _rms_adaln_mad_(s2, e0, s1);
    y1 = _rms_adaln_mad_(s2, e1, s1);
    sfpi::vFloat s0 = 0.98828125f;
    y0 = _rms_adaln_mad_(y0, e0, s0);
    y1 = _rms_adaln_mad_(y1, e1, s0);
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

template <bool PRE_SIGMOID = false, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rms_adaln_fwd_rows_() {
    static_assert(ITERATIONS % 2 == 0);
    constexpr uint32_t GOFF = 32;
    constexpr uint32_t BOFF = 64;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; d++) {
        sfpi::vFloat y0, y1;
        if constexpr (PRE_SIGMOID) {
            y0 = sfpi::dst_reg[GOFF];
            y1 = sfpi::dst_reg[GOFF + 1];
        } else {
            sfpi::vFloat e0, e1;
            _rms_adaln_exp_inv1pe_pair_<GOFF>(e0, e1, y0, y1);
            sfpi::vFloat g0 = sfpi::dst_reg[GOFF];
            sfpi::vFloat g1 = sfpi::dst_reg[GOFF + 1];
            v_if (g0 < 0.0f) { y0 = y0 * e0; }
            v_endif;
            v_if (g1 < 0.0f) { y1 = y1 * e1; }
            v_endif;
        }
        sfpi::vFloat xn0 = sfpi::dst_reg[0];
        sfpi::vFloat xn1 = sfpi::dst_reg[1];
        sfpi::vFloat b0 = sfpi::dst_reg[BOFF];
        sfpi::vFloat b1 = sfpi::dst_reg[BOFF + 1];
        sfpi::vFloat o0 = xn0 * y0 + b0;
        sfpi::vFloat o1 = xn1 * y1 + b1;
        o0 = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(o0, sfpi::RoundMode::NearestEven));
        o1 = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(o1, sfpi::RoundMode::NearestEven));
        sfpi::dst_reg[0] = o0;
        sfpi::dst_reg[1] = o1;
        sfpi::dst_reg += 2;
    }
}

template <int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rms_adaln_bw_rows_() {
    static_assert(ITERATIONS % 2 == 0);
    constexpr uint32_t DOFF = 32;
    constexpr uint32_t GOFF = 64;
    constexpr uint32_t TOFF = 96;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; d++) {
        sfpi::vFloat e0, e1, y0, y1;
        _rms_adaln_exp_inv1pe_pair_<GOFF>(e0, e1, y0, y1);
        {
            sfpi::vFloat g0 = sfpi::dst_reg[GOFF];
            sfpi::vFloat om0 = e0 * y0;
            sfpi::vFloat s0 = y0;
            v_if (g0 < 0.0f) {
                s0 = om0;
                om0 = y0;
            }
            v_endif;
            sfpi::vFloat xn0 = sfpi::dst_reg[0];
            sfpi::vFloat d0 = sfpi::dst_reg[DOFF];
            sfpi::vFloat dxn0 = d0 * s0;
            sfpi::vFloat tmp0 = dxn0 * xn0;
            sfpi::vFloat dg0 = tmp0 * om0;
            dg0 = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(dg0, sfpi::RoundMode::NearestEven));
            sfpi::dst_reg[DOFF] = dxn0;
            sfpi::dst_reg[GOFF] = dg0;
            sfpi::dst_reg[TOFF] = tmp0;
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
            sfpi::vFloat xn1 = sfpi::dst_reg[1];
            sfpi::vFloat d1 = sfpi::dst_reg[DOFF + 1];
            sfpi::vFloat dxn1 = d1 * s1;
            sfpi::vFloat tmp1 = dxn1 * xn1;
            sfpi::vFloat dg1 = tmp1 * om1;
            dg1 = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(dg1, sfpi::RoundMode::NearestEven));
            sfpi::dst_reg[DOFF + 1] = dxn1;
            sfpi::dst_reg[GOFF + 1] = dg1;
            sfpi::dst_reg[TOFF + 1] = tmp1;
        }
        sfpi::dst_reg += 2;
    }
}

}  // namespace sfpu
}  // namespace ckernel
#endif  // TRISC_MATH

ALWI void rms_adaln_sfpu_init() {
    MATH((ckernel::sfpu::_rms_adaln_sfpu_init_()));
}

template <bool PRE_SIGMOID = false>
ALWI void rms_adaln_fwd_sfpu_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_rms_adaln_fwd_rows_<PRE_SIGMOID>(); },
        idst, (int)VectorMode::RC)));
}

ALWI void rms_adaln_bw_sfpu_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_rms_adaln_bw_rows_(); },
        idst, (int)VectorMode::RC)));
}
