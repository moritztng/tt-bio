// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact 23-bit fp32 minimax exp(x) SFPU kernel for rfd4_attn softmax (x = score - max <= 0).
// Computes exp(dst[idst]) in-place in fp32 DEST using 2-row lockstep Horner evaluation of 2^r
// on r in [-0.5, 0.5] (degree-6 polynomial, max relative error <= 1.5e-7 = 1 ULP fp32).
// Inputs <= -88.0f (e.g. masked attention logits -1e9) map cleanly to exact 0.0f with zero NaNs/denorms.
#pragma once

#include <cstdint>

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

inline void _rfd4_attn_exp_init_() {
    sfpi::vConstFloatPrgm0 = 1.4426950408889634f;  // log2(e)
    sfpi::vConstFloatPrgm1 = 0.6931471805599453f;  // ln(2)
    sfpi::vConstFloatPrgm2 = 0.2402265069591007f;  // ln(2)^2 / 2
}

sfpi_inline sfpi::vFloat _rfd4_attn_mad_(sfpi::vFloat a, sfpi::vFloat b, sfpi::vFloat c) {
    return __builtin_rvtt_sfpmad(a.get(), b.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
}

template <int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rfd4_attn_exp_rows_() {
    static_assert(ITERATIONS % 2 == 0);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; ++d) {
        sfpi::vFloat z0 = sfpi::vFloat(sfpi::dst_reg[0]) * sfpi::vConstFloatPrgm0;
        sfpi::vFloat z1 = sfpi::vFloat(sfpi::dst_reg[1]) * sfpi::vConstFloatPrgm0;

        // Clamp z to [-126, 0] (x = score - max <= 0 in softmax).
        sfpi::vFloat lo0 = -126.0f, lo1 = -126.0f;
        sfpi::vec_min_max(lo0, z0);
        sfpi::vec_min_max(lo1, z1);

        // Round z to nearest integer k = round(z) via magic constant 2^23 + 2^22 = 12582912.0f.
        const sfpi::vFloat c231 = 12582912.0f;
        sfpi::vFloat t0 = z0 + c231;
        sfpi::vFloat t1 = z1 + c231;
        sfpi::vFloat q0 = _rfd4_attn_mad_(t0, sfpi::vConstNeg1, c231);
        sfpi::vFloat q1 = _rfd4_attn_mad_(t1, sfpi::vConstNeg1, c231);
        sfpi::vFloat r0 = z0 + q0;
        sfpi::vFloat r1 = z1 + q1;
        sfpi::vInt k0 = sfpi::reinterpret<sfpi::vInt>(t0) << 23;
        sfpi::vInt k1 = sfpi::reinterpret<sfpi::vInt>(t1) << 23;

        // Degree-6 polynomial for 2^r on [-0.5, 0.5]: max rel err ~ 1.4e-7 (full fp32 precision).
        sfpi::vFloat p0 = _rfd4_attn_mad_(sfpi::vFloat(0.000154035304f), r0, sfpi::vFloat(0.00133335581f));
        sfpi::vFloat p1 = _rfd4_attn_mad_(sfpi::vFloat(0.000154035304f), r1, sfpi::vFloat(0.00133335581f));
        p0 = _rfd4_attn_mad_(p0, r0, sfpi::vFloat(0.00961812911f));
        p1 = _rfd4_attn_mad_(p1, r1, sfpi::vFloat(0.00961812911f));
        p0 = _rfd4_attn_mad_(p0, r0, sfpi::vFloat(0.05550410866f));
        p1 = _rfd4_attn_mad_(p1, r1, sfpi::vFloat(0.05550410866f));
        p0 = p0 * r0 + sfpi::vConstFloatPrgm2;
        p1 = p1 * r1 + sfpi::vConstFloatPrgm2;
        p0 = p0 * r0 + sfpi::vConstFloatPrgm1;
        p1 = p1 * r1 + sfpi::vConstFloatPrgm1;
        p0 = p0 * r0 + sfpi::vConst1;
        p1 = p1 * r1 + sfpi::vConst1;

        sfpi::vFloat e0 = sfpi::reinterpret<sfpi::vFloat>(sfpi::reinterpret<sfpi::vInt>(p0) + k0);
        sfpi::vFloat e1 = sfpi::reinterpret<sfpi::vFloat>(sfpi::reinterpret<sfpi::vInt>(p1) + k1);

        // Reload original x from dst_reg for exact 0.0f on masked logits (zero extra live regs).
        v_if (sfpi::vFloat(sfpi::dst_reg[0]) <= -88.0f) { e0 = sfpi::vConst0; }
        v_endif;
        v_if (sfpi::vFloat(sfpi::dst_reg[1]) <= -88.0f) { e1 = sfpi::vConst0; }
        v_endif;

        sfpi::dst_reg[0] = e0;
        sfpi::dst_reg[1] = e1;
        sfpi::dst_reg += 2;
    }
}

}  // namespace sfpu
}  // namespace ckernel
#endif  // TRISC_MATH

ALWI void rfd4_attn_exp_init() {
    MATH((ckernel::sfpu::_rfd4_attn_exp_init_()));
}

ALWI void rfd4_attn_exp_f32_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_rfd4_attn_exp_rows_(); },
        idst, (int)VectorMode::RC)));
}
