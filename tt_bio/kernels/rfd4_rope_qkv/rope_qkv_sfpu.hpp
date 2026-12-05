// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// High-throughput inline fp32-DST SFPU helpers for rfd4_rope_qkv kernels:
//   - Zero SFPU program-reinit overhead for RMSNorm reductions, scaling, dx, and NeoX RoPE
//   - 1-acquire in-place NeoX RoPE fwd/bw pairs
//   - Exact 23-bit fp32 degree-6 minimax-exp + 2-step Newton reciprocal sigmoid for
//     merge_heads_gate fwd/bw (max rel err <= 2e-7 fp32, overflow-free on [-inf, +inf])
#pragma once

#include <cstdint>

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

inline void _rqkv_sig_init_() {
    sfpi::vConstFloatPrgm0 = -1.4426950408889634f;  // -log2(e)
    sfpi::vConstFloatPrgm1 = 0.6931471805599453f;   // ln(2)
    sfpi::vConstFloatPrgm2 = 0.2402265069591007f;   // ln(2)^2 / 2
}

sfpi_inline sfpi::vFloat _rqkv_mad_(sfpi::vFloat a, sfpi::vFloat b, sfpi::vFloat c) {
    return __builtin_rvtt_sfpmad(a.get(), b.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
}

// dst[0] = dst[0] * dst[0]
template <int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rqkv_sq_rows_() {
    static_assert(ITERATIONS % 2 == 0);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; ++d) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::dst_reg[0] = x0 * x0;
        sfpi::dst_reg[1] = x1 * x1;
        sfpi::dst_reg += 2;
    }
}

// dst[0] += dst[XOFF] * dst[XOFF]
template <uint32_t XOFF, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rqkv_sq_acc_rows_() {
    static_assert(ITERATIONS % 2 == 0);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; ++d) {
        sfpi::vFloat x0 = sfpi::dst_reg[XOFF];
        sfpi::vFloat x1 = sfpi::dst_reg[XOFF + 1];
        sfpi::vFloat a0 = sfpi::dst_reg[0];
        sfpi::vFloat a1 = sfpi::dst_reg[1];
        sfpi::dst_reg[0] = x0 * x0 + a0;
        sfpi::dst_reg[1] = x1 * x1 + a1;
        sfpi::dst_reg += 2;
    }
}

// dst[0] += dst[BOFF]
template <uint32_t BOFF, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rqkv_add_acc_rows_() {
    static_assert(ITERATIONS % 2 == 0);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; ++d) {
        sfpi::vFloat a0 = sfpi::dst_reg[0];
        sfpi::vFloat a1 = sfpi::dst_reg[1];
        sfpi::vFloat b0 = sfpi::dst_reg[BOFF];
        sfpi::vFloat b1 = sfpi::dst_reg[BOFF + 1];
        sfpi::dst_reg[0] = a0 + b0;
        sfpi::dst_reg[1] = a1 + b1;
        sfpi::dst_reg += 2;
    }
}

// dst[0] += dst[AOFF] * dst[BOFF]
template <uint32_t AOFF, uint32_t BOFF, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rqkv_fma_acc_rows_() {
    static_assert(ITERATIONS % 2 == 0);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; ++d) {
        sfpi::vFloat a0 = sfpi::dst_reg[AOFF];
        sfpi::vFloat b0 = sfpi::dst_reg[BOFF];
        sfpi::vFloat acc0 = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = a0 * b0 + acc0;
        sfpi::vFloat a1 = sfpi::dst_reg[AOFF + 1];
        sfpi::vFloat b1 = sfpi::dst_reg[BOFF + 1];
        sfpi::vFloat acc1 = sfpi::dst_reg[1];
        sfpi::dst_reg[1] = a1 * b1 + acc1;
        sfpi::dst_reg += 2;
    }
}

// dst[0] = dst[0] * dst[BOFF] (optional RNE bf16 round)
template <uint32_t BOFF, bool RNE_BF16 = false, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rqkv_mul_rows_() {
    static_assert(ITERATIONS % 2 == 0);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; ++d) {
        sfpi::vFloat a0 = sfpi::dst_reg[0];
        sfpi::vFloat a1 = sfpi::dst_reg[1];
        sfpi::vFloat b0 = sfpi::dst_reg[BOFF];
        sfpi::vFloat b1 = sfpi::dst_reg[BOFF + 1];
        sfpi::vFloat o0 = a0 * b0;
        sfpi::vFloat o1 = a1 * b1;
        if constexpr (RNE_BF16) {
            o0 = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(o0, sfpi::RoundMode::NearestEven));
            o1 = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(o1, sfpi::RoundMode::NearestEven));
        }
        sfpi::dst_reg[0] = o0;
        sfpi::dst_reg[1] = o1;
        sfpi::dst_reg += 2;
    }
}

// dst[BOFF] = dst[0] * dst[BOFF] (preserves dst[0])
template <uint32_t BOFF, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rqkv_mul_into_b_rows_() {
    static_assert(ITERATIONS % 2 == 0);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; ++d) {
        sfpi::vFloat a0 = sfpi::dst_reg[0];
        sfpi::vFloat a1 = sfpi::dst_reg[1];
        sfpi::vFloat b0 = sfpi::dst_reg[BOFF];
        sfpi::vFloat b1 = sfpi::dst_reg[BOFF + 1];
        sfpi::dst_reg[BOFF] = a0 * b0;
        sfpi::dst_reg[BOFF + 1] = a1 * b1;
        sfpi::dst_reg += 2;
    }
}

// dst[0] = (dst[0] - dst[NOFF] * dst[BOFF]) * dst[ROFF]
template <uint32_t NOFF, uint32_t BOFF, uint32_t ROFF, bool RNE_BF16 = false, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rqkv_rmsnorm_dx_rows_() {
    static_assert(ITERATIONS % 2 == 0);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat gg = sfpi::dst_reg[0];
        sfpi::vFloat nm = sfpi::dst_reg[NOFF];
        sfpi::vFloat bv = sfpi::dst_reg[BOFF];
        sfpi::vFloat rv = sfpi::dst_reg[ROFF];
        sfpi::vFloat dx = (gg - nm * bv) * rv;
        if constexpr (RNE_BF16) {
            dx = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(dx, sfpi::RoundMode::NearestEven));
        }
        sfpi::dst_reg[0] = dx;
        sfpi::dst_reg += 1;
    }
}

// In-place NeoX RoPE forward/backward on dst[0]=a, dst[32]=b, dst[64]=cos, dst[96]=sin:
//   FWD (IS_BW=false): y0 = a*cos - b*sin, y1 = b*cos + a*sin
//   BW  (IS_BW=true):  y0 = a*cos + b*sin, y1 = b*cos - a*sin
template <bool IS_BW, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rqkv_rope_pair_rows_() {
    constexpr uint32_t X1OFF = 32;
    constexpr uint32_t COFF = 64;
    constexpr uint32_t SOFF = 96;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat b = sfpi::dst_reg[X1OFF];
        sfpi::vFloat c = sfpi::dst_reg[COFF];
        sfpi::vFloat s = sfpi::dst_reg[SOFF];
        sfpi::vFloat y0, y1;
        if constexpr (!IS_BW) {
            y0 = a * c - b * s;
            y1 = b * c + a * s;
        } else {
            y0 = a * c + b * s;
            y1 = b * c - a * s;
        }
        sfpi::dst_reg[0] = y0;
        sfpi::dst_reg[X1OFF] = y1;
        sfpi::dst_reg += 1;
    }
}

// Exact 23-bit fp32 degree-6 minimax exp(-|g|) and 1/(1 + exp(-|g|)) for 1 row.
// Uses <= 5 live LREGs (no GCC 15 SFPI reload ICE), overflow-free over all finite floats.
template <uint32_t GOFF>
__attribute__((always_inline)) inline void _rqkv_exp_inv1pe_one_(sfpi::vFloat &e, sfpi::vFloat &y) {
    sfpi::vFloat z = sfpi::setsgn(sfpi::vFloat(sfpi::dst_reg[GOFF]), 0) * sfpi::vConstFloatPrgm0;
    sfpi::vFloat lo = -126.0f;
    sfpi::vec_min_max(lo, z);
    const sfpi::vFloat c231 = 12582912.0f;
    sfpi::vFloat t = z + c231;
    sfpi::vFloat q = _rqkv_mad_(t, sfpi::vConstNeg1, c231);
    sfpi::vFloat r = z + q;
    sfpi::vInt k = sfpi::reinterpret<sfpi::vInt>(t) << 23;
    // Degree-6 polynomial for 2^r on [-0.5, 0.5]: max rel err <= 1.5e-7 (23-bit fp32)
    sfpi::vFloat p = _rqkv_mad_(sfpi::vFloat(0.000154035304f), r, sfpi::vFloat(0.00133335581f));
    p = _rqkv_mad_(p, r, sfpi::vFloat(0.00961812911f));
    p = _rqkv_mad_(p, r, sfpi::vFloat(0.05550410866f));
    p = p * r + sfpi::vConstFloatPrgm2;
    p = p * r + sfpi::vConstFloatPrgm1;
    p = p * r + sfpi::vConst1;
    e = sfpi::reinterpret<sfpi::vFloat>(sfpi::reinterpret<sfpi::vInt>(p) + k);
    // Exact 0 for |g| >= 88.0f
    v_if (sfpi::setsgn(sfpi::vFloat(sfpi::dst_reg[GOFF]), 0) >= 88.0f) { e = sfpi::vConst0; }
    v_endif;
    // Quadratic initial approximation + 2 Newton steps for 1/(1 + e) on e in [0, 1] -> full 24-bit fp32
    y = _rqkv_mad_(sfpi::vFloat(0.322265625f), e, sfpi::vFloat(-0.80859375f));
    y = _rqkv_mad_(y, e, sfpi::vFloat(0.98828125f));
    sfpi::vFloat neg_d = e * sfpi::vConstNeg1 + sfpi::vConstNeg1;
#pragma GCC unroll 2
    for (int i = 0; i < 2; ++i) {
        sfpi::vFloat u = neg_d * y + sfpi::vConst1;
        y = y * u + y;
    }
}

// merge_gate_fwd: dst[0] = dst[0] * sigmoid(dst[GOFF])
template <uint32_t GOFF, bool RNE_BF16, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rqkv_mg_fwd_sig_rows_() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat e, y;
        _rqkv_exp_inv1pe_one_<GOFF>(e, y);
        sfpi::vFloat g = sfpi::dst_reg[GOFF];
        v_if (g < 0.0f) { y = y * e; }
        v_endif;
        sfpi::vFloat out = sfpi::vFloat(sfpi::dst_reg[0]) * y;
        if constexpr (RNE_BF16) {
            out = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(out, sfpi::RoundMode::NearestEven));
        }
        sfpi::dst_reg[0] = out;
        sfpi::dst_reg += 1;
    }
}

// merge_gate_bw (DO_SIGMOID=1): from dst[0]=d, dst[32]=o, dst[64]=g:
//   dst[32] = d * s                 (do)
//   dst[64] = d * o * s * (1 - s)   (dg)
template <bool DO_BF16, bool DG_BF16, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rqkv_mg_bw_sig_rows_() {
    constexpr uint32_t OOFF = 32;
    constexpr uint32_t GOFF = 64;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat e, y;
        _rqkv_exp_inv1pe_one_<GOFF>(e, y);
        sfpi::vFloat g = sfpi::dst_reg[GOFF];
        sfpi::vFloat om = e * y;
        sfpi::vFloat s = y;
        v_if (g < 0.0f) {
            s = om;
            om = y;
        }
        v_endif;
        sfpi::vFloat dv = sfpi::dst_reg[0];
        sfpi::vFloat ov = sfpi::dst_reg[OOFF];
        sfpi::vFloat do_v = dv * s;
        sfpi::vFloat dg_v = (do_v * ov) * om;
        if constexpr (DO_BF16) {
            do_v = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(do_v, sfpi::RoundMode::NearestEven));
        }
        if constexpr (DG_BF16) {
            dg_v = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(dg_v, sfpi::RoundMode::NearestEven));
        }
        sfpi::dst_reg[OOFF] = do_v;
        sfpi::dst_reg[GOFF] = dg_v;
        sfpi::dst_reg += 1;
    }
}

// merge_gate_bw (DO_SIGMOID=0): from dst[0]=d, dst[32]=o, dst[64]=g:
//   dst[32] = d * g   (do)
//   dst[64] = d * o   (dg)
template <bool DO_BF16, bool DG_BF16, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _rqkv_mg_bw_nosig_rows_() {
    constexpr uint32_t OOFF = 32;
    constexpr uint32_t GOFF = 64;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat dv = sfpi::dst_reg[0];
        sfpi::vFloat ov = sfpi::dst_reg[OOFF];
        sfpi::vFloat gv = sfpi::dst_reg[GOFF];
        sfpi::vFloat do_v = dv * gv;
        sfpi::vFloat dg_v = dv * ov;
        if constexpr (DO_BF16) {
            do_v = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(do_v, sfpi::RoundMode::NearestEven));
        }
        if constexpr (DG_BF16) {
            dg_v = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(dg_v, sfpi::RoundMode::NearestEven));
        }
        sfpi::dst_reg[OOFF] = do_v;
        sfpi::dst_reg[GOFF] = dg_v;
        sfpi::dst_reg += 1;
    }
}

}  // namespace sfpu
}  // namespace ckernel
#endif  // TRISC_MATH

ALWI void rqkv_sig_init() {
    MATH((ckernel::sfpu::_rqkv_sig_init_()));
}

ALWI void rqkv_sq_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_rqkv_sq_rows_(); },
        idst, (int)VectorMode::RC)));
}

template <uint32_t X_REL>
ALWI void rqkv_sq_acc_tile(uint32_t idst_acc) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_rqkv_sq_acc_rows_<X_REL * 32>(); },
        idst_acc, (int)VectorMode::RC)));
}

template <uint32_t B_REL>
ALWI void rqkv_add_acc_tile(uint32_t idst_acc) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_rqkv_add_acc_rows_<B_REL * 32>(); },
        idst_acc, (int)VectorMode::RC)));
}

template <uint32_t A_REL, uint32_t B_REL>
ALWI void rqkv_fma_acc_tile(uint32_t idst_acc) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_rqkv_fma_acc_rows_<A_REL * 32, B_REL * 32>(); },
        idst_acc, (int)VectorMode::RC)));
}

template <uint32_t B_REL, bool RNE_BF16 = false>
ALWI void rqkv_mul_tile(uint32_t idst_a) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_rqkv_mul_rows_<B_REL * 32, RNE_BF16>(); },
        idst_a, (int)VectorMode::RC)));
}

template <uint32_t B_REL>
ALWI void rqkv_mul_into_b_tile(uint32_t idst_a) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_rqkv_mul_into_b_rows_<B_REL * 32>(); },
        idst_a, (int)VectorMode::RC)));
}

template <uint32_t N_REL, uint32_t B_REL, uint32_t R_REL, bool RNE_BF16 = false>
ALWI void rqkv_rmsnorm_dx_tile(uint32_t idst_gg) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) {
            ckernel::sfpu::_rqkv_rmsnorm_dx_rows_<N_REL * 32, B_REL * 32, R_REL * 32, RNE_BF16>();
        },
        idst_gg, (int)VectorMode::RC)));
}

template <bool IS_BW>
ALWI void rqkv_rope_pair_tile(uint32_t idst_base) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_rqkv_rope_pair_rows_<IS_BW>(); },
        idst_base, (int)VectorMode::RC)));
}

template <uint32_t G_REL, bool RNE_BF16>
ALWI void rqkv_mg_fwd_sig_tile(uint32_t idst_o) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_rqkv_mg_fwd_sig_rows_<G_REL * 32, RNE_BF16>(); },
        idst_o, (int)VectorMode::RC)));
}

template <bool DO_BF16, bool DG_BF16>
ALWI void rqkv_mg_bw_sig_tile(uint32_t idst_base) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_rqkv_mg_bw_sig_rows_<DO_BF16, DG_BF16>(); },
        idst_base, (int)VectorMode::RC)));
}

template <bool DO_BF16, bool DG_BF16>
ALWI void rqkv_mg_bw_nosig_tile(uint32_t idst_base) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_rqkv_mg_bw_nosig_rows_<DO_BF16, DG_BF16>(); },
        idst_base, (int)VectorMode::RC)));
}
