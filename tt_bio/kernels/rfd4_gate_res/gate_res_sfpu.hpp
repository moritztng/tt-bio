// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fp32-DST SFPU helpers for rfd4_gate_res forward & backward (v2).
// Replaces 5 serial SFPU passes in fwd and 9 serial SFPU passes in bw with single fused passes
// using exact 23-bit degree-6 minimax-exp + 2-step Newton reciprocal sigmoid (rel err <= 2e-7
// fp32, overflow-free over [-inf, +inf], <= 5 live LREGs).
#pragma once

#include <cstdint>

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

inline void _gr_sfpu_init_() {
    sfpi::vConstFloatPrgm0 = -1.4426950408889634f;  // -log2(e)
    sfpi::vConstFloatPrgm1 = 0.6931471805599453f;   // ln(2)
    sfpi::vConstFloatPrgm2 = 0.2402265069591007f;   // ln(2)^2 / 2
}

sfpi_inline sfpi::vFloat _gr_mad_(sfpi::vFloat a, sfpi::vFloat b, sfpi::vFloat c) {
    return __builtin_rvtt_sfpmad(a.get(), b.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
}

// Store exact RNE-rounded bf16 (as zero-low-16-bit fp32) into dst_reg[SLOT].
// Uses exact integer ties-to-even (matching rne_bf16_in_place) rather than float_to_fp16b.
template <uint32_t SLOT>
__attribute__((always_inline)) inline void _gr_store_rne_bf16_(sfpi::vFloat x) {
#ifdef ARCH_BLACKHOLE
    sfpi::vInt v = sfpi::reinterpret<sfpi::vInt>(x);
    sfpi::vInt lsb = (v >> 16) & 1;
    v = v + 0x7fff + lsb;
    sfpi::dst_reg[SLOT] = v & static_cast<int>(0xFFFF0000);
#else
    sfpi::dst_reg[SLOT] = x;
    sfpi::vInt v = sfpi::dst_reg[SLOT];
    sfpi::vInt lsb = (v >> 16) & 1;
    v = v + 0x7fff + lsb;
    sfpi::dst_reg[SLOT] = v & static_cast<int>(0xFFFF0000);
#endif
}

// Exact 23-bit fp32 degree-6 minimax exp(-|g|) and 1/(1 + exp(-|g|)) for 1 row.
template <uint32_t GOFF>
__attribute__((always_inline)) inline void _gr_exp_inv1pe_one_(sfpi::vFloat &e, sfpi::vFloat &y) {
    sfpi::vFloat z = sfpi::setsgn(sfpi::vFloat(sfpi::dst_reg[GOFF]), 0) * sfpi::vConstFloatPrgm0;
    sfpi::vFloat lo = -126.0f;
    sfpi::vec_min_max(lo, z);
    const sfpi::vFloat c231 = 12582912.0f;
    sfpi::vFloat t = z + c231;
    sfpi::vFloat q = _gr_mad_(t, sfpi::vConstNeg1, c231);
    sfpi::vFloat r = z + q;
    sfpi::vInt k = sfpi::reinterpret<sfpi::vInt>(t) << 23;
    sfpi::vFloat p = _gr_mad_(sfpi::vFloat(0.000154035304f), r, sfpi::vFloat(0.00133335581f));
    p = _gr_mad_(p, r, sfpi::vFloat(0.00961812911f));
    p = _gr_mad_(p, r, sfpi::vFloat(0.05550410866f));
    p = p * r + sfpi::vConstFloatPrgm2;
    p = p * r + sfpi::vConstFloatPrgm1;
    p = p * r + sfpi::vConst1;
    e = sfpi::reinterpret<sfpi::vFloat>(sfpi::reinterpret<sfpi::vInt>(p) + k);
    v_if (sfpi::setsgn(sfpi::vFloat(sfpi::dst_reg[GOFF]), 0) >= 88.0f) { e = sfpi::vConst0; }
    v_endif;
    y = _gr_mad_(sfpi::vFloat(0.322265625f), e, sfpi::vFloat(-0.80859375f));
    y = _gr_mad_(y, e, sfpi::vFloat(0.98828125f));
    sfpi::vFloat neg_d = e * sfpi::vConstNeg1 + sfpi::vConstNeg1;
#pragma GCC unroll 2
    for (int i = 0; i < 2; ++i) {
        sfpi::vFloat u = neg_d * y + sfpi::vConst1;
        y = y * u + y;
    }
}

// Forward DUAL=1: from dst[0]=g, dst[32]=h(*mask), dst[64]=x:
//   y = x + h * (USE_SIGMOID ? sigmoid(g) : g)
//   dst[64] = y (exact fp32)
//   dst[0]  = rne_bf16(y)
template <bool USE_SIGMOID, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _gr_fwd_dual_rows_() {
    constexpr uint32_t HOFF = 32;
    constexpr uint32_t XOFF = 64;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat s;
        if constexpr (USE_SIGMOID) {
            sfpi::vFloat e, y;
            _gr_exp_inv1pe_one_<0>(e, y);
            sfpi::vFloat g = sfpi::dst_reg[0];
            v_if (g < 0.0f) { y = y * e; }
            v_endif;
            s = y;
        } else {
            s = sfpi::dst_reg[0];
        }
        sfpi::vFloat hv = sfpi::dst_reg[HOFF];
        sfpi::vFloat xv = sfpi::dst_reg[XOFF];
        sfpi::vFloat yv = hv * s + xv;
        sfpi::dst_reg[XOFF] = yv;
        _gr_store_rne_bf16_<0>(yv);
        sfpi::dst_reg += 1;
    }
}

// Forward DUAL=1 (fast FPU h*g path): from dst[0]=h*g (already fp32 from FPU mul_tiles), dst[XOFF]=x (fp32):
//   y = x + (h * g)
//   dst[XOFF] = y (exact fp32)
//   dst[0]    = rne_bf16(y)
template <uint32_t XOFF, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _gr_add_dual_rows_() {
    static_assert(ITERATIONS % 2 == 0);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; ++d) {
        sfpi::vFloat y0 = sfpi::vFloat(sfpi::dst_reg[0]) + sfpi::vFloat(sfpi::dst_reg[XOFF]);
        sfpi::vFloat y1 = sfpi::vFloat(sfpi::dst_reg[1]) + sfpi::vFloat(sfpi::dst_reg[XOFF + 1]);
        sfpi::dst_reg[XOFF] = y0;
        sfpi::dst_reg[XOFF + 1] = y1;
        _gr_store_rne_bf16_<0>(y0);
        _gr_store_rne_bf16_<1>(y1);
        sfpi::dst_reg += 2;
    }
}

// Forward DUAL=0: dst[0] = dst[HOFF] * (USE_SIGMOID ? sigmoid(dst[0]) : dst[0])
// (with optional RNE bf16 rounding when !HAS_RES && RNE_Y, and optional zeroing of dst[HOFF]
// so a subsequent bf16 copy_tile into dst[HOFF] starts from 0 under fp32_dest_acc_en).
template <bool USE_SIGMOID, uint32_t HOFF, bool RNE_OUT, bool ZERO_H = false, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _gr_fwd_gate_mul_rows_() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat s;
        if constexpr (USE_SIGMOID) {
            sfpi::vFloat e, y;
            _gr_exp_inv1pe_one_<0>(e, y);
            sfpi::vFloat g = sfpi::dst_reg[0];
            v_if (g < 0.0f) { y = y * e; }
            v_endif;
            s = y;
        } else {
            s = sfpi::dst_reg[0];
        }
        sfpi::vFloat u = sfpi::vFloat(sfpi::dst_reg[HOFF]) * s;
        if constexpr (RNE_OUT) {
            _gr_store_rne_bf16_<0>(u);
        } else {
            sfpi::dst_reg[0] = u;
        }
        if constexpr (ZERO_H) {
            sfpi::dst_reg[HOFF] = sfpi::vConst0;
        }
        sfpi::dst_reg += 1;
    }
}

// dst[0] = dst[0] + dst[BOFF] (optional RNE bf16)
template <uint32_t BOFF, bool RNE_OUT, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _gr_add_rows_() {
    static_assert(ITERATIONS % 2 == 0);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; ++d) {
        sfpi::vFloat o0 = sfpi::vFloat(sfpi::dst_reg[0]) + sfpi::vFloat(sfpi::dst_reg[BOFF]);
        sfpi::vFloat o1 = sfpi::vFloat(sfpi::dst_reg[1]) + sfpi::vFloat(sfpi::dst_reg[BOFF + 1]);
        if constexpr (RNE_OUT) {
            _gr_store_rne_bf16_<0>(o0);
            _gr_store_rne_bf16_<1>(o1);
        } else {
            sfpi::dst_reg[0] = o0;
            sfpi::dst_reg[1] = o1;
        }
        sfpi::dst_reg += 2;
    }
}

// dst[COFF] = dst[0] * dst[BOFF] (preserves dst[0]!, zeros dst[BOFF] so subsequent bf16 copy_tile is exact)
template <uint32_t BOFF, uint32_t COFF, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _gr_mul_to_c_rows_() {
    static_assert(ITERATIONS % 2 == 0);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; ++d) {
        sfpi::dst_reg[COFF] = sfpi::vFloat(sfpi::dst_reg[0]) * sfpi::vFloat(sfpi::dst_reg[BOFF]);
        sfpi::dst_reg[COFF + 1] = sfpi::vFloat(sfpi::dst_reg[1]) * sfpi::vFloat(sfpi::dst_reg[BOFF + 1]);
        sfpi::dst_reg[BOFF] = sfpi::vConst0;
        sfpi::dst_reg[BOFF + 1] = sfpi::vConst0;
        sfpi::dst_reg += 2;
    }
}

// Backward single-pass fused SFPU:
//   Inputs: dst[0]=dx (exact fp32, preserved!), dst[DM_OFF]=dm, dst[64]=h, dst[96]=g
//   Outputs:
//     dst[32] = rne_bf16(dm * s)                                          (dh)
//     dst[64] = (RNE_DG ? rne_bf16 : fp32)(dm * h * (USE_SIGMOID ? s*(1-s) : 1)) (dg)
template <bool USE_SIGMOID, uint32_t DM_OFF, bool RNE_DG, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _gr_bw_rows_() {
    constexpr uint32_t DHOFF = 32;
    constexpr uint32_t HOFF = 64;
    constexpr uint32_t GOFF = 96;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; ++d) {
        if constexpr (USE_SIGMOID) {
            sfpi::vFloat e, y;
            _gr_exp_inv1pe_one_<GOFF>(e, y);
            sfpi::vFloat g = sfpi::dst_reg[GOFF];
            sfpi::vFloat om = e * y;
            sfpi::vFloat s = y;
            v_if (g < 0.0f) {
                s = om;
                om = y;
            }
            v_endif;
            sfpi::vFloat dm = sfpi::dst_reg[DM_OFF];
            sfpi::vFloat hv = sfpi::dst_reg[HOFF];
            sfpi::vFloat dh = dm * s;
            sfpi::vFloat dg = (dh * hv) * om;
            _gr_store_rne_bf16_<DHOFF>(dh);
            if constexpr (RNE_DG) {
                _gr_store_rne_bf16_<HOFF>(dg);
            } else {
                sfpi::dst_reg[HOFF] = dg;
            }
        } else {
            sfpi::vFloat dm = sfpi::dst_reg[DM_OFF];
            sfpi::vFloat hv = sfpi::dst_reg[HOFF];
            sfpi::vFloat gv = sfpi::dst_reg[GOFF];
            sfpi::vFloat dh = dm * gv;
            sfpi::vFloat dg = dm * hv;
            _gr_store_rne_bf16_<DHOFF>(dh);
            if constexpr (RNE_DG) {
                _gr_store_rne_bf16_<HOFF>(dg);
            } else {
                sfpi::dst_reg[HOFF] = dg;
            }
        }
        sfpi::dst_reg += 1;
    }
}

}  // namespace sfpu
}  // namespace ckernel
#endif  // TRISC_MATH

ALWI void gr_sfpu_init() {
    MATH((ckernel::sfpu::_gr_sfpu_init_()));
}

template <bool USE_SIGMOID>
ALWI void gr_fwd_dual_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_gr_fwd_dual_rows_<USE_SIGMOID>(); },
        idst, (int)VectorMode::RC)));
}

template <uint32_t X_REL>
ALWI void gr_add_dual_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_gr_add_dual_rows_<X_REL * 32>(); },
        idst, (int)VectorMode::RC)));
}

template <bool USE_SIGMOID, uint32_t H_REL, bool RNE_OUT, bool ZERO_H = false>
ALWI void gr_fwd_gate_mul_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) {
            ckernel::sfpu::_gr_fwd_gate_mul_rows_<USE_SIGMOID, H_REL * 32, RNE_OUT, ZERO_H>();
        },
        idst, (int)VectorMode::RC)));
}

template <uint32_t B_REL, bool RNE_OUT = false>
ALWI void gr_add_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_gr_add_rows_<B_REL * 32, RNE_OUT>(); },
        idst, (int)VectorMode::RC)));
}

template <uint32_t B_REL, uint32_t C_REL>
ALWI void gr_mul_to_c_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) {
            ckernel::sfpu::_gr_mul_to_c_rows_<B_REL * 32, C_REL * 32>();
        },
        idst, (int)VectorMode::RC)));
}

template <bool USE_SIGMOID, uint32_t DM_DST, bool RNE_DG>
ALWI void gr_bw_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) {
            ckernel::sfpu::_gr_bw_rows_<USE_SIGMOID, DM_DST * 32, RNE_DG>();
        },
        idst, (int)VectorMode::RC)));
}
