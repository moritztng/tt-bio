// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rne_bf16_in_place: a float32 DEST tile rounded to bfloat16 precision, ties to even. Shared by rne_add and
// pair_recycle; call it as
//   MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
//   MATH((_llk_math_eltwise_unary_sfpu_params_<false>(ckernel::sfpu::rne_bf16_in_place<false>, slot,
//                                                     static_cast<int>(VectorMode::RC))));
#pragma once

#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Round a float32 DEST tile to bfloat16 precision, ties to even, in place and still float32.
//
// Add 0x7fff plus the result's own bfloat16 mantissa LSB, then clear everything below that
// mantissa. The bias makes a strict majority round up and a strict minority round down; the LSB
// term is what sends an exact midpoint to the even neighbour instead of always upwards. Sign is
// bit 31 and the magnitude is sign-and-magnitude below it, so the integer add is correct for
// negatives too, and the only carry that reaches the exponent is the intended overflow of the
// largest finite bfloat16 to infinity.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void rne_bf16_in_place() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt v = sfpi::dst_reg[0];
        sfpi::vInt lsb = (v >> 16) & 1;
        v = v + 0x7fff + lsb;
        sfpi::dst_reg[0] = v & static_cast<int>(0xFFFF0000);
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
#endif
