// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../common/rne_bf16.hpp"

inline void rne_bf16_init() {
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
}

inline void rne_bf16_dst(uint32_t slot) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        ckernel::sfpu::rne_bf16_in_place<false>, slot, static_cast<int>(VectorMode::RC))));
}
