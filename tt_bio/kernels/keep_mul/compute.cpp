// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// keep_mul compute: out = t * ((word >> s(r)) & 1), one tile at a time, all in a 32-bit DEST.
// The word tile reaches DEST as raw int32 (UnpackToDestFp32 on c_1), the pair tile beside it. The bit becomes a
// float 0 or 1 exactly and the SFPU multiply by it is exact, so the result is `mask * t` with no rounding.
// s(r) is `_unpack_keep_dev`'s slab shift: i = r / W, (j, k) = divmod(i, HALVES), s = j + 16 k, clamped to 31 as
// `ttnn.bitwise_right_shift` clamps it (measured: 32, 33, 34 and 48 all return bit 31; s >= 32 only reaches
// padding rows, and matching it keeps every bucket's output identical to the slab path). Work runs per unit (word row g, tile q): the word tile stays in c_1 for the
// pair tiles of rows g, g + W, ... (the reader's order).
// Two things that do not build with this SFPI, so nobody retries them: a hand-written sfpi select with a
// runtime vInt mask and v_if (internal compiler error in the riscv LTO pass), and the stock `bitwise_and_tile`
// (`vInt & uint` is an ambiguous overload). The and is `keep_bit` below, a constant mask, the form
// `rne_add` already builds.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/right_shift.h"
#include "api/compute/eltwise_unary/typecast.h"

#ifdef TRISC_MATH
namespace ckernel {
namespace sfpu {

template <int MASK, int ITERATIONS = 8>
inline void keep_bit() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt v = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = v & MASK;
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
#endif

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t num = get_arg_val<uint32_t>(1);
    constexpr uint32_t TP = get_compile_time_arg_val(0);
    constexpr uint32_t W = get_compile_time_arg_val(1);
    constexpr uint32_t HALVES = get_compile_time_arg_val(2);
    constexpr uint32_t N = get_compile_time_arg_val(3);
    constexpr uint32_t cb_t = 0, cb_w = 1, cb_out = 16;
    constexpr uint32_t I32 = static_cast<uint32_t>(DataFormat::Int32);
    constexpr uint32_t F32 = static_cast<uint32_t>(DataFormat::Float32);

    init_sfpu(cb_t, cb_out);
    for (uint32_t u = first; u < first + num; ++u) {
        cb_wait_front(cb_w, 1);
        for (uint32_t r = u / TP; r < N; r += W) {
            const uint32_t i = r / W;
            const uint32_t s0 = i / HALVES + 16 * (i % HALVES);
            const uint32_t s = s0 < 31 ? s0 : 31;
            cb_wait_front(cb_t, 1);
            cb_reserve_back(cb_out, 1);
            tile_regs_acquire();
            copy_tile_to_dst_init_short_with_dt(cb_t, cb_w);
            copy_tile(cb_w, 0, 0);
            copy_tile_to_dst_init_short_with_dt(cb_w, cb_t);
            copy_tile(cb_t, 0, 1);
            if (s) {
                right_shift_tile_init();
                right_shift_tile(0, s);
            }
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_<false>(ckernel::sfpu::keep_bit<1>, 0,
                                                              static_cast<int>(VectorMode::RC))));
            typecast_tile_init<I32, F32>();
            typecast_tile<I32, F32>(0);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_pop_front(cb_t, 1);
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_w, 1);
    }
}
