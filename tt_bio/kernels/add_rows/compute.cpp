// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// add_rows compute: out = z + blk into a 32-bit DEST, packed to bfloat16.
//
// RNE=0: FPU add_tiles, then the pack. That is the arithmetic `ttnn.add` does on two bfloat16
// operands (rne_add/compute_rne_add.cpp measures the two equal element for element), so the
// in-place sum writes the bytes `add_` would -- including the packer's ties-AWAY-from-zero
// rounding, which on a residual stream is an outward bias on every add (state/opendde-v2/evidence/
// confshift.md: +4 % |z| over a 48-block trunk).
// RNE=1: rne_add's exact arm -- SFPU add (exact in fp32) and `rne_bf16_in_place`, so the pack is a
// pure format change and the sum is round-half-to-even, the bytes `rne_add` writes. Two DEST
// slots a tile, so the host halves GRAN.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// rne_add/compute_rne_add.cpp's function (see the reasoning there): round a float32 DEST tile to
// bfloat16 precision, ties to even, in place.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void add_rows_rne_bf16() {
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

void kernel_main() {
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t RNE = get_compile_time_arg_val(1);
    static_assert(!RNE || DST_ACCUM_MODE == 1, "the RNE arm needs a 32-bit DEST");
    constexpr uint32_t SLOTS = RNE ? 2 : 1;
    const uint32_t n = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_z = 0, cb_b = 1, cb_out = 16;

    binary_op_init_common(cb_z, cb_b, cb_out);
    if constexpr (!RNE) {
        add_tiles_init(cb_z, cb_b);
    }
    for (uint32_t i = 0; i < n; i += GRAN) {
        const uint32_t k_n = (n - i < GRAN) ? (n - i) : GRAN;
        cb_wait_front(cb_z, k_n);
        cb_wait_front(cb_b, k_n);
        cb_reserve_back(cb_out, k_n);
        tile_regs_acquire();
        if constexpr (RNE) {
            for (uint32_t j = 0; j < k_n; ++j) {
                copy_tile_to_dst_init_short_with_dt(cb_b, cb_z);
                copy_tile(cb_z, j, SLOTS * j);
                copy_tile_to_dst_init_short_with_dt(cb_z, cb_b);
                copy_tile(cb_b, j, SLOTS * j + 1);
                add_binary_tile_init();
                add_binary_tile(SLOTS * j, SLOTS * j + 1, SLOTS * j);
            }
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
            for (uint32_t j = 0; j < k_n; ++j) {
                MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                    ckernel::sfpu::add_rows_rne_bf16<false>, SLOTS * j, static_cast<int>(VectorMode::RC))));
            }
        } else {
            for (uint32_t j = 0; j < k_n; ++j) {
                add_tiles(cb_z, cb_b, j, j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < k_n; ++j) {
            pack_tile(SLOTS * j, cb_out);
        }
        tile_regs_release();
        cb_pop_front(cb_z, k_n);
        cb_pop_front(cb_b, k_n);
        cb_push_back(cb_out, k_n);
    }
}
