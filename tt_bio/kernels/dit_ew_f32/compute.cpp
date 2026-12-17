// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// dit_ew_f32 compute: 120-core fp32-DST elementwise/activation kernel reusing rfd4_swiglu's
// 32-instruction minimax-exp + 2-step Newton reciprocal (rel err <= 6.5e-6 over [-88, 88])
// with IEEE nearest-even bf16 rounding before pack:
//   MODE=0: sigmoid(a)              (4 tiles/acquire)
//   MODE=1: a * sigmoid(g)          (2 tiles/acquire)
//   MODE=2: a * silu(g)             (2 tiles/acquire)
//   MODE=3: (a * b) * silu(g)       (2 tiles/acquire; exact bf16*bf16->fp32 on FPU then SFPU)
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#include "../rfd4_swiglu/swiglu_sfpu.hpp"
#include "../rfd4_swiglu/work_slice.hpp"

#ifdef TRISC_MATH
namespace ckernel {
namespace sfpu {

template <bool MUL_DST0, uint32_t GOFF, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _dit_sig_rows_() {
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
        sfpi::vFloat o0 = y0;
        sfpi::vFloat o1 = y1;
        if constexpr (MUL_DST0) {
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

ALWI void dit_sigmoid_f32_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_dit_sig_rows_<false, 0>(); },
        idst, (int)VectorMode::RC)));
}

template <uint32_t GAP>
ALWI void dit_mul_sigmoid_f32_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_dit_sig_rows_<true, GAP * 32>(); },
        idst, (int)VectorMode::RC)));
}

void kernel_main() {
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t MODE = get_compile_time_arg_val(1);
    constexpr uint32_t G = 2;
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    const uint32_t num_tiles = rfd4_swiglu::load_work_num<G, COMPACT>(0);

    constexpr uint32_t cb_0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_2 = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    if constexpr (MODE == 3) {
        binary_op_init_common(cb_0, cb_1, cb_out);
        rfd4_swiglu_sfpu_init();
        pack_reconfig_data_format(cb_out);
    } else {
        init_sfpu(cb_0, cb_out);
        rfd4_swiglu_sfpu_init();
        copy_tile_to_dst_init_short(cb_0);
        pack_reconfig_data_format(cb_out);
    }

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_0, n);
        if constexpr (MODE >= 1) cb_wait_front(cb_1, n);
        if constexpr (MODE == 3) cb_wait_front(cb_2, n);
        cb_reserve_back(cb_out, n);

        if constexpr (MODE == 0) {
            tile_regs_acquire();
            for (uint32_t t = 0; t < n; ++t) {
                copy_tile(cb_0, t, t);
            }
            for (uint32_t t = 0; t < n; ++t) {
                dit_sigmoid_f32_tile(t);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < n; ++t) {
                pack_tile(t, cb_out);
            }
            tile_regs_release();
        } else {
            for (uint32_t j = 0; j < n; j += 2) {
                const uint32_t m = (n - j >= 2) ? 2 : 1;
                tile_regs_acquire();
                if constexpr (MODE == 3) {
                    mul_tiles_init(cb_0, cb_1);
                    for (uint32_t t = 0; t < m; ++t) {
                        mul_tiles(cb_0, cb_1, j + t, j + t, t);
                    }
                    copy_tile_to_dst_init_short(cb_2);
                    for (uint32_t t = 0; t < m; ++t) {
                        copy_tile(cb_2, j + t, 2 + t);
                    }
                    for (uint32_t t = 0; t < m; ++t) {
                        rfd4_swiglu_fwd_f32_tile<2, true>(t);
                    }
                } else {
                    for (uint32_t t = 0; t < m; ++t) {
                        copy_tile(cb_0, j + t, t);
                    }
                    for (uint32_t t = 0; t < m; ++t) {
                        copy_tile(cb_1, j + t, 2 + t);
                    }
                    for (uint32_t t = 0; t < m; ++t) {
                        if constexpr (MODE == 1) {
                            dit_mul_sigmoid_f32_tile<2>(t);
                        } else {
                            rfd4_swiglu_fwd_f32_tile<2, true>(t);
                        }
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < m; ++t) {
                    pack_tile(t, cb_out);
                }
                tile_regs_release();
            }
        }

        cb_pop_front(cb_0, n);
        if constexpr (MODE >= 1) cb_pop_front(cb_1, n);
        if constexpr (MODE == 3) cb_pop_front(cb_2, n);
        cb_push_back(cb_out, n);
    }
}
