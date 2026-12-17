// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// dit_ew_f32 compute v2: 120-core fp32-DST elementwise/activation kernel with zero inner-loop re-inits.
// Minimax-exp + Newton reciprocal (NEWTON=1: rel err <= 2.1e-4, >99.9% exact to fp64-RNE-bf16;
// NEWTON=2: rel err <= 6.5e-6, 99.98-100% exact) with IEEE nearest-even bf16 rounding before pack:
//   MODE=0: sigmoid(a)              (4 tiles/acquire, copy_tile init once)
//   MODE=1: a * sigmoid(g)          (2 tiles/acquire, copy_tile init once)
//   MODE=2: a * silu(g)             (2 tiles/acquire, copy_tile init once)
//   MODE=3: (a * b) * silu(g)       (1 tile/acquire: dst[0]=a, dst[1]=b, dst[2]=g, ZERO re-inits!)
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#include "../rfd4_swiglu/work_slice.hpp"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

inline void _dit_ew_sfpu_init_() {
    sfpi::vConstFloatPrgm0 = -1.4426950408889634f;  // -log2(e)
    sfpi::vConstFloatPrgm1 = 0.693123937f;
    sfpi::vConstFloatPrgm2 = 0.240241066f;
}

sfpi_inline sfpi::vFloat _dit_ew_mad_(sfpi::vFloat a, sfpi::vFloat b, sfpi::vFloat c) {
    return __builtin_rvtt_sfpmad(a.get(), b.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
}

template <uint32_t GOFF, uint32_t NEWTON>
__attribute__((always_inline)) inline void _dit_exp_inv1pe_pair_(
    sfpi::vFloat &e0, sfpi::vFloat &e1, sfpi::vFloat &y0, sfpi::vFloat &y1) {
    sfpi::vFloat z0 = sfpi::setsgn(sfpi::vFloat(sfpi::dst_reg[GOFF]), 0) * sfpi::vConstFloatPrgm0;
    sfpi::vFloat z1 = sfpi::setsgn(sfpi::vFloat(sfpi::dst_reg[GOFF + 1]), 0) * sfpi::vConstFloatPrgm0;
    sfpi::vFloat lo0 = -126.0f, lo1 = -126.0f;
    sfpi::vec_min_max(lo0, z0);
    sfpi::vec_min_max(lo1, z1);
    const sfpi::vFloat c231 = 12582912.0f;
    sfpi::vFloat t0 = z0 + c231;
    sfpi::vFloat t1 = z1 + c231;
    sfpi::vFloat q0 = _dit_ew_mad_(t0, sfpi::vConstNeg1, c231);
    sfpi::vFloat q1 = _dit_ew_mad_(t1, sfpi::vConstNeg1, c231);
    sfpi::vFloat r0 = z0 + q0;
    sfpi::vFloat r1 = z1 + q1;
    sfpi::vInt k0 = sfpi::reinterpret<sfpi::vInt>(t0) << 23;
    sfpi::vInt k1 = sfpi::reinterpret<sfpi::vInt>(t1) << 23;
    sfpi::vFloat c4 = 0.00958251953f, c3 = 0.0559082031f;
    sfpi::vFloat p0 = _dit_ew_mad_(c4, r0, c3);
    sfpi::vFloat p1 = _dit_ew_mad_(c4, r1, c3);
    p0 = p0 * r0 + sfpi::vConstFloatPrgm2;
    p1 = p1 * r1 + sfpi::vConstFloatPrgm2;
    p0 = p0 * r0 + sfpi::vConstFloatPrgm1;
    p1 = p1 * r1 + sfpi::vConstFloatPrgm1;
    p0 = p0 * r0 + sfpi::vConst1;
    p1 = p1 * r1 + sfpi::vConst1;
    e0 = sfpi::reinterpret<sfpi::vFloat>(sfpi::reinterpret<sfpi::vInt>(p0) + k0);
    e1 = sfpi::reinterpret<sfpi::vFloat>(sfpi::reinterpret<sfpi::vInt>(p1) + k1);
    sfpi::vFloat s2 = 0.322265625f, s1 = -0.80859375f;
    y0 = _dit_ew_mad_(s2, e0, s1);
    y1 = _dit_ew_mad_(s2, e1, s1);
    sfpi::vFloat s0 = 0.98828125f;
    y0 = _dit_ew_mad_(y0, e0, s0);
    y1 = _dit_ew_mad_(y1, e1, s0);
    sfpi::vFloat n0 = e0 * sfpi::vConstNeg1 + sfpi::vConstNeg1;
    sfpi::vFloat n1 = e1 * sfpi::vConstNeg1 + sfpi::vConstNeg1;
#pragma GCC unroll 2
    for (uint32_t i = 0; i < NEWTON; i++) {
        sfpi::vFloat u0 = n0 * y0 + sfpi::vConst1;
        sfpi::vFloat u1 = n1 * y1 + sfpi::vConst1;
        y0 = y0 * u0 + y0;
        y1 = y1 * u1 + y1;
    }
}

template <uint32_t OP_KIND, uint32_t GOFF, uint32_t NEWTON, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _dit_ew_rows_() {
    // OP_KIND: 0=sigmoid(g), 1=a*sigmoid(g), 2=a*silu(g), 3=(a*b)*silu(g) (b at dst+32)
    static_assert(ITERATIONS % 2 == 0);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; d++) {
        sfpi::vFloat e0, e1, y0, y1;
        _dit_exp_inv1pe_pair_<GOFF, NEWTON>(e0, e1, y0, y1);
        sfpi::vFloat g0 = sfpi::dst_reg[GOFF];
        sfpi::vFloat g1 = sfpi::dst_reg[GOFF + 1];
        v_if (g0 < 0.0f) { y0 = y0 * e0; }
        v_endif;
        v_if (g1 < 0.0f) { y1 = y1 * e1; }
        v_endif;
        sfpi::vFloat o0 = y0;
        sfpi::vFloat o1 = y1;
        if constexpr (OP_KIND >= 2) {
            o0 = g0 * o0;
            o1 = g1 * o1;
        }
        if constexpr (OP_KIND == 3) {
            sfpi::vFloat ab0 = sfpi::vFloat(sfpi::dst_reg[0]) * sfpi::vFloat(sfpi::dst_reg[32]);
            sfpi::vFloat ab1 = sfpi::vFloat(sfpi::dst_reg[1]) * sfpi::vFloat(sfpi::dst_reg[33]);
            o0 = ab0 * o0;
            o1 = ab1 * o1;
        } else if constexpr (OP_KIND >= 1) {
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

template <uint32_t OP_KIND, uint32_t GAP, uint32_t NEWTON>
ALWI void dit_ew_f32_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_dit_ew_rows_<OP_KIND, GAP * 32, NEWTON>(); },
        idst, (int)VectorMode::RC)));
}

void kernel_main() {
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t MODE = get_compile_time_arg_val(1);
    constexpr uint32_t NEWTON = get_compile_time_arg_val(2);
    constexpr uint32_t G = 3;
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    const uint32_t num_tiles = rfd4_swiglu::load_work_num<G, COMPACT>(0);

    constexpr uint32_t cb_0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_2 = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    init_sfpu(cb_0, cb_out);
    MATH((ckernel::sfpu::_dit_ew_sfpu_init_()));
    copy_tile_to_dst_init_short(cb_0);
    pack_reconfig_data_format(cb_out);

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_0, n);
        if constexpr (MODE >= 1) cb_wait_front(cb_1, n);
        if constexpr (MODE == 3) cb_wait_front(cb_2, n);
        cb_reserve_back(cb_out, n);

        if constexpr (MODE == 0) {
            for (uint32_t j = 0; j < n; j += 4) {
                const uint32_t m = (n - j >= 4) ? 4 : (n - j);
                tile_regs_acquire();
                for (uint32_t t = 0; t < m; ++t) {
                    copy_tile(cb_0, j + t, t);
                }
                for (uint32_t t = 0; t < m; ++t) {
                    dit_ew_f32_tile<0, 0, NEWTON>(t);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < m; ++t) {
                    pack_tile(t, cb_out);
                }
                tile_regs_release();
            }
        } else if constexpr (MODE == 3) {
            for (uint32_t j = 0; j < n; ++j) {
                tile_regs_acquire();
                copy_tile(cb_0, j, 0);
                copy_tile(cb_1, j, 1);
                copy_tile(cb_2, j, 2);
                dit_ew_f32_tile<3, 2, NEWTON>(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
            }
        } else {
            for (uint32_t j = 0; j < n; j += 2) {
                const uint32_t m = (n - j >= 2) ? 2 : 1;
                tile_regs_acquire();
                for (uint32_t t = 0; t < m; ++t) {
                    copy_tile(cb_0, j + t, t);
                }
                for (uint32_t t = 0; t < m; ++t) {
                    copy_tile(cb_1, j + t, 2 + t);
                }
                for (uint32_t t = 0; t < m; ++t) {
                    dit_ew_f32_tile<MODE, 2, NEWTON>(t);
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
