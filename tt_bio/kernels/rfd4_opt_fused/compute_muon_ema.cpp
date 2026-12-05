// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fp32 SFPU Muon + EMA (+ optional bit-exact RNE bf16 shadow) compute kernel.
//
// Equations (exact IEEE fp32 via UnpackToDestFp32 + 32-bit DEST SFPU):
//   p_new = p * decay_scale + step_scale * u    (decay_scale = 1 - lr*wd, step_scale = -lr*ratio)
//   ema_new = ema + (1 - ema_decay) * (p_new - ema)          [when HAS_EMA == 1]
//   bf16_shadow = round_rne_bf16(p_new)                      [when HAS_BF16 == 1]
//
// Fits entirely in ONE tile_regs_acquire() per tile!
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#include "../common/rne_bf16.hpp"
#include "../genq/genq_split.h"

static_assert(DST_ACCUM_MODE == 1, "muon_ema_fused requires 32-bit fp32 DEST (fp32_dest_acc_en)");

void kernel_main() {
    constexpr uint32_t cb_p = 0;
    constexpr uint32_t cb_u = 1;
    constexpr uint32_t cb_ema = 2;
    constexpr uint32_t cb_sc = 3;
    constexpr uint32_t cb_p_out = 16;
    constexpr uint32_t cb_ema_out = 17;
    constexpr uint32_t cb_bf16_out = 18;

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_EMA = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_BF16 = get_compile_time_arg_val(2);
    constexpr uint32_t HAS_WD = get_compile_time_arg_val(3);
    constexpr uint32_t USE_SCALAR_TENSOR = get_compile_time_arg_val(4);

    constexpr uint32_t G = 5;
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    uint32_t num_tiles;
    if constexpr (COMPACT) {
        num_tiles = genq::slice<get_compile_time_arg_val(G + 1), get_compile_time_arg_val(G + 2),
                                get_compile_time_arg_val(G + 3), get_compile_time_arg_val(G + 4),
                                get_compile_time_arg_val(G + 5), get_compile_time_arg_val(G + 6),
                                get_compile_time_arg_val(G + 7)>(
            get_absolute_logical_x(), get_absolute_logical_y()).num;
    } else {
        num_tiles = get_arg_val<uint32_t>(0);
    }

    const uint32_t decay_scale_bits = get_common_arg_val<uint32_t>(0);
    const uint32_t step_scale_bits = get_common_arg_val<uint32_t>(1);
    const uint32_t ema_w_bits = get_common_arg_val<uint32_t>(2);

    binary_op_init_common(cb_p, cb_u, cb_p_out);
    if constexpr (USE_SCALAR_TENSOR) {
        cb_wait_front(cb_sc, 2);
    }

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_p, n);
        cb_wait_front(cb_u, n);
        if constexpr (HAS_EMA) {
            cb_wait_front(cb_ema, n);
        }

        cb_reserve_back(cb_p_out, n);
        if constexpr (HAS_EMA) {
            cb_reserve_back(cb_ema_out, n);
        }
        if constexpr (HAS_BF16) {
            cb_reserve_back(cb_bf16_out, n);
        }

        for (uint32_t j = 0; j < n; ++j) {
            tile_regs_acquire();

            copy_tile_to_dst_init_short(cb_p);
            copy_tile(cb_p, j, 0);  // d0 = p
            if constexpr (USE_SCALAR_TENSOR) {
                copy_tile_to_dst_init_short(cb_sc);
                copy_tile(cb_sc, 0, 1);  // d1 = decay_scale
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);  // d0 = p * decay_scale
            } else if constexpr (HAS_WD) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, decay_scale_bits);  // d0 = p * decay_scale
            }

            copy_tile_to_dst_init_short(cb_u);
            copy_tile(cb_u, j, 1);  // d1 = u
            if constexpr (USE_SCALAR_TENSOR) {
                copy_tile_to_dst_init_short(cb_sc);
                copy_tile(cb_sc, 1, 2);  // d2 = step_scale
                mul_binary_tile_init();
                mul_binary_tile(1, 2, 1);  // d1 = step_scale * u
            } else {
                binop_with_scalar_tile_init();
                mul_unary_tile(1, step_scale_bits);  // d1 = step_scale * u
            }

            add_binary_tile_init();
            add_binary_tile(0, 1, 0);  // d0 = p_new

            if constexpr (HAS_EMA) {
                copy_tile_to_dst_init_short(cb_ema);
                copy_tile(cb_ema, j, 1);  // d1 = ema
                sub_binary_tile_init();
                sub_binary_tile(0, 1, 2);  // d2 = p_new - ema
                binop_with_scalar_tile_init();
                mul_unary_tile(2, ema_w_bits);  // d2 = (1 - ema_decay) * (p_new - ema)
                add_binary_tile_init();
                add_binary_tile(1, 2, 1);  // d1 = ema_new
            }

            if constexpr (HAS_BF16) {
                copy_dest_values_init();
                copy_dest_values<DataFormat::Float32>(0, 2);  // d2 = p_new
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                    ckernel::sfpu::rne_bf16_in_place<false>, 2,
                    static_cast<int>(VectorMode::RC))));
            }

            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_p_out);
            if constexpr (HAS_EMA) {
                pack_tile(1, cb_ema_out);
            }
            if constexpr (HAS_BF16) {
                pack_reconfig_data_format(cb_p_out, cb_bf16_out);
                pack_tile(2, cb_bf16_out);
                pack_reconfig_data_format(cb_bf16_out, cb_p_out);
            }
            tile_regs_release();
        }

        cb_pop_front(cb_p, n);
        cb_pop_front(cb_u, n);
        if constexpr (HAS_EMA) {
            cb_pop_front(cb_ema, n);
        }

        cb_push_back(cb_p_out, n);
        if constexpr (HAS_EMA) {
            cb_push_back(cb_ema_out, n);
        }
        if constexpr (HAS_BF16) {
            cb_push_back(cb_bf16_out, n);
        }
    }

    if constexpr (USE_SCALAR_TENSOR) {
        cb_pop_front(cb_sc, 2);
    }
}
