// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused Blackhole fp32 AdamW + optional EMA + optional bit-exact RNE bf16 shadow.
//
// Pipelined 2-subpass per GRAN-tile chunk:
//   Subpass 1 (all n tiles): compute m_new, v_new, p_new in one 4-tile fp32 DEST acquire per tile
//     and immediately push (cb_p_out, cb_m_out, cb_v_out[, cb_p_tmp]) so DRAM stores for (p, m, v)
//     overlap with Subpass 2.
//   Subpass 2 (all n tiles, only if HAS_EMA || HAS_BF16): read p_new from L1 cb_p_tmp (depth
//     2*GRAN, zero extra DRAM read), compute exact EMA lerp and/or bit-exact RNE bf16 shadow,
//     push (cb_ema_out, cb_bf16_out).

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/tile_move_copy.h"
#include "../genq/genq_split.h"
#include "../common/rne_bf16.hpp"

void kernel_main() {
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr bool HAS_EMA = get_compile_time_arg_val(1) != 0;
    constexpr bool HAS_BF16 = get_compile_time_arg_val(2) != 0;
    constexpr bool HAS_WD = get_compile_time_arg_val(3) != 0;
    constexpr bool HAS_GRAD_SCALE = get_compile_time_arg_val(4) != 0;
    constexpr bool USE_SCALAR_TENSOR = get_compile_time_arg_val(5) != 0;

    constexpr uint32_t G = 6;
    uint32_t total_tiles;
    if constexpr (get_compile_time_arg_val(G) != 0) {
        total_tiles = genq::slice<get_compile_time_arg_val(G + 1), get_compile_time_arg_val(G + 2),
                                  get_compile_time_arg_val(G + 3), get_compile_time_arg_val(G + 4),
                                  get_compile_time_arg_val(G + 5), get_compile_time_arg_val(G + 6),
                                  get_compile_time_arg_val(G + 7)>(
                          get_absolute_logical_x(), get_absolute_logical_y())
                          .num;
    } else {
        total_tiles = get_arg_val<uint32_t>(0);
    }
    if (total_tiles == 0) {
        return;
    }

    const uint32_t lr_bits = get_common_arg_val<uint32_t>(0);
    const uint32_t beta1_bits = get_common_arg_val<uint32_t>(1);
    const uint32_t om_beta1_bits = get_common_arg_val<uint32_t>(2);
    const uint32_t beta2_bits = get_common_arg_val<uint32_t>(3);
    const uint32_t om_beta2_bits = get_common_arg_val<uint32_t>(4);
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(5);
    const uint32_t inv_bc1_bits = get_common_arg_val<uint32_t>(6);
    const uint32_t inv_bc2_bits = get_common_arg_val<uint32_t>(7);
    const uint32_t wd_bits = get_common_arg_val<uint32_t>(8);
    const uint32_t om_ema_bits = get_common_arg_val<uint32_t>(9);
    const uint32_t grad_scale_bits = get_common_arg_val<uint32_t>(10);

    constexpr uint32_t cb_p = 0;
    constexpr uint32_t cb_g = 1;
    constexpr uint32_t cb_m = 2;
    constexpr uint32_t cb_v = 3;
    constexpr uint32_t cb_ema = 4;
    constexpr uint32_t cb_sc = 5;
    constexpr uint32_t cb_p_tmp = 6;

    constexpr uint32_t cb_p_out = 16;
    constexpr uint32_t cb_m_out = 17;
    constexpr uint32_t cb_v_out = 18;
    constexpr uint32_t cb_ema_out = 19;
    constexpr uint32_t cb_bf16_out = 20;

    init_sfpu(cb_p, cb_p_out);
    copy_dest_values_init();

    if constexpr (USE_SCALAR_TENSOR) {
        cb_wait_front(cb_sc, 4);
    }

    for (uint32_t done = 0; done < total_tiles; done += GRAN) {
        const uint32_t n = (done + GRAN <= total_tiles) ? GRAN : (total_tiles - done);

        // ---- Subpass 1: AdamW core (p, g, m, v -> p_out, m_out, v_out[, p_tmp]) ----
        cb_wait_front(cb_p, n);
        cb_wait_front(cb_g, n);
        cb_wait_front(cb_m, n);
        cb_wait_front(cb_v, n);

        cb_reserve_back(cb_p_out, n);
        cb_reserve_back(cb_m_out, n);
        cb_reserve_back(cb_v_out, n);
        if constexpr (HAS_EMA || HAS_BF16) {
            cb_reserve_back(cb_p_tmp, n);
        }

        for (uint32_t j = 0; j < n; ++j) {
            tile_regs_acquire();
            binop_with_scalar_tile_init();

            // 1. d0 = g_eff
            copy_tile_init(cb_g);
            copy_tile(cb_g, j, 0);
            if constexpr (USE_SCALAR_TENSOR) {
                copy_tile_init(cb_sc);
                copy_tile(cb_sc, 0, 1);  // clip_adam
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
            } else if constexpr (HAS_GRAD_SCALE) {
                mul_unary_tile(0, grad_scale_bits);
            }

            // 2. d1 = m_new = beta1 * m + (1 - beta1) * g_eff
            copy_tile_init(cb_m);
            copy_tile(cb_m, j, 1);
            binop_with_scalar_tile_init();
            mul_unary_tile(1, beta1_bits);
            copy_dest_values<DataFormat::Float32>(0, 2);
            mul_unary_tile(2, om_beta1_bits);
            add_binary_tile_init();
            add_binary_tile(1, 2, 1);

            // 3. d2 = v_new = beta2 * v + (1 - beta2) * g_eff^2
            mul_binary_tile_init();
            mul_binary_tile(0, 0, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, om_beta2_bits);
            copy_tile_init(cb_v);
            copy_tile(cb_v, j, 2);
            mul_unary_tile(2, beta2_bits);
            add_binary_tile_init();
            add_binary_tile(2, 0, 2);

            // 4. d0 = den = sqrt(v_new * inv_bc2) + eps (d3 is scratch)
            copy_dest_values<DataFormat::Float32>(2, 0);
            if constexpr (USE_SCALAR_TENSOR) {
                copy_tile_init(cb_sc);
                copy_tile(cb_sc, 2, 3);  // inv_bc2
                mul_binary_tile_init();
                mul_binary_tile(0, 3, 0);
            } else {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, inv_bc2_bits);
            }
            sqrt_tile_init();
            sqrt_tile<false>(0);
            binop_with_scalar_tile_init();
            add_unary_tile(0, eps_bits);

            // 5. d0 = ratio = (m_new / den) * inv_bc1 (matches (m_new * inv_bc1) / den)
            copy_dest_values<DataFormat::Float32>(1, 3);
            if constexpr (!USE_SCALAR_TENSOR) {
                mul_unary_tile(3, inv_bc1_bits);
            }
            div_binary_tile_init();
            div_binary_tile(3, 0, 0);
            if constexpr (USE_SCALAR_TENSOR) {
                copy_tile_init(cb_sc);
                copy_tile(cb_sc, 1, 3);  // inv_bc1
                mul_binary_tile_init();
                mul_binary_tile(0, 3, 0);
            }

            // 6. d3 = p_new = p - lr * (ratio + wd * p)
            copy_tile_init(cb_p);
            copy_tile(cb_p, j, 3);
            if constexpr (HAS_WD) {
                binop_with_scalar_tile_init();
                mul_unary_tile(3, wd_bits);
                add_binary_tile_init();
                add_binary_tile(0, 3, 0);  // d0 = ratio + wd * p
                if constexpr (USE_SCALAR_TENSOR) {
                    copy_tile_init(cb_sc);
                    copy_tile(cb_sc, 3, 3);  // lr
                    mul_binary_tile_init();
                    mul_binary_tile(0, 3, 0);
                } else {
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0, lr_bits);
                }
                copy_tile_init(cb_p);
                copy_tile(cb_p, j, 3);
                sub_binary_tile_init();
                sub_binary_tile(3, 0, 3);  // d3 = p - lr * (ratio + wd * p)
            } else {
                if constexpr (USE_SCALAR_TENSOR) {
                    copy_tile_init(cb_sc);
                    copy_tile(cb_sc, 3, 3);  // lr
                    mul_binary_tile_init();
                    mul_binary_tile(0, 3, 0);
                    copy_tile_init(cb_p);
                    copy_tile(cb_p, j, 3);
                } else {
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0, lr_bits);
                }
                sub_binary_tile_init();
                sub_binary_tile(3, 0, 3);  // d3 = p - lr * ratio
            }

            tile_regs_commit();
            tile_regs_wait();

            pack_tile(1, cb_m_out);
            pack_tile(2, cb_v_out);
            pack_tile(3, cb_p_out);
            if constexpr (HAS_EMA || HAS_BF16) {
                pack_tile(3, cb_p_tmp);
            }

            tile_regs_release();
        }

        // Release inputs & publish (p_out, m_out, v_out) IMMEDIATELY so writer starts DRAM writes!
        cb_pop_front(cb_p, n);
        cb_pop_front(cb_g, n);
        cb_pop_front(cb_m, n);
        cb_pop_front(cb_v, n);

        cb_push_back(cb_p_out, n);
        cb_push_back(cb_m_out, n);
        cb_push_back(cb_v_out, n);

        // ---- Subpass 2: optional EMA + bit-exact RNE bf16 shadow (L1-only from cb_p_tmp) ----
        if constexpr (HAS_EMA || HAS_BF16) {
            cb_push_back(cb_p_tmp, n);
            cb_wait_front(cb_p_tmp, n);
            if constexpr (HAS_EMA) {
                cb_wait_front(cb_ema, n);
                cb_reserve_back(cb_ema_out, n);
            }
            if constexpr (HAS_BF16) {
                cb_reserve_back(cb_bf16_out, n);
            }

            for (uint32_t j = 0; j < n; ++j) {
                tile_regs_acquire();
                copy_tile_init(cb_p_tmp);
                copy_tile(cb_p_tmp, j, 0);  // d0 = p_new

                if constexpr (HAS_EMA) {
                    copy_tile_init(cb_ema);
                    copy_tile(cb_ema, j, 1);  // d1 = ema
                    sub_binary_tile_init();
                    sub_binary_tile(0, 1, 2);  // d2 = p_new - ema
                    binop_with_scalar_tile_init();
                    mul_unary_tile(2, om_ema_bits);
                    add_binary_tile_init();
                    add_binary_tile(1, 2, 1);  // d1 = ema + (1 - ema_decay) * (p_new - ema)
                }

                if constexpr (HAS_BF16) {
                    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
                    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                        ckernel::sfpu::rne_bf16_in_place<false>, 0, static_cast<int>(VectorMode::RC))));
                }

                tile_regs_commit();
                tile_regs_wait();

                if constexpr (HAS_EMA) {
                    pack_tile(1, cb_ema_out);
                }
                if constexpr (HAS_BF16) {
                    pack_reconfig_data_format(cb_p_out, cb_bf16_out);
                    pack_tile(0, cb_bf16_out);
                    pack_reconfig_data_format(cb_bf16_out, cb_p_out);
                }

                tile_regs_release();
            }

            cb_pop_front(cb_p_tmp, n);
            if constexpr (HAS_EMA) {
                cb_pop_front(cb_ema, n);
                cb_push_back(cb_ema_out, n);
            }
            if constexpr (HAS_BF16) {
                cb_push_back(cb_bf16_out, n);
            }
        }
    }

    if constexpr (USE_SCALAR_TENSOR) {
        cb_pop_front(cb_sc, 4);
    }
}
