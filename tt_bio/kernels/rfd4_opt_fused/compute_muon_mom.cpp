// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fp32 SFPU Muon momentum + Nesterov compute kernel:
//   g_eff = g * grad_scale
//   m_new = m + (1 - mu) * (g_eff - m)
//   u_out = m_new - (1 - mu) * (m_new - g_eff)   [if NESTEROV == 1, else m_new]
//
// Matches DeviceOptimizer / torch.optim.Muon exact op order in one DEST acquire.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"

#include "../genq/genq_split.h"

static_assert(DST_ACCUM_MODE == 1, "muon_momentum_fused requires 32-bit fp32 DEST");

void kernel_main() {
    constexpr uint32_t cb_g = 0;
    constexpr uint32_t cb_m = 1;
    constexpr uint32_t cb_sc = 2;
    constexpr uint32_t cb_m_out = 16;
    constexpr uint32_t cb_u_out = 17;

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t NESTEROV = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_GRAD_SCALE = get_compile_time_arg_val(2);
    constexpr uint32_t USE_SCALAR_TENSOR = get_compile_time_arg_val(3);

    constexpr uint32_t G = 4;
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

    const uint32_t om_mu_bits = get_common_arg_val<uint32_t>(0);
    const uint32_t grad_scale_bits = get_common_arg_val<uint32_t>(1);

    binary_op_init_common(cb_g, cb_m, cb_m_out);
    if constexpr (USE_SCALAR_TENSOR) {
        cb_wait_front(cb_sc, 1);
    }

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_g, n);
        cb_wait_front(cb_m, n);
        cb_reserve_back(cb_m_out, n);
        cb_reserve_back(cb_u_out, n);

        for (uint32_t j = 0; j < n; ++j) {
            tile_regs_acquire();

            copy_tile_to_dst_init_short(cb_g);
            copy_tile(cb_g, j, 0);  // d0 = g
            if constexpr (USE_SCALAR_TENSOR) {
                copy_tile_to_dst_init_short(cb_sc);
                copy_tile(cb_sc, 0, 1);  // d1 = clip
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);  // d0 = g_eff
            } else if constexpr (HAS_GRAD_SCALE) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, grad_scale_bits);  // d0 = g_eff
            }

            copy_tile_to_dst_init_short(cb_m);
            copy_tile(cb_m, j, 1);  // d1 = m

            sub_binary_tile_init();
            sub_binary_tile(0, 1, 2);  // d2 = g_eff - m
            binop_with_scalar_tile_init();
            mul_unary_tile(2, om_mu_bits);  // d2 = (1 - mu) * (g_eff - m)
            add_binary_tile_init();
            add_binary_tile(1, 2, 1);  // d1 = m_new

            if constexpr (NESTEROV) {
                sub_binary_tile_init();
                sub_binary_tile(1, 0, 2);  // d2 = m_new - g_eff
                binop_with_scalar_tile_init();
                mul_unary_tile(2, om_mu_bits);  // d2 = (1 - mu) * (m_new - g_eff)
                sub_binary_tile_init();
                sub_binary_tile(1, 2, 2);  // d2 = u_out
            }

            tile_regs_commit();
            tile_regs_wait();
            pack_tile(1, cb_m_out);
            if constexpr (NESTEROV) {
                pack_tile(2, cb_u_out);
            } else {
                pack_tile(1, cb_u_out);
            }
            tile_regs_release();
        }

        cb_pop_front(cb_g, n);
        cb_pop_front(cb_m, n);
        cb_push_back(cb_m_out, n);
        cb_push_back(cb_u_out, n);
    }

    if constexpr (USE_SCALAR_TENSOR) {
        cb_pop_front(cb_sc, 1);
    }
}
