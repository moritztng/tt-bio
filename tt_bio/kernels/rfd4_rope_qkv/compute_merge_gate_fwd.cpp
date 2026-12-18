// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Post-SDPA Head-Merge (+ optional typecast + optional sigmoid-gate) forward compute (v2).
// Optimizations:
//   - Single-pass 23-bit minimax-exp + 2-step Newton reciprocal sigmoid+mul (rope_qkv_sfpu.hpp)
//     replaces slow stock sigmoid_tile + mul_binary_tile
//   - Hoisted data-format reconfig / copy_tile_to_dst_init_short when o and g share dtype
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "rope_qkv_sfpu.hpp"

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t DO_GATE = get_compile_time_arg_val(0);
    constexpr uint32_t DO_SIGMOID = get_compile_time_arg_val(1);
    constexpr uint32_t SAME_IN_DT = get_compile_time_arg_val(2);
    constexpr uint32_t OUT_BF16 = get_compile_time_arg_val(3);
    constexpr uint32_t BOTH_BF16 = get_compile_time_arg_val(4);
    constexpr uint32_t cb_o = 0, cb_g = 1, cb_out = 16;

    if constexpr (DO_GATE && !DO_SIGMOID && BOTH_BF16 && OUT_BF16) {
        // Pure FPU 4-tile batched multiply for bf16 o * g (no sigmoid).
        binary_op_init_common(cb_o, cb_g, cb_out);
        reconfig_data_format(cb_o, cb_g);
        mul_tiles_init(cb_o, cb_g);
        pack_reconfig_data_format(cb_out);
        for (uint32_t i = 0; i < num_tiles; i += 4) {
            const uint32_t n = (num_tiles - i < 4) ? (num_tiles - i) : 4;
            cb_wait_front(cb_o, n);
            cb_wait_front(cb_g, n);
            cb_reserve_back(cb_out, n);
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles(cb_o, cb_g, j, j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
            cb_pop_front(cb_o, n);
            cb_pop_front(cb_g, n);
            cb_push_back(cb_out, n);
        }
    } else if constexpr (DO_GATE) {
        binary_op_init_common(cb_o, cb_g, cb_out);
        pack_reconfig_data_format(cb_out);
        if constexpr (DO_SIGMOID) {
            rqkv_sig_init();
        }
        if constexpr (SAME_IN_DT) {
            reconfig_data_format_srca(cb_o);
            copy_tile_to_dst_init_short(cb_o);
        }
        for (uint32_t i = 0; i < num_tiles; i += 2) {
            const uint32_t n = (num_tiles - i < 2) ? (num_tiles - i) : 2;
            cb_wait_front(cb_o, n);
            cb_wait_front(cb_g, n);
            cb_reserve_back(cb_out, n);

            tile_regs_acquire();
            if constexpr (!SAME_IN_DT) {
                reconfig_data_format_srca(cb_o);
                copy_tile_to_dst_init_short(cb_o);
            }
            for (uint32_t j = 0; j < n; ++j) {
                copy_tile(cb_o, j, j);
            }
            if constexpr (!SAME_IN_DT) {
                reconfig_data_format_srca(cb_g);
                copy_tile_to_dst_init_short(cb_g);
            }
            for (uint32_t j = 0; j < n; ++j) {
                copy_tile(cb_g, j, 2 + j);
            }
            if constexpr (DO_SIGMOID) {
                for (uint32_t j = 0; j < n; ++j) {
                    rqkv_mg_fwd_sig_tile<2, OUT_BF16 != 0>(j);
                }
            } else {
                for (uint32_t j = 0; j < n; ++j) {
                    rqkv_mul_tile<2, OUT_BF16 != 0>(j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();

            cb_pop_front(cb_o, n);
            cb_pop_front(cb_g, n);
            cb_push_back(cb_out, n);
        }
    } else {
        unary_op_init_common(cb_o, cb_out);
        reconfig_data_format_srca(cb_o);
        pack_reconfig_data_format(cb_out);
        copy_tile_to_dst_init_short(cb_o);
        for (uint32_t i = 0; i < num_tiles; i += 4) {
            const uint32_t n = (num_tiles - i < 4) ? (num_tiles - i) : 4;
            cb_wait_front(cb_o, n);
            cb_reserve_back(cb_out, n);
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                copy_tile(cb_o, j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
            cb_pop_front(cb_o, n);
            cb_push_back(cb_out, n);
        }
    }
}
