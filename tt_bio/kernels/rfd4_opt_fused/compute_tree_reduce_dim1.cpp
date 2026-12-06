// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE fp32 dim-1 binary-tree reduction compute kernel (0.0 ULP vs _tree_reduce_dim_tt).
// Supports N_SLICES in {2, 4, 8} using 32-bit fp32 DEST (UnpackToDestFp32 + add_binary_tile)
// in the exact halving-tree pairing order:
//   N=2: s0 + s1
//   N=4: (s0 + s2) + (s1 + s3)
//   N=8: ((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7))
// Optional compile-time HAS_SCALE fuses a post-reduction scalar multiply (e.g. 1/32 = 2^-5,
// exact IEEE-754 exponent shift -> 0.0 ULP) into the same DRAM pass.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"

#include "../genq/genq_split.h"

static_assert(DST_ACCUM_MODE == 1, "tree_reduce_dim1_f32 requires 32-bit fp32 DEST");

void kernel_main() {
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;

    constexpr uint32_t N_SLICES = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_SCALE = get_compile_time_arg_val(1);
    constexpr uint32_t G = 2;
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

    const uint32_t scale_bits = HAS_SCALE ? get_common_arg_val<uint32_t>(0) : 0u;

    binary_op_init_common(cb_in, cb_in, cb_out);
    copy_tile_to_dst_init_short(cb_in);
    add_binary_tile_init();

    for (uint32_t i = 0; i < num_tiles; ++i) {
        cb_wait_front(cb_in, N_SLICES);
        cb_reserve_back(cb_out, 1);

        tile_regs_acquire();
        if constexpr (HAS_SCALE) {
            add_binary_tile_init();
        }
        if constexpr (N_SLICES == 2) {
            copy_tile(cb_in, 0, 0);
            copy_tile(cb_in, 1, 1);
            add_binary_tile(0, 1, 0);
        } else if constexpr (N_SLICES == 4) {
            copy_tile(cb_in, 0, 0);
            copy_tile(cb_in, 2, 1);
            add_binary_tile(0, 1, 0);  // d0 = s0 + s2

            copy_tile(cb_in, 1, 1);
            copy_tile(cb_in, 3, 2);
            add_binary_tile(1, 2, 1);  // d1 = s1 + s3

            add_binary_tile(0, 1, 0);  // d0 = (s0 + s2) + (s1 + s3)
        } else if constexpr (N_SLICES == 8) {
            copy_tile(cb_in, 0, 0);
            copy_tile(cb_in, 4, 1);
            add_binary_tile(0, 1, 0);  // d0 = s0 + s4

            copy_tile(cb_in, 2, 1);
            copy_tile(cb_in, 6, 2);
            add_binary_tile(1, 2, 1);  // d1 = s2 + s6

            add_binary_tile(0, 1, 0);  // d0 = (s0 + s4) + (s2 + s6)

            copy_tile(cb_in, 1, 1);
            copy_tile(cb_in, 5, 2);
            add_binary_tile(1, 2, 1);  // d1 = s1 + s5

            copy_tile(cb_in, 3, 2);
            copy_tile(cb_in, 7, 3);
            add_binary_tile(2, 3, 2);  // d2 = s3 + s7

            add_binary_tile(1, 2, 1);  // d1 = (s1 + s5) + (s3 + s7)
            add_binary_tile(0, 1, 0);  // d0 = ((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7))
        }
        if constexpr (HAS_SCALE) {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, scale_bits);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();

        cb_pop_front(cb_in, N_SLICES);
        cb_push_back(cb_out, 1);
    }
}
