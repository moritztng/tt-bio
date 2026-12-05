// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// RFD4 SwiGLU backward compute:
//   da = d * silu(g)
//   dg = d * a * dsilu(g)
// Single tile_regs_acquire and single fast minimax-exp + Newton SFPU pass per tile
// (vs 2 acquires + 2 stock sigmoid_tile + 6 binary SFPU passes in gate_bw), with GRAN-tile
// CB synchronization and fp32 DEST accumulation end-to-end.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#include "swiglu_sfpu.hpp"
#include "work_slice.hpp"

void kernel_main() {
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t D_IS_FP32 = get_compile_time_arg_val(1);
    constexpr bool RNE_BF16 = (D_IS_FP32 == 0);
    constexpr uint32_t G = 2;
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    const uint32_t num_tiles = rfd4_swiglu::load_work_num<G, COMPACT>(0);

    constexpr uint32_t cb_d = tt::CBIndex::c_0;
    constexpr uint32_t cb_a = tt::CBIndex::c_1;
    constexpr uint32_t cb_g = tt::CBIndex::c_2;
    constexpr uint32_t cb_da = tt::CBIndex::c_16;
    constexpr uint32_t cb_dg = tt::CBIndex::c_17;

    init_sfpu(cb_d, cb_da);
    rfd4_swiglu_sfpu_init();
    if constexpr (!D_IS_FP32) {
        copy_tile_to_dst_init_short(cb_d);
    }
    pack_reconfig_data_format(cb_da);

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_d, n);
        cb_wait_front(cb_a, n);
        cb_wait_front(cb_g, n);
        cb_reserve_back(cb_da, n);
        cb_reserve_back(cb_dg, n);

        for (uint32_t j = 0; j < n; ++j) {
            tile_regs_acquire();
            if constexpr (D_IS_FP32) {
                copy_tile_to_dst_init_short_with_dt(cb_g, cb_d);
            }
            copy_tile(cb_d, j, 0);
            if constexpr (D_IS_FP32) {
                copy_tile_to_dst_init_short_with_dt(cb_d, cb_a);
            }
            copy_tile(cb_a, j, 1);
            copy_tile(cb_g, j, 2);

            rfd4_swiglu_bw_f32_tile<RNE_BF16>(0);

            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_da);
            pack_tile(1, cb_dg);
            tile_regs_release();
        }

        cb_pop_front(cb_d, n);
        cb_pop_front(cb_a, n);
        cb_pop_front(cb_g, n);
        cb_push_back(cb_da, n);
        cb_push_back(cb_dg, n);
    }
}
