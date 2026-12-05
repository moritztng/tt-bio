// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// RFD4 SwiGLU forward compute: h = a * silu(g) in fp32 DST using all 4 fp32 DST slots
// (2 output tiles per acquire: dst[0..1] = a, dst[2..3] = g -> GAP=2) with single-pass
// minimax-exp + 2-step Newton SFPU and nearest-even bf16 rounding before pack.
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
    constexpr bool RNE_BF16 = get_compile_time_arg_val(1) != 0;
    constexpr uint32_t G = 2;
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    const uint32_t num_tiles = rfd4_swiglu::load_work_num<G, COMPACT>(0);

    constexpr uint32_t cb_a = tt::CBIndex::c_0;
    constexpr uint32_t cb_g = tt::CBIndex::c_1;
    constexpr uint32_t cb_h = tt::CBIndex::c_16;

    init_sfpu(cb_a, cb_h);
    rfd4_swiglu_sfpu_init();
    copy_tile_to_dst_init_short(cb_a);
    pack_reconfig_data_format(cb_h);

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_a, n);
        cb_wait_front(cb_g, n);
        cb_reserve_back(cb_h, n);

        for (uint32_t j = 0; j < n; j += 2) {
            const uint32_t m = (n - j >= 2) ? 2 : 1;
            tile_regs_acquire();
            for (uint32_t t = 0; t < m; ++t) {
                copy_tile(cb_a, j + t, t);
            }
            for (uint32_t t = 0; t < m; ++t) {
                copy_tile(cb_g, j + t, 2 + t);
            }
            for (uint32_t t = 0; t < m; ++t) {
                rfd4_swiglu_fwd_f32_tile<2, RNE_BF16>(t);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < m; ++t) {
                pack_tile(t, cb_h);
            }
            tile_regs_release();
        }

        cb_pop_front(cb_a, n);
        cb_pop_front(cb_g, n);
        cb_push_back(cb_h, n);
    }
}
