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
#include "dit_ew_sfpu.hpp"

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
