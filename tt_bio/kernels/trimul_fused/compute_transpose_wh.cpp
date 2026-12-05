// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched within-tile WH transpose compute (GRAN=4 tiles per DST acquire).
// Shared by `trimul_move_fwd` and `trimul_move_back`.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/transpose_wh.h"

void kernel_main() {
    constexpr uint32_t in_cb_id = get_compile_time_arg_val(0);   // c_0
    constexpr uint32_t out_cb_id = get_compile_time_arg_val(1);  // c_16
    constexpr uint32_t GRAN = get_compile_time_arg_val(2);       // 4

    const uint32_t num_tiles = get_arg_val<uint32_t>(0);

    transpose_wh_init(in_cb_id, out_cb_id);

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(in_cb_id, n);
        cb_reserve_back(out_cb_id, n);

        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            transpose_wh_tile(in_cb_id, j, j);
        }
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile(j, out_cb_id);
        }
        tile_regs_release();

        cb_pop_front(in_cb_id, n);
        cb_push_back(out_cb_id, n);
    }
}
