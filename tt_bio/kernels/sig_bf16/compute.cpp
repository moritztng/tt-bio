// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sig_bf16 compute: sigmoid of GRAN tiles per DEST acquire. The program runs with a 16-bit DEST and exact mode,
// so `sigmoid_tile` is the routine ttnn's unary sigmoid runs on a bfloat16 tensor (exp_21f, one reciprocal
// iteration, the explicit fp16b rounding) and the output is the same bits.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in = 0, cb_out = 16;

    init_sfpu(cb_in, cb_out);
    sigmoid_tile_init();
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_in, n);
        cb_reserve_back(cb_out, n);
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            copy_tile(cb_in, j, j);
            sigmoid_tile(j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_out);
        tile_regs_release();
        cb_pop_front(cb_in, n);
        cb_push_back(cb_out, n);
    }
}
