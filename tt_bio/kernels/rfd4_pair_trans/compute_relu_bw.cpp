// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused ReLU backward compute (tt_bio/rfd4/pair_trans_fused.py):
// Computes dh = (h > 0) ? dout : 0 in DEST with CH-tile batching (4 tiles for 16-bit DST,
// 2 tiles for fp32 DST) inside IO_GRAN-tile CB blocks (8 tiles/barrier for DRAM saturation).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/comp.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t IO_GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t CH = get_compile_time_arg_val(1);
    constexpr uint32_t MIXED_DT = get_compile_time_arg_val(2);

    constexpr uint32_t cb_d = tt::CBIndex::c_0;
    constexpr uint32_t cb_h = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    const uint32_t num_tiles = get_arg_val<uint32_t>(0);

    unary_op_init_common(cb_h, cb_out);
    if constexpr (!MIXED_DT) {
        copy_tile_to_dst_init_short(cb_h);
    }

    for (uint32_t i = 0; i < num_tiles; i += IO_GRAN) {
        const uint32_t n = (num_tiles - i < IO_GRAN) ? (num_tiles - i) : IO_GRAN;
        cb_wait_front(cb_h, n);
        cb_wait_front(cb_d, n);
        cb_reserve_back(cb_out, n);

        for (uint32_t b = 0; b < n; b += CH) {
            const uint32_t m = (n - b < CH) ? (n - b) : CH;
            tile_regs_acquire();
            if constexpr (MIXED_DT) {
                reconfig_data_format_srca(cb_h);
            }
            copy_tile_to_dst_init_short(cb_h);
            for (uint32_t j = 0; j < m; ++j) {
                copy_tile(cb_h, b + j, j);
            }
            gtz_tile_init();
            for (uint32_t j = 0; j < m; ++j) {
                gtz_tile(j);
            }
            if constexpr (MIXED_DT) {
                reconfig_data_format_srca(cb_d);
            }
            copy_tile_to_dst_init_short(cb_d);
            for (uint32_t j = 0; j < m; ++j) {
                copy_tile(cb_d, b + j, m + j);
            }
            mul_binary_tile_init();
            for (uint32_t j = 0; j < m; ++j) {
                mul_binary_tile(m + j, j, j);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0; j < m; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
        }

        cb_pop_front(cb_h, n);
        cb_pop_front(cb_d, n);
        cb_push_back(cb_out, n);
    }
}
