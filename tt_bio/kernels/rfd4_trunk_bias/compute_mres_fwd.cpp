// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// masked_residual_dual forward compute (v2):
//   y  = x + u * col0(mask)   (exact fp32 DEST)
//   lo = rne_bf16(y)          (when DUAL=1)
// CH2 batched acquire (2 tiles/acquire) halves acquire + format-reconfig overhead and
// uses copy_dest_values<Float32> instead of redundant add_binary_tile for DUAL=1.
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "rne_helper.hpp"

static_assert(DST_ACCUM_MODE == 1, "masked_residual_dual fwd requires fp32_dest_acc_en");

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t GRAN = get_compile_time_arg_val(1);
    constexpr uint32_t DUAL = get_compile_time_arg_val(2);
    constexpr uint32_t Y_BF16 = get_compile_time_arg_val(3);

    const uint32_t nrows = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_x = 0;
    constexpr uint32_t cb_u = 1;
    constexpr uint32_t cb_m = 2;
    constexpr uint32_t cb_y = 16;
    constexpr uint32_t cb_lo = 17;

    binary_op_init_common(cb_u, cb_m, cb_y);
    if constexpr (!DUAL && Y_BF16) {
        // All CBs are bf16: configure packer once outside the loop.
        pack_reconfig_data_format(cb_y);
    }

    for (uint32_t r = 0; r < nrows; ++r) {
        cb_wait_front(cb_m, 1);
        for (uint32_t c = 0; c < WT; c += GRAN) {
            cb_wait_front(cb_x, GRAN);
            cb_wait_front(cb_u, GRAN);
            cb_reserve_back(cb_y, GRAN);
            if constexpr (DUAL) {
                cb_reserve_back(cb_lo, GRAN);
            }

            for (uint32_t k = 0; k < GRAN; ) {
                const uint32_t n = (k + 2 <= GRAN) ? 2 : 1;
                tile_regs_acquire();
                if constexpr (DUAL || !Y_BF16) {
                    reconfig_data_format_srca(cb_x);
                }
                copy_tile_to_dst_init_short(cb_x);
                for (uint32_t j = 0; j < n; ++j) {
                    copy_tile(cb_x, k + j, j);  // DST 0..n-1 = x (exact fp32)
                }

                if constexpr (DUAL || !Y_BF16) {
                    reconfig_data_format(cb_u, cb_m);
                }
                mul_bcast_cols_init_short(cb_u, cb_m);
                for (uint32_t j = 0; j < n; ++j) {
                    mul_tiles_bcast_cols(cb_u, cb_m, k + j, 0, 2 + j);  // DST 2..2+n-1 = u * mask
                }

                add_binary_tile_init();
                for (uint32_t j = 0; j < n; ++j) {
                    add_binary_tile(j, 2 + j, j);  // DST 0..n-1 = y (exact fp32)
                }

                if constexpr (DUAL) {
                    copy_dest_values_init();
                    for (uint32_t j = 0; j < n; ++j) {
                        copy_dest_values<DataFormat::Float32>(j, 2 + j);  // DST 2..2+n-1 = y copy
                    }
                    rne_bf16_init();
                    for (uint32_t j = 0; j < n; ++j) {
                        rne_bf16_dst(2 + j);
                    }
                } else if constexpr (Y_BF16) {
                    rne_bf16_init();
                    for (uint32_t j = 0; j < n; ++j) {
                        rne_bf16_dst(j);
                    }
                }
                tile_regs_commit();

                tile_regs_wait();
                if constexpr (DUAL) {
                    pack_reconfig_data_format(cb_y);
                    for (uint32_t j = 0; j < n; ++j) {
                        pack_tile(j, cb_y);
                    }
                    pack_reconfig_data_format(cb_lo);
                    for (uint32_t j = 0; j < n; ++j) {
                        pack_tile(2 + j, cb_lo);
                    }
                } else {
                    if constexpr (!Y_BF16) {
                        pack_reconfig_data_format(cb_y);
                    }
                    for (uint32_t j = 0; j < n; ++j) {
                        pack_tile(j, cb_y);
                    }
                }
                tile_regs_release();
                k += n;
            }

            cb_pop_front(cb_x, GRAN);
            cb_pop_front(cb_u, GRAN);
            cb_push_back(cb_y, GRAN);
            if constexpr (DUAL) {
                cb_push_back(cb_lo, GRAN);
            }
        }
        cb_pop_front(cb_m, 1);
    }
}
