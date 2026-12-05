// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// masked_residual_dual backward compute:
//   d  = gy + glo              (when DUAL_IN=1; else d = gy)
//   dx = d                     (when WRITE_DX=1; RNE bf16 if DX_BF16=1 else fp32)
//   du = rne_bf16(d * col0(mask))
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "rne_helper.hpp"

static_assert(DST_ACCUM_MODE == 1, "masked_residual_dual bw requires fp32_dest_acc_en");

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t GRAN = get_compile_time_arg_val(1);
    constexpr uint32_t DX_BF16 = get_compile_time_arg_val(2);

    const uint32_t nrows = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_gy = 0;
    constexpr uint32_t cb_glo = 1;
    constexpr uint32_t cb_m = 2;
    constexpr uint32_t cb_ones = 3;
    constexpr uint32_t cb_du = 16;
    constexpr uint32_t cb_dx = 17;

#if NEED_ONES
    binary_op_init_common(cb_ones, cb_m, cb_du);
    cb_wait_front(cb_ones, 1);
#else
    binary_op_init_common(cb_gy, cb_m, cb_du);
#endif

    for (uint32_t r = 0; r < nrows; ++r) {
        cb_wait_front(cb_m, 1);
        for (uint32_t c = 0; c < WT; c += GRAN) {
            cb_wait_front(cb_gy, GRAN);
#if DUAL_IN
            cb_wait_front(cb_glo, GRAN);
#endif
            cb_reserve_back(cb_du, GRAN);
#if WRITE_DX
            cb_reserve_back(cb_dx, GRAN);
#endif

#if !DUAL_IN && !WRITE_DX && !GY_FP32
            // Fast path: single bf16 grad, only write du = rne_bf16(gy * col0(mask)).
            // Process 2 tiles per DST acquire.
            for (uint32_t k = 0; k < GRAN; ) {
                const uint32_t n = (k + 2 <= GRAN) ? 2 : 1;
                tile_regs_acquire();
                reconfig_data_format(cb_gy, cb_m);
                mul_bcast_cols_init_short(cb_gy, cb_m);
                for (uint32_t j = 0; j < n; ++j) {
                    mul_tiles_bcast_cols(cb_gy, cb_m, k + j, 0, j);
                }
                rne_bf16_init();
                for (uint32_t j = 0; j < n; ++j) {
                    rne_bf16_dst(j);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_du);
                for (uint32_t j = 0; j < n; ++j) {
                    pack_tile(j, cb_du);
                }
                tile_regs_release();
                k += n;
            }
#else
            for (uint32_t k = 0; k < GRAN; ++k) {
                tile_regs_acquire();
                reconfig_data_format_srca(cb_gy);
                copy_tile_to_dst_init_short(cb_gy);
                copy_tile(cb_gy, k, 0);  // DST 0 = gy (exact fp32)
#if DUAL_IN
                reconfig_data_format_srca(cb_glo);
                copy_tile_to_dst_init_short(cb_glo);
                copy_tile(cb_glo, k, 1);  // DST 1 = glo
                add_binary_tile_init();
                add_binary_tile(0, 1, 2);  // DST 2 = d = gy + glo (exact fp32)
                constexpr uint32_t dst_d = 2;
#else
                constexpr uint32_t dst_d = 0;
#endif
                // DST 3 = broadcast col0(mask)
                reconfig_data_format(cb_ones, cb_m);
                mul_bcast_cols_init_short(cb_ones, cb_m);
                mul_tiles_bcast_cols(cb_ones, cb_m, 0, 0, 3);
                mul_binary_tile_init();
                mul_binary_tile(dst_d, 3, 3);  // DST 3 = d * mask
                rne_bf16_init();
                rne_bf16_dst(3);
#if WRITE_DX
                if constexpr (DX_BF16) {
                    rne_bf16_dst(dst_d);
                }
#endif
                tile_regs_commit();

                tile_regs_wait();
                pack_reconfig_data_format(cb_du);
                pack_tile(3, cb_du);
#if WRITE_DX
                pack_reconfig_data_format(cb_dx);
                pack_tile(dst_d, cb_dx);
#endif
                tile_regs_release();
            }
#endif

            cb_pop_front(cb_gy, GRAN);
#if DUAL_IN
            cb_pop_front(cb_glo, GRAN);
#endif
            cb_push_back(cb_du, GRAN);
#if WRITE_DX
            cb_push_back(cb_dx, GRAN);
#endif
        }
        cb_pop_front(cb_m, 1);
    }
}
