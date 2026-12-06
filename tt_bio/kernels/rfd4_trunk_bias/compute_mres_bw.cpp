// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// masked_residual_dual backward compute (v2):
//   d  = gy + glo              (when DUAL_IN=1; else d = gy)
//   dx = d                     (when WRITE_DX=1; RNE bf16 if DX_BF16=1 else fp32)
//   du = rne_bf16(d * col0(mask))
// Optimizations:
//   - Single-bf16 fast path: CH4 (4 tiles/acquire), hoisted format/bcast/pack config.
//   - Dual/fp32 path: broadcast col0(mask) ONCE per row into cb_m_full (eliminating 12x
//     per-tile bcast), then CH2 (2 tiles/acquire) using in-place DST[2] mask reuse.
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
    constexpr uint32_t cb_m_full = 4;
    constexpr uint32_t cb_du = 16;
    constexpr uint32_t cb_dx = 17;

#if !DUAL_IN && !WRITE_DX && !GY_FP32
    // Fast path: single bf16 grad, only write du = rne_bf16(gy * col0(mask)).
    // All CBs are bf16; hoist format/bcast/pack configs and process CH4 (4 tiles/acquire).
    binary_op_init_common(cb_gy, cb_m, cb_du);
    mul_bcast_cols_init_short(cb_gy, cb_m);
    rne_bf16_init();
    pack_reconfig_data_format(cb_du);

    for (uint32_t r = 0; r < nrows; ++r) {
        cb_wait_front(cb_m, 1);
        for (uint32_t c = 0; c < WT; c += GRAN) {
            cb_wait_front(cb_gy, GRAN);
            cb_reserve_back(cb_du, GRAN);
            for (uint32_t k = 0; k < GRAN; ) {
                const uint32_t n = (k + 4 <= GRAN) ? 4 : (GRAN - k);
                tile_regs_acquire();
                for (uint32_t j = 0; j < n; ++j) {
                    mul_tiles_bcast_cols(cb_gy, cb_m, k + j, 0, j);
                }
                for (uint32_t j = 0; j < n; ++j) {
                    rne_bf16_dst(j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < n; ++j) {
                    pack_tile(j, cb_du);
                }
                tile_regs_release();
                k += n;
            }
            cb_pop_front(cb_gy, GRAN);
            cb_push_back(cb_du, GRAN);
        }
        cb_pop_front(cb_m, 1);
    }
#else
    binary_op_init_common(cb_ones, cb_m, cb_du);
    cb_wait_front(cb_ones, 1);

    for (uint32_t r = 0; r < nrows; ++r) {
        // Broadcast col0(mask) ONCE per row into cb_m_full (1 bf16 tile).
        cb_wait_front(cb_m, 1);
        cb_reserve_back(cb_m_full, 1);
        tile_regs_acquire();
        reconfig_data_format(cb_ones, cb_m);
        mul_bcast_cols_init_short(cb_ones, cb_m);
        mul_tiles_bcast_cols(cb_ones, cb_m, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_m_full);
        pack_tile(0, cb_m_full);
        tile_regs_release();
        cb_pop_front(cb_m, 1);
        cb_push_back(cb_m_full, 1);
        cb_wait_front(cb_m_full, 1);

        for (uint32_t c = 0; c < WT; c += GRAN) {
            cb_wait_front(cb_gy, GRAN);
#if DUAL_IN
            cb_wait_front(cb_glo, GRAN);
#endif
            cb_reserve_back(cb_du, GRAN);
#if WRITE_DX
            cb_reserve_back(cb_dx, GRAN);
#endif

            for (uint32_t k = 0; k < GRAN; ) {
                const uint32_t n = (k + 2 <= GRAN) ? 2 : 1;
                tile_regs_acquire();
                reconfig_data_format_srca(cb_gy);
                copy_tile_to_dst_init_short(cb_gy);
                for (uint32_t j = 0; j < n; ++j) {
                    copy_tile(cb_gy, k + j, j);  // DST 0..n-1 = gy (exact fp32)
                }
#if DUAL_IN
                reconfig_data_format_srca(cb_glo);
                copy_tile_to_dst_init_short(cb_glo);
                for (uint32_t j = 0; j < n; ++j) {
                    copy_tile(cb_glo, k + j, 2 + j);  // DST 2..2+n-1 = glo
                }
                add_binary_tile_init();
                for (uint32_t j = 0; j < n; ++j) {
                    add_binary_tile(j, 2 + j, j);  // DST 0..n-1 = d = gy + glo (exact fp32)
                }
#endif
                // Load row-broadcast mask into DST 2; compute du into DST 3 (j=1) then DST 2 (j=0).
                reconfig_data_format_srca(cb_m_full);
                copy_tile_to_dst_init_short(cb_m_full);
                copy_tile(cb_m_full, 0, 2);
                mul_binary_tile_init();
                if (n == 2) {
                    mul_binary_tile(1, 2, 3);  // DST 3 = d[1] * mask
                }
                mul_binary_tile(0, 2, 2);      // DST 2 = d[0] * mask (in-place overwrite)
                rne_bf16_init();
                for (uint32_t j = 0; j < n; ++j) {
                    rne_bf16_dst(2 + j);
                }
#if WRITE_DX
                if constexpr (DX_BF16) {
                    for (uint32_t j = 0; j < n; ++j) {
                        rne_bf16_dst(j);
                    }
                }
#endif
                tile_regs_commit();

                tile_regs_wait();
                pack_reconfig_data_format(cb_du);
                for (uint32_t j = 0; j < n; ++j) {
                    pack_tile(2 + j, cb_du);
                }
#if WRITE_DX
                pack_reconfig_data_format(cb_dx);
                for (uint32_t j = 0; j < n; ++j) {
                    pack_tile(j, cb_dx);
                }
#endif
                tile_regs_release();
                k += n;
            }

            cb_pop_front(cb_gy, GRAN);
#if DUAL_IN
            cb_pop_front(cb_glo, GRAN);
#endif
            cb_push_back(cb_du, GRAN);
#if WRITE_DX
            cb_push_back(cb_dx, GRAN);
#endif
        }
        cb_pop_front(cb_m_full, 1);
    }
#endif
}
