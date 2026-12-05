// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE fp32 per-core partial reducer compute (tt_bio/rfd4/nontrunk_fused.py):
//   For each group g in [0, num_groups), sums `group_sz` Wt-tile fp32 rows using
//   UnpackToDestFp32 + SFPU add_binary_tile and pushes 1 reduced Wt-tile row to cb_out.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t Wt = get_compile_time_arg_val(0);
constexpr uint32_t CH2 = (Wt % 2 == 0) ? 2 : 1;

constexpr uint32_t cb_in = tt::CBIndex::c_0;    // UnpackToDestFp32, 2*Wt
constexpr uint32_t cb_acc = tt::CBIndex::c_1;   // UnpackToDestFp32, 2*Wt
constexpr uint32_t cb_out = tt::CBIndex::c_16;  // fp32, Wt

void kernel_main() {
    const uint32_t num_groups = get_arg_val<uint32_t>(0);
    const uint32_t group_sz = get_arg_val<uint32_t>(1);
    if (num_groups == 0 || group_sz == 0) {
        return;
    }

    binary_op_init_common(cb_in, cb_in, cb_out);

    for (uint32_t g = 0; g < num_groups; ++g) {
        cb_wait_front(cb_in, Wt);
        const uint32_t first_dst = (group_sz == 1) ? cb_out : cb_acc;
        cb_reserve_back(first_dst, Wt);
        copy_tile_to_dst_init_short(cb_in);
        for (uint32_t i = 0; i < Wt; i += CH2) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < CH2; ++k) {
                copy_tile(cb_in, i + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < CH2; ++k) {
                pack_tile(k, first_dst);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_in, Wt);
        cb_push_back(first_dst, Wt);

        for (uint32_t r = 1; r < group_sz; ++r) {
            const uint32_t dst_cb = (r + 1 == group_sz) ? cb_out : cb_acc;
            cb_wait_front(cb_in, Wt);
            cb_wait_front(cb_acc, Wt);
            cb_reserve_back(dst_cb, Wt);
            for (uint32_t i = 0; i < Wt; i += CH2) {
                tile_regs_acquire();
                copy_tile_to_dst_init_short(cb_acc);
                for (uint32_t k = 0; k < CH2; ++k) {
                    copy_tile(cb_acc, i + k, k);
                }
                copy_tile_to_dst_init_short(cb_in);
                for (uint32_t k = 0; k < CH2; ++k) {
                    copy_tile(cb_in, i + k, CH2 + k);
                }
                add_binary_tile_init();
                for (uint32_t k = 0; k < CH2; ++k) {
                    add_binary_tile(k, CH2 + k, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < CH2; ++k) {
                    pack_tile(k, dst_cb);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_acc, Wt);
            cb_pop_front(cb_in, Wt);
            cb_push_back(dst_cb, Wt);
        }
    }
}
