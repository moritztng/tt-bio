// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE fp32 per-core partial reducer compute (tt_bio/rfd4/nontrunk_fused.py):
//   Each core owns ONE tile-col `col_j` of ONE output (`dBl`/`dGl`/`d_lnw`), accumulating ALL
//   `group_sz` fp32 tiles directly in DST[0] (zero L1 spill!) using RED_BATCH=3 SFPU adds.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t RED_BATCH = 3;
constexpr uint32_t cb_in = tt::CBIndex::c_0;    // UnpackToDestFp32, 6 tiles
constexpr uint32_t cb_out = tt::CBIndex::c_16;  // fp32, 2 tiles

void kernel_main() {
    const uint32_t num_groups = get_arg_val<uint32_t>(0);
    const uint32_t group_sz = get_arg_val<uint32_t>(1);
    if (num_groups == 0 || group_sz == 0) {
        return;
    }

    binary_op_init_common(cb_in, cb_in, cb_out);
    reconfig_data_format_srca(cb_in);

    for (uint32_t g = 0; g < num_groups; ++g) {
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();

        uint32_t r0 = 0;
        {
            const uint32_t cnt = (group_sz < RED_BATCH) ? group_sz : RED_BATCH;
            cb_wait_front(cb_in, RED_BATCH);
            copy_tile_to_dst_init_short(cb_in);
            for (uint32_t k = 0; k < cnt; ++k) {
                copy_tile(cb_in, k, k);
            }
            cb_pop_front(cb_in, RED_BATCH);
            if (cnt > 1) {
                add_binary_tile_init();
                for (uint32_t k = 1; k < cnt; ++k) {
                    add_binary_tile(0, k, 0);
                }
            }
            r0 = cnt;
        }

        while (r0 < group_sz) {
            const uint32_t rem = group_sz - r0;
            const uint32_t cnt = (rem < RED_BATCH) ? rem : RED_BATCH;
            cb_wait_front(cb_in, RED_BATCH);
            copy_tile_to_dst_init_short(cb_in);
            for (uint32_t k = 0; k < cnt; ++k) {
                copy_tile(cb_in, k, 1 + k);
            }
            cb_pop_front(cb_in, RED_BATCH);
            add_binary_tile_init();
            for (uint32_t k = 0; k < cnt; ++k) {
                add_binary_tile(0, 1 + k, 0);
            }
            r0 += cnt;
        }

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
}
