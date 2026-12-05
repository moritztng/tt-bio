// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE-754 fp32 dim-1 sum of [K, M, N] -> [K, 1, N] TILE_LAYOUT compute
// (tt_bio/rfd4/nontrunk_fused.py):
//   Batches RED_BATCH=3 tiles per copy_tile_to_dst_init_short / add_binary_tile_init into DST[0],
//   then sums the 32 rows into row 0 via exact fp32 sfpu_reduce<REDUCE_COL>.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t Mt = get_compile_time_arg_val(0);
constexpr uint32_t RED_BATCH = 3;

constexpr uint32_t cb_in = tt::CBIndex::c_0;    // UnpackToDestFp32, 6 tiles
constexpr uint32_t cb_out = tt::CBIndex::c_16;  // fp32, 2 tiles

void kernel_main() {
    const uint32_t num_out = get_arg_val<uint32_t>(0);
    if (num_out == 0) {
        return;
    }

    binary_op_init_common(cb_in, cb_in, cb_out);
    reconfig_data_format_srca(cb_in);

    for (uint32_t t = 0; t < num_out; ++t) {
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();

        uint32_t m0 = 0;
        {
            const uint32_t cnt = (Mt < RED_BATCH) ? Mt : RED_BATCH;
            cb_wait_front(cb_in, RED_BATCH);
            copy_tile_to_dst_init_short(cb_in);
            for (uint32_t c = 0; c < cnt; ++c) {
                copy_tile(cb_in, c, c);
            }
            cb_pop_front(cb_in, RED_BATCH);
            if (cnt > 1) {
                add_binary_tile_init();
                for (uint32_t c = 1; c < cnt; ++c) {
                    add_binary_tile(0, c, 0);
                }
            }
            m0 = cnt;
        }

        while (m0 < Mt) {
            const uint32_t rem = Mt - m0;
            const uint32_t cnt = (rem < RED_BATCH) ? rem : RED_BATCH;
            cb_wait_front(cb_in, RED_BATCH);
            copy_tile_to_dst_init_short(cb_in);
            for (uint32_t c = 0; c < cnt; ++c) {
                copy_tile(cb_in, c, 1 + c);
            }
            cb_pop_front(cb_in, RED_BATCH);
            add_binary_tile_init();
            for (uint32_t c = 0; c < cnt; ++c) {
                add_binary_tile(0, 1 + c, 0);
            }
            m0 += cnt;
        }

        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(0);

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
}
