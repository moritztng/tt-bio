// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Dual leading-axis reduction compute: sums all G fp32 partial tiles in IEEE fp32 DEST
// (UnpackToDestFp32 + SFPU add_binary_tile), then runs a single sfpu_reduce<REDUCE_COL>
// per core (48 cores in parallel -> 1 tile/core -> exact IEEE fp32 dgamma, rel_diff ~ 1e-7).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t MQ = get_compile_time_arg_val(1);
constexpr uint32_t MK = get_compile_time_arg_val(2);
constexpr uint32_t BLK = get_compile_time_arg_val(3);

constexpr uint32_t cb_in = 0, cb_out = 16;

void kernel_main() {
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) {
        return;
    }

    binary_op_init_common(cb_in, cb_in, cb_out);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t u = first_tile + i;
        const uint32_t G = (u >= Kt) ? MK : MQ;
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_in);
        bool init = false;
        for (uint32_t s0 = 0; s0 < G; s0 += BLK) {
            const uint32_t n = (G - s0 < BLK) ? (G - s0) : BLK;
            cb_wait_front(cb_in, n);
            for (uint32_t j = 0; j < n; ++j) {
                if (!init) {
                    copy_tile(cb_in, j, 0);
                    init = true;
                    add_binary_tile_init();
                } else {
                    copy_tile(cb_in, j, 1);
                    add_binary_tile(0, 1, 0);
                }
            }
            cb_pop_front(cb_in, n);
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
