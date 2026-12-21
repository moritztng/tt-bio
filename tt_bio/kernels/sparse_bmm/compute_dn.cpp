// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Dual-NoC sparse_bmm compute: consumes W, X_lo (c_1) and X_hi (c_2) into NB fp32-DEST accumulators.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"

#include "../rfd4_swiglu/work_slice.hpp"

void kernel_main() {
    constexpr uint32_t NB = get_compile_time_arg_val(0);
    constexpr uint32_t NB_LO = NB / 2;
    constexpr uint32_t NB_HI = NB - NB_LO;
    constexpr uint32_t G = 1;
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    const uint32_t num_units = rfd4_swiglu::load_work_num<G, COMPACT>(0);
    const uint32_t k_span = get_common_arg_val<uint32_t>(0);

    constexpr uint32_t cb_w = tt::CBIndex::c_0;
    constexpr uint32_t cb_x0 = tt::CBIndex::c_1;
    constexpr uint32_t cb_x1 = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    mm_init(cb_w, cb_x0, cb_out, 0);

    for (uint32_t u = 0; u < num_units; ++u) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < k_span; ++k) {
            cb_wait_front(cb_w, 1);
            cb_wait_front(cb_x0, NB_LO);
            for (uint32_t j = 0; j < NB_LO; ++j) {
                matmul_tiles(cb_w, cb_x0, 0, j, j);
            }
            cb_pop_front(cb_x0, NB_LO);
            cb_wait_front(cb_x1, NB_HI);
            for (uint32_t j = 0; j < NB_HI; ++j) {
                matmul_tiles(cb_w, cb_x1, 0, j, NB_LO + j);
            }
            cb_pop_front(cb_x1, NB_HI);
            cb_pop_front(cb_w, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, NB);
        for (uint32_t j = 0; j < NB; ++j) {
            pack_tile(j, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, NB);
    }
}
