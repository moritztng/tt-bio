// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Zero-sync per-row fused bf16 AdaLN: shift + layer_norm(a) * scale, one or more whole tile rows per core.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#define LN_BLK 4
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "../common/ln_prologue.hpp"

constexpr uint32_t KT = get_compile_time_arg_val(0);

constexpr uint32_t cb_out = tt::CBIndex::c_2;
constexpr uint32_t cb_x = tt::CBIndex::c_7;
constexpr uint32_t cb_sc = tt::CBIndex::c_8;
constexpr uint32_t cb_sh = tt::CBIndex::c_9;
constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
constexpr uint32_t cb_eps = tt::CBIndex::c_11;
constexpr uint32_t cb_mean = tt::CBIndex::c_14;
constexpr uint32_t cb_xc = tt::CBIndex::c_16;
constexpr uint32_t cb_tmp = tt::CBIndex::c_17;
constexpr uint32_t cb_var = tt::CBIndex::c_19;
constexpr uint32_t cb_rstd = tt::CBIndex::c_20;

struct LnCbs {
    static constexpr uint32_t Kt = KT, x = cb_x, gamma = cb_sc, beta = cb_sh, scaler = cb_scaler, eps = cb_eps,
        mean = cb_mean, var = cb_var, rstd = cb_rstd, xc = cb_xc, tmp = cb_tmp;
};

void kernel_main() {
    const uint32_t nr = get_arg_val<uint32_t>(0);
    binary_op_init_common(cb_x, cb_scaler, cb_mean);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);
    for (uint32_t r = 0; r < nr; ++r) {
        ln_prologue::row_stats<LnCbs, true>();
        ln_prologue::stage<LnCbs, ln_prologue::MUL_COL, 4>(cb_xc, cb_rstd, cb_tmp);
        cb_pop_front(cb_xc, KT);
        cb_pop_front(cb_rstd, 1);
        cb_wait_front(cb_tmp, KT);
        cb_wait_front(cb_sc, KT);
        ln_prologue::stage<LnCbs, ln_prologue::MUL, 4>(cb_tmp, cb_sc, cb_xc);
        cb_pop_front(cb_tmp, KT);
        cb_pop_front(cb_sc, KT);
        cb_wait_front(cb_xc, KT);
        cb_wait_front(cb_sh, KT);
        reconfig_data_format(cb_xc, cb_sh);
        pack_reconfig_data_format(cb_out);
        add_tiles_init(cb_xc, cb_sh);
        cb_reserve_back(cb_out, KT);
        for (uint32_t i0 = 0; i0 < KT; i0 += 4) {
            const uint32_t n = (KT - i0 < 4) ? (KT - i0) : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) add_tiles(cb_xc, cb_sh, i0 + j, i0 + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_out);
            tile_regs_release();
        }
        cb_push_back(cb_out, KT);
        cb_pop_front(cb_xc, KT);
        cb_pop_front(cb_sh, KT);
    }
    cb_pop_front(cb_scaler, 1);
    cb_pop_front(cb_eps, 1);
}
