// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// s_ln_qkvg compute (tt_bio/s_track_fused.py):
//   Per row tile: two-pass fp32 LayerNorm via ln_prologue.hpp (LN_BLK=4, LN_FIDELITY=HiFi4, LN_RFID=HiFi2)
//   into cb_xn (bf16), then xn @ W_slice [KT, nc] (+ optional row-broadcast qkv_bias in fp32) into cb_out (bf16).
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#define LN_BLK 4
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "../common/ln_prologue.hpp"

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t MAX_NC = get_compile_time_arg_val(1);

constexpr uint32_t cb_w = tt::CBIndex::c_0;
constexpr uint32_t cb_xn = tt::CBIndex::c_1;
constexpr uint32_t cb_out = tt::CBIndex::c_2;
constexpr uint32_t cb_b = tt::CBIndex::c_3;
constexpr uint32_t cb_mm = tt::CBIndex::c_4;       // fp32 intermediate when adding bias (4 tiles)
constexpr uint32_t cb_x = tt::CBIndex::c_7;
constexpr uint32_t cb_gamma = tt::CBIndex::c_8;
constexpr uint32_t cb_beta = tt::CBIndex::c_9;
constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
constexpr uint32_t cb_eps = tt::CBIndex::c_11;
constexpr uint32_t cb_mean = tt::CBIndex::c_12;
constexpr uint32_t cb_var = tt::CBIndex::c_13;
constexpr uint32_t cb_rstd = tt::CBIndex::c_14;
constexpr uint32_t cb_xc = tt::CBIndex::c_16;
constexpr uint32_t cb_tmp = tt::CBIndex::c_17;

struct LnCbs {
    static constexpr uint32_t Kt = ::Kt, x = cb_x, gamma = cb_gamma, beta = cb_beta, scaler = cb_scaler,
        eps = cb_eps, mean = cb_mean, var = cb_var, rstd = cb_rstd, xc = cb_xc, tmp = cb_tmp;
};

void kernel_main() {
    const uint32_t nr = get_arg_val<uint32_t>(0);
    const uint32_t nc = get_arg_val<uint32_t>(1);
    const uint32_t has_bias = get_arg_val<uint32_t>(2);

    compute_kernel_hw_startup(cb_x, cb_out);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);
    cb_wait_front(cb_gamma, Kt);
    cb_wait_front(cb_beta, Kt);
    cb_wait_front(cb_w, Kt * nc);
    if (has_bias) cb_wait_front(cb_b, nc);

    for (uint32_t r = 0; r < nr; ++r) {
        cb_reserve_back(cb_xn, Kt);
        ln_prologue::layer_norm_row<LnCbs>(cb_xn, [](uint32_t i) { pack_tile<true>(0, cb_xn, i); });
        cb_push_back(cb_xn, Kt);

        cb_wait_front(cb_xn, Kt);
        cb_reserve_back(cb_out, MAX_NC);
        for (uint32_t j0 = 0; j0 < nc; j0 += 4) {
            const uint32_t w = (nc - j0 < 4) ? (nc - j0) : 4;
            mm_block_init_short(cb_xn, cb_w, false, w, 1, Kt);
            reconfig_data_format(cb_w, cb_xn);
            tile_regs_acquire();
            uint32_t widx = j0;
            for (uint32_t k = 0; k < Kt; ++k, widx += nc) {
                matmul_block(cb_xn, cb_w, k, widx, 0, false, w, 1, Kt);
            }
            tile_regs_commit();
            if (has_bias) {
                cb_reserve_back(cb_mm, w);
                pack_reconfig_data_format(cb_mm);
                tile_regs_wait();
                for (uint32_t j = 0; j < w; ++j) pack_tile(j, cb_mm);
                tile_regs_release();
                cb_push_back(cb_mm, w);

                cb_wait_front(cb_mm, w);
                reconfig_data_format(cb_mm, cb_b);
                pack_reconfig_data_format(cb_out);
                add_bcast_rows_init_short(cb_mm, cb_b);
                tile_regs_acquire();
                for (uint32_t j = 0; j < w; ++j) add_tiles_bcast_rows(cb_mm, cb_b, j, j0 + j, j);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < w; ++j) pack_tile<true>(j, cb_out, j0 + j);
                tile_regs_release();
                cb_pop_front(cb_mm, w);
            } else {
                pack_reconfig_data_format(cb_out);
                tile_regs_wait();
                for (uint32_t j = 0; j < w; ++j) pack_tile<true>(j, cb_out, j0 + j);
                tile_regs_release();
            }
        }
        cb_push_back(cb_out, MAX_NC);
        cb_pop_front(cb_xn, Kt);
    }
}
