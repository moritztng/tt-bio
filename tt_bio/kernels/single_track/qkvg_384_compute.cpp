// SPDX-License-Identifier: Apache-2.0
// TRISC: Zero-RTA 8x12 (96-core) fused LN + qkv + gate compute for [1, 512, 384].
// LN cores (c=0,1) compute 1 row-tile of exact fp32 LayerNorm -> cb_a_loc while weights arrive.
// All cores wait for cb_a (24 tiles = row0[0..11], row1[12..23]) and cb_w0/cb_w1, then run
// continuous fp32-DST 2x2 matmul_block (+ cb_ones @ cb_bias for QKV cores).
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#define LN_BLK 4
#define LN_FAST_MEAN 1
#define LN_FAST_VAR 1
#define LN_PACK_BLK 1
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "../common/ln_prologue.hpp"

struct LnCbs {
    static constexpr uint32_t Kt = 12,
        x = tt::CBIndex::c_5, gamma = tt::CBIndex::c_6, beta = tt::CBIndex::c_7,
        scaler = tt::CBIndex::c_8, eps = tt::CBIndex::c_9, mean = tt::CBIndex::c_10,
        var = tt::CBIndex::c_11, rstd = tt::CBIndex::c_12, xc = tt::CBIndex::c_13,
        tmp = tt::CBIndex::c_15;
};

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);    // 12
    constexpr uint32_t IS_LN = get_compile_time_arg_val(1); // 1 on c=0,1 else 0
    constexpr uint32_t IS_Q = get_compile_time_arg_val(2);  // 1 on c=4..11 else 0
    constexpr uint32_t N_SUB = get_compile_time_arg_val(3); // 3 (Q) or 2 (G)

    constexpr uint32_t cb_a      = tt::CBIndex::c_0;
    constexpr uint32_t cb_w0     = tt::CBIndex::c_1;
    constexpr uint32_t cb_bias   = tt::CBIndex::c_2;
    constexpr uint32_t cb_w1     = tt::CBIndex::c_3;
    constexpr uint32_t cb_ones   = tt::CBIndex::c_4;
    constexpr uint32_t cb_x      = tt::CBIndex::c_5;
    constexpr uint32_t cb_gamma  = tt::CBIndex::c_6;
    constexpr uint32_t cb_beta   = tt::CBIndex::c_7;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_8;
    constexpr uint32_t cb_eps    = tt::CBIndex::c_9;
    constexpr uint32_t cb_mean   = tt::CBIndex::c_10;
    constexpr uint32_t cb_var    = tt::CBIndex::c_11;
    constexpr uint32_t cb_rstd   = tt::CBIndex::c_12;
    constexpr uint32_t cb_xc     = tt::CBIndex::c_13;
    constexpr uint32_t cb_a_loc  = tt::CBIndex::c_14;
    constexpr uint32_t cb_tmp    = tt::CBIndex::c_15;
    constexpr uint32_t cb_out    = tt::CBIndex::c_16;

    if constexpr (IS_LN) {
        binary_op_init_common(cb_x, cb_scaler, cb_mean);
        cb_wait_front(cb_scaler, 1);
        cb_wait_front(cb_eps, 1);
        cb_wait_front(cb_gamma, KT);
        cb_wait_front(cb_beta, KT);
        cb_reserve_back(cb_a_loc, KT);
        ln_prologue::layer_norm_row<LnCbs>(cb_a_loc, [](uint32_t){});
        cb_push_back(cb_a_loc, KT);
        cb_pop_front(cb_gamma, KT);
        cb_pop_front(cb_beta, KT);
        cb_pop_front(cb_scaler, 1);
        cb_pop_front(cb_eps, 1);
        reconfig_data_format(cb_w0, cb_a);
        pack_reconfig_data_format(cb_out);
        mm_block_init_short(cb_a, cb_w0, false, 2, 2, KT);
    } else {
        mm_block_init(cb_a, cb_w0, cb_out, false, 2, 2, KT);
    }

    if constexpr (IS_Q) {
        cb_wait_front(cb_ones, 2);
        cb_wait_front(cb_bias, 6);
    }
    cb_wait_front(cb_a, 2 * KT);
    cb_wait_front(cb_w0, N_SUB * 12);
    cb_wait_front(cb_w1, N_SUB * 12);

    for (uint32_t ns = 0; ns < N_SUB; ++ns) {
        const uint32_t w_off = ns * 12;
        tile_regs_acquire();
        for (uint32_t k = 0; k < 6; ++k)
            matmul_block(cb_a, cb_w0, k, w_off + k * 2, 0, false, 2, 2, KT);
        for (uint32_t k = 0; k < 6; ++k)
            matmul_block(cb_a, cb_w1, 6 + k, w_off + k * 2, 0, false, 2, 2, KT);
        if constexpr (IS_Q) {
            matmul_block(cb_ones, cb_bias, 0, ns * 2, 0, false, 2, 2, 1);
        }
        tile_regs_commit();
        cb_reserve_back(cb_out, 4);
        tile_regs_wait();
        pack_tile_block(0, cb_out, 4);
        tile_regs_release();
        cb_push_back(cb_out, 4);
    }

    cb_pop_front(cb_a, 2 * KT);
    cb_pop_front(cb_w0, N_SUB * 12);
    cb_pop_front(cb_w1, N_SUB * 12);
    if constexpr (IS_Q) {
        cb_pop_front(cb_ones, 2);
        cb_pop_front(cb_bias, 6);
    }
}
