// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gca_attn compute: fused single-tile multi-head cross-attention per token.
// All CBs are homogeneous bfloat16 with fp32 DEST accumulation (zero reconfig_data_format calls).
// Expects H <= 4 (single half-sync fp32 DEST holds all H heads at once).
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(1);
    const uint32_t nt = get_arg_val<uint32_t>(0);
    if (nt == 0) {
        return;
    }
    static_assert(H <= 4, "gca_attn requires H <= 4 for single half-sync fp32 DEST");

    constexpr uint32_t cb_q = 0;
    constexpr uint32_t cb_k = 1;
    constexpr uint32_t cb_v = 2;
    constexpr uint32_t cb_m = 3;
    constexpr uint32_t cb_sc = 10;
    constexpr uint32_t cb_sc2 = 11;
    constexpr uint32_t cb_max = 12;
    constexpr uint32_t cb_sum = 13;
    constexpr uint32_t cb_exp = 14;
    constexpr uint32_t cb_attn = 15;
    constexpr uint32_t cb_o = 16;
    constexpr uint32_t cb_one = 17;

    mm_init(cb_q, cb_k, cb_sc, 1);
    cb_wait_front(cb_one, 1);

    for (uint32_t t = 0; t < nt; ++t) {
        // 1. scores = Q @ K^T * scale -> cb_sc
        cb_wait_front(cb_q, H);
        cb_wait_front(cb_k, H);
        cb_reserve_back(cb_sc, H);
        mm_init_short(cb_q, cb_k, 1);
        binop_with_scalar_tile_init();
        tile_regs_acquire();
        for (uint32_t h = 0; h < H; ++h) {
            matmul_tiles(cb_q, cb_k, h, h, h);
            mul_unary_tile(h, SCALE_BITS);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t h = 0; h < H; ++h) {
            pack_tile(h, cb_sc);
        }
        tile_regs_release();
        cb_push_back(cb_sc, H);
        cb_pop_front(cb_q, H);
        cb_pop_front(cb_k, H);

        // 2. scores += mask -> cb_sc2
        cb_wait_front(cb_sc, H);
        cb_wait_front(cb_m, 1);
        cb_reserve_back(cb_sc2, H);
        add_tiles_init(cb_sc, cb_m);
        tile_regs_acquire();
        for (uint32_t h = 0; h < H; ++h) {
            add_tiles(cb_sc, cb_m, h, 0, h);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t h = 0; h < H; ++h) {
            pack_tile(h, cb_sc2);
        }
        tile_regs_release();
        cb_push_back(cb_sc2, H);
        cb_pop_front(cb_sc, H);
        cb_pop_front(cb_m, 1);

        // 3a. row max -> cb_max
        cb_wait_front(cb_sc2, H);
        cb_reserve_back(cb_max, H);
        tile_regs_acquire();
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(cb_sc2, cb_one, cb_max);
        for (uint32_t h = 0; h < H; ++h) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(cb_sc2, cb_one, h, 0, h);
        }
        reduce_uninit<true>(cb_sc2);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t h = 0; h < H; ++h) {
            pack_tile(h, cb_max);
        }
        tile_regs_release();
        cb_push_back(cb_max, H);

        // 3b. exp(scores - max) -> cb_exp
        cb_wait_front(cb_max, H);
        cb_reserve_back(cb_exp, H);
        sub_bcast_cols_init_short(cb_sc2, cb_max);
        exp_tile_init<false, false>();
        tile_regs_acquire();
        for (uint32_t h = 0; h < H; ++h) {
            sub_tiles_bcast_cols(cb_sc2, cb_max, h, h, h);
            exp_tile<false, false>(h);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t h = 0; h < H; ++h) {
            pack_tile(h, cb_exp);
        }
        tile_regs_release();
        cb_push_back(cb_exp, H);
        cb_pop_front(cb_sc2, H);
        cb_pop_front(cb_max, H);

        // 3c. inv_sum = 1 / sum(exp) -> cb_sum
        cb_wait_front(cb_exp, H);
        cb_reserve_back(cb_sum, H);
        tile_regs_acquire();
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_exp, cb_one, cb_sum);
        for (uint32_t h = 0; h < H; ++h) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_exp, cb_one, h, 0, h);
        }
        reduce_uninit<true>(cb_exp);
        recip_tile_init<false>();
        for (uint32_t h = 0; h < H; ++h) {
            recip_tile<false>(h, static_cast<int>(VectorMode::C));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t h = 0; h < H; ++h) {
            pack_tile(h, cb_sum);
        }
        tile_regs_release();
        cb_push_back(cb_sum, H);

        // 3d. attn = exp * inv_sum -> cb_attn
        cb_wait_front(cb_sum, H);
        cb_reserve_back(cb_attn, H);
        mul_bcast_cols_init_short(cb_exp, cb_sum);
        tile_regs_acquire();
        for (uint32_t h = 0; h < H; ++h) {
            mul_tiles_bcast_cols(cb_exp, cb_sum, h, h, h);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t h = 0; h < H; ++h) {
            pack_tile(h, cb_attn);
        }
        tile_regs_release();
        cb_push_back(cb_attn, H);
        cb_pop_front(cb_exp, H);
        cb_pop_front(cb_sum, H);

        // 4. out = attn @ V -> cb_o
        cb_wait_front(cb_attn, H);
        cb_wait_front(cb_v, H);
        cb_reserve_back(cb_o, H);
        mm_init_short(cb_attn, cb_v, 0);
        tile_regs_acquire();
        for (uint32_t h = 0; h < H; ++h) {
            matmul_tiles(cb_attn, cb_v, h, h, h);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t h = 0; h < H; ++h) {
            pack_tile(h, cb_o);
        }
        tile_regs_release();
        cb_push_back(cb_o, H);
        cb_pop_front(cb_attn, H);
        cb_pop_front(cb_v, H);
    }
    cb_pop_front(cb_one, 1);
}
