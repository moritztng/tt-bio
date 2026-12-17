// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched two-pass fp32 LayerNorm over B <= 4 row tiles (shared by s_track kernels).
// Same stage-major batching as kernels/pair_ln/compute.cpp (BBLK = 4 tiles/DEST acquire).
#pragma once
#include <cstdint>
#include "../common/ln_prologue.hpp"

namespace s_track {

enum BatchOp { B_SUB_COL, B_MUL, B_MUL_COL, B_MUL_ROW, B_ADD_ROW };

template <class C>
ALWI void row_mean_batch(uint32_t in, uint32_t out, uint32_t B, bool pop) {
    reconfig_data_format(in, C::scaler);
    pack_reconfig_data_format(out);
    cb_wait_front(in, B * C::Kt);
    cb_reserve_back(out, B);
    tile_regs_acquire();
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(in, C::scaler, out);
    MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t i = 0; i < C::Kt; ++i) {
            MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(in, C::scaler, b)));
            UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(in, C::scaler, b * C::Kt + i, 0)));
        }
    }
    reduce_uninit<true>();
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < B; ++b) pack_tile(b, out);
    tile_regs_release();
    cb_push_back(out, B);
    if (pop) cb_pop_front(in, B * C::Kt);
}

template <class C, BatchOp OP, uint32_t BBLK = 4>
ALWI void stage_batch(uint32_t a, uint32_t b_cb, uint32_t out, uint32_t B) {
    reconfig_data_format(a, b_cb);
    pack_reconfig_data_format(out);
    if constexpr (OP == B_SUB_COL) sub_bcast_cols_init_short(a, b_cb);
    if constexpr (OP == B_MUL) {
        mul_tiles_init(a, b_cb);
        ln_prologue::mul_math_init<BroadcastType::NONE, LN_QFID>(a, b_cb);
    }
    if constexpr (OP == B_MUL_COL) {
        mul_bcast_cols_init_short(a, b_cb);
        ln_prologue::mul_math_init<BroadcastType::COL, LN_CFID>(a, b_cb);
    }
    if constexpr (OP == B_MUL_ROW) {
        mul_bcast_rows_init_short(a, b_cb);
        ln_prologue::mul_math_init<BroadcastType::ROW, LN_GFID>(a, b_cb);
    }
    if constexpr (OP == B_ADD_ROW) add_bcast_rows_init_short(a, b_cb);
    cb_reserve_back(out, B * C::Kt);
    for (uint32_t row = 0; row < B; ++row) {
        const uint32_t base = row * C::Kt;
        for (uint32_t i0 = 0; i0 < C::Kt; i0 += BBLK) {
            const uint32_t n = (C::Kt - i0 < BBLK) ? (C::Kt - i0) : BBLK;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t i = i0 + j;
                if constexpr (OP == B_SUB_COL) sub_tiles_bcast_cols(a, b_cb, base + i, row, j);
                if constexpr (OP == B_MUL) ln_prologue::mul<BroadcastType::NONE, LN_QFID>(a, b_cb, base + i, base + i, j);
                if constexpr (OP == B_MUL_COL) ln_prologue::mul<BroadcastType::COL, LN_CFID>(a, b_cb, base + i, row, j);
                if constexpr (OP == B_MUL_ROW) ln_prologue::mul<BroadcastType::ROW, LN_GFID>(a, b_cb, base + i, i, j);
                if constexpr (OP == B_ADD_ROW) add_tiles_bcast_rows(a, b_cb, base + i, i, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, out);
            tile_regs_release();
        }
    }
    cb_push_back(out, B * C::Kt);
}

template <class C>
ALWI void layer_norm_batch(uint32_t B, uint32_t dst_cb) {
    row_mean_batch<C>(C::x, C::mean, B, false);
    cb_wait_front(C::mean, B);
    stage_batch<C, B_SUB_COL>(C::x, C::mean, C::xc, B);
    cb_pop_front(C::x, B * C::Kt);
    cb_pop_front(C::mean, B);
    cb_wait_front(C::xc, B * C::Kt);
    stage_batch<C, B_MUL>(C::xc, C::xc, C::tmp, B);
    row_mean_batch<C>(C::tmp, C::var, B, true);
    cb_wait_front(C::var, B);
    reconfig_data_format(C::var, C::eps);
    pack_reconfig_data_format(C::rstd);
    add_tiles_init(C::var, C::eps);
    cb_reserve_back(C::rstd, B);
    tile_regs_acquire();
    for (uint32_t b = 0; b < B; ++b) add_tiles(C::var, C::eps, b, 0, b);
    rsqrt_tile_init();
    for (uint32_t b = 0; b < B; ++b) rsqrt_tile(b);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < B; ++b) pack_tile(b, C::rstd);
    tile_regs_release();
    cb_push_back(C::rstd, B);
    cb_pop_front(C::var, B);
    cb_wait_front(C::rstd, B);
    stage_batch<C, B_MUL_COL>(C::xc, C::rstd, C::tmp, B);
    cb_pop_front(C::xc, B * C::Kt);
    cb_pop_front(C::rstd, B);
    cb_wait_front(C::tmp, B * C::Kt);
    stage_batch<C, B_MUL_ROW>(C::tmp, C::gamma, C::xc, B);
    cb_pop_front(C::tmp, B * C::Kt);
    cb_wait_front(C::xc, B * C::Kt);
    stage_batch<C, B_ADD_ROW>(C::xc, C::beta, dst_cb, B);
    cb_pop_front(C::xc, B * C::Kt);
}

}  // namespace s_track
