// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_ln compute (tt_bio/pair_ln.py):
//   Stage-major batched two-pass fp32 LayerNorm (CMP_BATCH rows, BBLK tiles/DEST acquire).
//   Mode A (NW == 0): packs final +beta directly to out_cb (c_2, bf16).
//   Mode B (NW > 0, HM == 0 or 1): packs LN to xn_cb (c_1, bf16), runs batched matmul_block
//   against resident w_cb (c_0), and for HM=1 transposes the B bias tiles in one DEST acquire.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/transpose_wh.h"
#include "../common/ln_prologue.hpp"

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t NW = get_compile_time_arg_val(1);
#ifndef HM
#define HM 0
#endif
#ifndef HM_FOLD
#define HM_FOLD 0
#endif
#ifndef CMP_BATCH
#define CMP_BATCH 4
#endif
#ifndef BBLK
#define BBLK 4
#endif
#ifndef ABL
#define ABL 0
#endif

constexpr uint32_t w_cb = tt::CBIndex::c_0;
constexpr uint32_t xn_cb = tt::CBIndex::c_1;
constexpr uint32_t out_cb = tt::CBIndex::c_2;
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
constexpr uint32_t bias_cb = tt::CBIndex::c_18;

ALWI void row_mean_batch(uint32_t in, uint32_t out, uint32_t B, bool pop) {
    reconfig_data_format(in, cb_scaler);
    pack_reconfig_data_format(out);
    cb_wait_front(in, B * Kt);
    cb_reserve_back(out, B);
    tile_regs_acquire();
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(in, cb_scaler, out);
    MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t i = 0; i < Kt; ++i) {
            MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(in, cb_scaler, b)));
            UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(in, cb_scaler, b * Kt + i, 0)));
        }
    }
    reduce_uninit<true>();
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < B; ++b) pack_tile(b, out);
    tile_regs_release();
    cb_push_back(out, B);
    if (pop) cb_pop_front(in, B * Kt);
}

enum BatchOp { B_SUB_COL, B_MUL, B_MUL_COL, B_MUL_ROW, B_ADD_ROW };

template <BatchOp OP>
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
    cb_reserve_back(out, B * Kt);
    for (uint32_t row = 0; row < B; ++row) {
        const uint32_t base = row * Kt;
        for (uint32_t i0 = 0; i0 < Kt; i0 += BBLK) {
            const uint32_t n = (Kt - i0 < BBLK) ? (Kt - i0) : BBLK;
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
    cb_push_back(out, B * Kt);
}

ALWI void layer_norm_batch(uint32_t B, uint32_t dst_cb) {
    row_mean_batch(cb_x, cb_mean, B, false);
    cb_wait_front(cb_mean, B);
    stage_batch<B_SUB_COL>(cb_x, cb_mean, cb_xc, B);
    cb_pop_front(cb_x, B * Kt);
    cb_pop_front(cb_mean, B);
    cb_wait_front(cb_xc, B * Kt);
    stage_batch<B_MUL>(cb_xc, cb_xc, cb_tmp, B);
    row_mean_batch(cb_tmp, cb_var, B, true);
    cb_wait_front(cb_var, B);
    reconfig_data_format(cb_var, cb_eps);
    pack_reconfig_data_format(cb_rstd);
    add_tiles_init(cb_var, cb_eps);
    cb_reserve_back(cb_rstd, B);
    tile_regs_acquire();
    for (uint32_t b = 0; b < B; ++b) add_tiles(cb_var, cb_eps, b, 0, b);
    rsqrt_tile_init();
    for (uint32_t b = 0; b < B; ++b) rsqrt_tile(b);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < B; ++b) pack_tile(b, cb_rstd);
    tile_regs_release();
    cb_push_back(cb_rstd, B);
    cb_pop_front(cb_var, B);
    cb_wait_front(cb_rstd, B);
    stage_batch<B_MUL_COL>(cb_xc, cb_rstd, cb_tmp, B);
    cb_pop_front(cb_xc, B * Kt);
    cb_pop_front(cb_rstd, B);
    cb_wait_front(cb_tmp, B * Kt);
    stage_batch<B_MUL_ROW>(cb_tmp, cb_gamma, cb_xc, B);
    cb_pop_front(cb_tmp, B * Kt);
    cb_wait_front(cb_xc, B * Kt);
    stage_batch<B_ADD_ROW>(cb_xc, cb_beta, dst_cb, B);
    cb_pop_front(cb_xc, B * Kt);
}

void kernel_main() {
    const uint32_t nrows = get_arg_val<uint32_t>(0);

    if constexpr (NW > 0) {
        mm_init(xn_cb, w_cb, HM ? bias_cb : out_cb, 0);
        cb_wait_front(w_cb, Kt * NW);
    } else {
        binary_op_init_common(cb_x, cb_scaler, out_cb);
    }
    cb_wait_front(cb_gamma, Kt);
    cb_wait_front(cb_beta, Kt);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t r = 0; r < nrows; r += CMP_BATCH) {
        const uint32_t B = (nrows - r < CMP_BATCH) ? (nrows - r) : CMP_BATCH;
        if constexpr (ABL & 1) {
            constexpr uint32_t OT = (NW == 0) ? Kt : NW;
            cb_wait_front(cb_x, B * Kt);
            cb_pop_front(cb_x, B * Kt);
            cb_reserve_back(out_cb, B * OT);
            cb_push_back(out_cb, B * OT);
        } else if constexpr (NW == 0) {
            layer_norm_batch(B, out_cb);
        } else if constexpr (HM && NW == 1 && HM_FOLD) {
            // Folded gamma/beta into w_g = diag(gamma) @ W (w_cb) and b_w = beta @ W (cb_beta tile 0).
            // LN(x) @ W = ((x - mu) @ w_g) * rstd + b_w: moves rstd/gamma/beta from B*Kt input tiles
            // to just B output tiles (cuts 3 stage_batch passes / 12 DEST barriers / 48 L1 packs per batch).
            row_mean_batch(cb_x, cb_mean, B, false);
            cb_wait_front(cb_mean, B);
            stage_batch<B_SUB_COL>(cb_x, cb_mean, xn_cb, B);
            cb_pop_front(cb_x, B * Kt);
            cb_pop_front(cb_mean, B);
            cb_wait_front(xn_cb, B * Kt);
            stage_batch<B_MUL>(xn_cb, xn_cb, cb_tmp, B);
            row_mean_batch(cb_tmp, cb_var, B, true);
            cb_wait_front(cb_var, B);
            reconfig_data_format(cb_var, cb_eps);
            pack_reconfig_data_format(cb_rstd);
            add_tiles_init(cb_var, cb_eps);
            cb_reserve_back(cb_rstd, B);
            tile_regs_acquire();
            for (uint32_t b = 0; b < B; ++b) add_tiles(cb_var, cb_eps, b, 0, b);
            rsqrt_tile_init();
            for (uint32_t b = 0; b < B; ++b) rsqrt_tile(b);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) pack_tile(b, cb_rstd);
            tile_regs_release();
            cb_push_back(cb_rstd, B);
            cb_pop_front(cb_var, B);

            // (x - mu) @ w_g -> bias_cb (B bf16 tiles)
            cb_reserve_back(bias_cb, B);
            mm_block_init_short(xn_cb, w_cb, false, 1, B, Kt);
            reconfig_data_format(w_cb, xn_cb);
            pack_reconfig_data_format(bias_cb);
            tile_regs_acquire();
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_block(xn_cb, w_cb, k, k, 0, false, 1, B, Kt);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) pack_tile<true>(b, bias_cb, b);
            tile_regs_release();
            cb_pop_front(xn_cb, B * Kt);
            cb_push_back(bias_cb, B);

            // mul_bcast_cols(bias_cb, cb_rstd) -> cb_mean (B fp32 tiles)
            cb_wait_front(bias_cb, B);
            cb_wait_front(cb_rstd, B);
            cb_reserve_back(cb_mean, B);
            reconfig_data_format(bias_cb, cb_rstd);
            pack_reconfig_data_format(cb_mean);
            mul_bcast_cols_init_short(bias_cb, cb_rstd);
            ln_prologue::mul_math_init<BroadcastType::COL, LN_CFID>(bias_cb, cb_rstd);
            tile_regs_acquire();
            for (uint32_t b = 0; b < B; ++b) {
                ln_prologue::mul<BroadcastType::COL, LN_CFID>(bias_cb, cb_rstd, b, b, b);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) pack_tile(b, cb_mean);
            tile_regs_release();
            cb_pop_front(bias_cb, B);
            cb_pop_front(cb_rstd, B);
            cb_push_back(cb_mean, B);

            // add_bcast_rows(cb_mean, cb_beta[0]) -> bias_cb (B bf16 tiles)
            cb_wait_front(cb_mean, B);
            cb_reserve_back(bias_cb, B);
            reconfig_data_format(cb_mean, cb_beta);
            pack_reconfig_data_format(bias_cb);
            add_bcast_rows_init_short(cb_mean, cb_beta);
            tile_regs_acquire();
            for (uint32_t b = 0; b < B; ++b) add_tiles_bcast_rows(cb_mean, cb_beta, b, 0, b);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) pack_tile(b, bias_cb);
            tile_regs_release();
            cb_pop_front(cb_mean, B);
            cb_push_back(bias_cb, B);

            // head-major transpose -> out_cb (reconfig srcA from fp32 cb_mean back to bf16 bias_cb)
            cb_wait_front(bias_cb, B);
            cb_reserve_back(out_cb, B);
            reconfig_data_format(bias_cb, bias_cb);
            transpose_wh_init_short(bias_cb);
            pack_reconfig_data_format(out_cb);
            tile_regs_acquire();
            for (uint32_t b = 0; b < B; ++b) transpose_wh_tile(bias_cb, b, b);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) pack_tile<true>(b, out_cb, b);
            tile_regs_release();
            cb_pop_front(bias_cb, B);
            cb_push_back(out_cb, B);
        } else if constexpr (HM && NW == 1) {
            layer_norm_batch(B, xn_cb);
            cb_wait_front(xn_cb, B * Kt);
            cb_reserve_back(bias_cb, B);
            mm_block_init_short(xn_cb, w_cb, false, 1, B, Kt);
            reconfig_data_format(w_cb, xn_cb);
            pack_reconfig_data_format(bias_cb);
            tile_regs_acquire();
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_block(xn_cb, w_cb, k, k, 0, false, 1, B, Kt);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) pack_tile<true>(b, bias_cb, b);
            tile_regs_release();
            cb_pop_front(xn_cb, B * Kt);
            cb_push_back(bias_cb, B);

            cb_wait_front(bias_cb, B);
            cb_reserve_back(out_cb, B);
            transpose_wh_init_short(bias_cb);
            pack_reconfig_data_format(out_cb);
            tile_regs_acquire();
            for (uint32_t b = 0; b < B; ++b) transpose_wh_tile(bias_cb, b, b);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) pack_tile<true>(b, out_cb, b);
            tile_regs_release();
            cb_pop_front(bias_cb, B);
            cb_push_back(out_cb, B);
        } else {
            // Row-major projection (NW == 1 or 2)
            layer_norm_batch(B, xn_cb);
            cb_wait_front(xn_cb, B * Kt);
            cb_reserve_back(out_cb, B * NW);
            constexpr uint32_t RBLK = (NW == 1) ? 4 : 2;
            reconfig_data_format(w_cb, xn_cb);
            pack_reconfig_data_format(out_cb);
            for (uint32_t b0 = 0; b0 < B; b0 += RBLK) {
                const uint32_t rb = (B - b0 < RBLK) ? (B - b0) : RBLK;
                mm_block_init_short(xn_cb, w_cb, false, NW, rb, Kt);
                tile_regs_acquire();
                for (uint32_t k = 0; k < Kt; ++k) {
                    matmul_block(xn_cb, w_cb, b0 * Kt + k, k * NW, 0, false, NW, rb, Kt);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < rb * NW; ++t) pack_tile<true>(t, out_cb, b0 * NW + t);
                tile_regs_release();
            }
            cb_pop_front(xn_cb, B * Kt);
            cb_push_back(out_cb, B * NW);
        }
    }
}
