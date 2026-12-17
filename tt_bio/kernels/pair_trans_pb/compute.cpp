// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_trans_pb compute (tt_bio/pair_trans_pb.py):
//   Stage-major batched fused Transition(z) + optional APB._pair_bias.
//   Knobs:
//     - LN1P: 0 = 2-pass stock LN, 1 = 1-pass ones-mm + fused in-DST affine,
//             2 = 1-pass ones-mm + 4-stage batched affine (BroadcastType::NONE)
//     - SQ_BF16: 0 = fp32 cb_tmp for z^2, 1 = bf16 cb_tmp for z^2
//     - B_MODE: 0 = interleaved 1x4 fc1+fc2 (linear pack_tile_block, 1 batched gate),
//               1 = pair_swiglu_ws-style 1x4 fc1(next) + fc2(curr)*gate(curr) in-DST (no cb_fc2),
//               2 = interleaved 2x2 fc1+fc2 (linear pack_tile_block, 2x less w12/x unpack, 1 batched gate)
//     - FC3_SEP: 0 = seed_res per row, 1 = batched fc3 -> fp32 cb_fc3 + batched add_tiles
//     - PB_FOLD: 0 = 2-pass LN_pb + matmul, 1 = weight-folded 1-pass ones-mm APB._pair_bias
//     - STAGE_MASK: bit 0=LN_z, 1=fc1, 2=fc2, 3=gate, 4=fc3, 5=pb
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
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/transpose_wh.h"
#include "../common/ln_prologue.hpp"

#define WS_PACK_SILU 1
#define WS_SILU_LUT2 1
#if defined(TRISC_PACK)
#include "llk_math_eltwise_unary_sfpu_silu.h"
#endif
#include "../trimul_gin_moved/sigmoid_poly.hpp"

#ifndef HM
#define HM 0
#endif
#ifndef PB_FOLD
#define PB_FOLD 1
#endif
#ifndef LN1P
#define LN1P 1
#endif
#ifndef SQ_BF16
#define SQ_BF16 0
#endif
#ifndef CMP_BATCH
#define CMP_BATCH 4
#endif
#ifndef J_CHUNK
#define J_CHUNK 16
#endif
#ifndef B_MODE
#define B_MODE 0
#endif
#ifndef FC3_SEP
#define FC3_SEP 1
#endif
#ifndef MM2X2_FC3
#define MM2X2_FC3 0
#endif
#ifndef GATE_FID
#define GATE_FID MathFidelity::HiFi2
#endif
#ifndef DO_RESID
#define DO_RESID 1
#endif
#ifndef ABL
#define ABL 0
#endif
#ifndef STAGE_MASK
#define STAGE_MASK 63
#endif

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t NH = get_compile_time_arg_val(1);
constexpr uint32_t CT = get_compile_time_arg_val(2);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(3);

constexpr uint32_t cb_w12 = 0;
constexpr uint32_t cb_w3 = 1;
constexpr uint32_t cb_out = 2;
constexpr uint32_t cb_gate = 3;
constexpr uint32_t cb_fc2 = 4;
constexpr uint32_t cb_hid = 5;
constexpr uint32_t cb_x = 6;
constexpr uint32_t cb_xraw = 7;
constexpr uint32_t cb_gamma = 8;
constexpr uint32_t cb_beta = 9;
constexpr uint32_t cb_scaler = 10;
constexpr uint32_t cb_eps = 11;
constexpr uint32_t cb_mean = 12;
constexpr uint32_t cb_var = 13;
constexpr uint32_t cb_rstd = 14;
constexpr uint32_t cb_xc = 16;
constexpr uint32_t cb_tmp = 17;
constexpr uint32_t cb_fc3 = 18;
constexpr uint32_t cb_zb = 19;
constexpr uint32_t cb_wpb = 20;
constexpr uint32_t cb_gpb = 21;
constexpr uint32_t cb_bpb = 22;
constexpr uint32_t cb_pbtmp = 23;
constexpr uint32_t cb_pbout = 24;
constexpr uint32_t cb_pb2 = 25;
constexpr uint32_t cb_m1sq = 26;

ALWI void ones_mean_batch(uint32_t in_cb, uint32_t out_cb, uint32_t B, bool pop_in) {
    reconfig_data_format(cb_scaler, in_cb);
    pack_reconfig_data_format(out_cb);
    mm_block_init_short(in_cb, cb_scaler, false, 1, B, Kt);
    cb_wait_front(in_cb, B * Kt);
    cb_reserve_back(out_cb, B);
    tile_regs_acquire();
    for (uint32_t k = 0; k < Kt; ++k) {
        matmul_block(in_cb, cb_scaler, k, 0, 0, false, 1, B, Kt);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < B; ++b) pack_tile(b, out_cb);
    tile_regs_release();
    cb_push_back(out_cb, B);
    if (pop_in) cb_pop_front(in_cb, B * Kt);
}

ALWI void rstd_1p_batch(uint32_t src_cb, uint32_t B, bool pop_src, bool pop_mean, bool skip_m1_init) {
    // 1. m1 = src_cb @ cb_scaler -> fp32 cb_mean (all 32 cols populated!)
    if (!skip_m1_init) {
        reconfig_data_format(cb_scaler, src_cb);
        pack_reconfig_data_format(cb_mean);
        mm_block_init_short(src_cb, cb_scaler, false, 1, B, Kt);
    }
    cb_wait_front(src_cb, B * Kt);
    cb_reserve_back(cb_mean, B);
    tile_regs_acquire();
    for (uint32_t k = 0; k < Kt; ++k) {
        matmul_block(src_cb, cb_scaler, k, 0, 0, false, 1, B, Kt);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < B; ++b) pack_tile(b, cb_mean);
    tile_regs_release();
    cb_push_back(cb_mean, B);

    // 2. sq = src_cb * src_cb -> cb_tmp (fp32 or bf16 per SQ_BF16)
    reconfig_data_format(src_cb, src_cb);
    pack_reconfig_data_format(cb_tmp);
    mul_tiles_init(src_cb, src_cb);
    ln_prologue::mul_math_init<BroadcastType::NONE, LN_QFID>(src_cb, src_cb);
    cb_reserve_back(cb_tmp, B * Kt);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t base = b * Kt;
        tile_regs_acquire();
        for (uint32_t i = 0; i < Kt; ++i) {
            ln_prologue::mul<BroadcastType::NONE, LN_QFID>(src_cb, src_cb, base + i, base + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < Kt; ++i) pack_tile(i, cb_tmp);
        tile_regs_release();
    }
    cb_push_back(cb_tmp, B * Kt);
    if (pop_src) cb_pop_front(src_cb, B * Kt);

    // 3. m2 = cb_tmp @ cb_scaler -> fp32 cb_var (pops cb_tmp)
    ones_mean_batch(cb_tmp, cb_var, B, true);

    // 4. m1sq = m1 * m1 -> dedicated B-tile fp32 cb_m1sq
    cb_wait_front(cb_mean, B);
    reconfig_data_format(cb_mean, cb_mean);
    pack_reconfig_data_format(cb_m1sq);
    mul_tiles_init(cb_mean, cb_mean);
    ln_prologue::mul_math_init<BroadcastType::NONE, LN_QFID>(cb_mean, cb_mean);
    cb_reserve_back(cb_m1sq, B);
    tile_regs_acquire();
    for (uint32_t b = 0; b < B; ++b) {
        ln_prologue::mul<BroadcastType::NONE, LN_QFID>(cb_mean, cb_mean, b, b, b);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < B; ++b) pack_tile(b, cb_m1sq);
    tile_regs_release();
    cb_push_back(cb_m1sq, B);
    if (pop_mean) cb_pop_front(cb_mean, B);

    // 5. rstd = rsqrt(relu(m2 - m1^2) + eps) -> fp32 cb_rstd (all 32 cols populated!)
    cb_wait_front(cb_var, B);
    cb_wait_front(cb_m1sq, B);
    reconfig_data_format(cb_var, cb_m1sq);
    pack_reconfig_data_format(cb_rstd);
    sub_tiles_init(cb_var, cb_m1sq);
    cb_reserve_back(cb_rstd, B);
    tile_regs_acquire();
    for (uint32_t b = 0; b < B; ++b) sub_tiles(cb_var, cb_m1sq, b, b, b);
    relu_tile_init();
    for (uint32_t b = 0; b < B; ++b) relu_tile(b);
    binop_with_scalar_tile_init();
    for (uint32_t b = 0; b < B; ++b) add_unary_tile(b, EPS_BITS);
    rsqrt_tile_init();
    for (uint32_t b = 0; b < B; ++b) rsqrt_tile(b);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < B; ++b) pack_tile(b, cb_rstd);
    tile_regs_release();
    cb_push_back(cb_rstd, B);
    cb_pop_front(cb_var, B);
    cb_pop_front(cb_m1sq, B);
}

#if (LN1P == 0) || (HM && !PB_FOLD)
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
        tile_regs_acquire();
        for (uint32_t i = 0; i < Kt; ++i) {
            if constexpr (OP == B_SUB_COL) sub_tiles_bcast_cols(a, b_cb, base + i, row, i);
            if constexpr (OP == B_MUL) ln_prologue::mul<BroadcastType::NONE, LN_QFID>(a, b_cb, base + i, base + i, i);
            if constexpr (OP == B_MUL_COL) ln_prologue::mul<BroadcastType::COL, LN_CFID>(a, b_cb, base + i, row, i);
            if constexpr (OP == B_MUL_ROW) ln_prologue::mul<BroadcastType::ROW, LN_GFID>(a, b_cb, base + i, i, i);
            if constexpr (OP == B_ADD_ROW) add_tiles_bcast_rows(a, b_cb, base + i, i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < Kt; ++i) pack_tile(i, out);
        tile_regs_release();
    }
    cb_push_back(out, B * Kt);
}

ALWI void layer_norm_2p_batch(uint32_t src_cb, uint32_t g_cb, uint32_t b_cb, uint32_t dst_cb, uint32_t B, bool pop_src) {
    row_mean_batch(src_cb, cb_mean, B, false);
    cb_wait_front(cb_mean, B);
    stage_batch<B_SUB_COL>(src_cb, cb_mean, cb_xc, B);
    if (pop_src) cb_pop_front(src_cb, B * Kt);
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
    stage_batch<B_MUL_ROW>(cb_tmp, g_cb, cb_xc, B);
    cb_pop_front(cb_tmp, B * Kt);
    cb_wait_front(cb_xc, B * Kt);
    stage_batch<B_ADD_ROW>(cb_xc, b_cb, dst_cb, B);
    cb_pop_front(cb_xc, B * Kt);
}
#endif

#if LN1P == 1
// 1-pass ones-mm + fused in-DST affine: ZERO intermediate L1 writes for xc/norm/gamma!
ALWI void layer_norm_1p_indst(uint32_t src_cb, uint32_t g_cb, uint32_t b_cb, uint32_t dst_cb, uint32_t B, bool pop_src) {
    rstd_1p_batch(src_cb, B, /*pop_src=*/false, /*pop_mean=*/false, /*skip_m1_init=*/false);
    cb_wait_front(cb_rstd, B);
    pack_reconfig_data_format(dst_cb);
    cb_reserve_back(dst_cb, B * Kt);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t base = b * Kt;
        tile_regs_acquire();
        // 1. z - m1 (BroadcastType::NONE: all 32 cols of cb_mean hold m1)
        reconfig_data_format(src_cb, cb_mean);
        sub_tiles_init(src_cb, cb_mean);
        for (uint32_t i = 0; i < Kt; ++i) sub_tiles(src_cb, cb_mean, base + i, b, i);

        // 2. * rstd (DEST_TO_SRCB, BroadcastType::NONE: all 32 cols of cb_rstd hold rstd)
        reconfig_data_format(cb_rstd, g_cb);
        UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
            false, false, cb_rstd)));
        MATH((llk_math_eltwise_binary_init<ELWMUL, BroadcastType::NONE, LN_CFID,
                                           EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
        for (uint32_t i = 0; i < Kt; ++i) {
            UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_rstd, b)));
            MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, LN_CFID,
                                          EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_rstd, cb_rstd, i, true)));
        }

        // 3. * gamma (bcast_row0_tiles already filled all 32 rows -> BroadcastType::NONE!)
        reconfig_data_format_srca(cb_rstd, g_cb);
        UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
            false, false, g_cb)));
        MATH((llk_math_eltwise_binary_init<ELWMUL, BroadcastType::NONE, LN_GFID,
                                           EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
        for (uint32_t i = 0; i < Kt; ++i) {
            UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(g_cb, i)));
            MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, LN_GFID,
                                          EltwiseBinaryReuseDestType::DEST_TO_SRCB>(g_cb, g_cb, i, true)));
        }

        // 4. + beta (same bf16 srcA format -> no reconfig!)
        UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
            false, false, b_cb)));
        MATH((llk_math_eltwise_binary_init<ELWADD, BroadcastType::NONE, MathFidelity::HiFi4,
                                           EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
        for (uint32_t i = 0; i < Kt; ++i) {
            UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(b_cb, i)));
            MATH((llk_math_eltwise_binary<ELWADD, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
                                          EltwiseBinaryReuseDestType::DEST_TO_SRCB>(b_cb, b_cb, i, true)));
        }

        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < Kt; ++i) pack_tile<true>(i, dst_cb, base + i);
        tile_regs_release();
    }
    cb_push_back(dst_cb, B * Kt);
    cb_pop_front(cb_mean, B);
    cb_pop_front(cb_rstd, B);
    if (pop_src) cb_pop_front(src_cb, B * Kt);
}
#endif

#if LN1P == 2
// 1-pass ones-mm + 2-stage batched (BroadcastType::NONE):
//   Stage 1: (z - m1) * rstd -> bf16 cb_xc (or fp32 cb_xc)
//   Stage 2: cb_xc * gamma + beta -> bf16 dst_cb
ALWI void layer_norm_1p_batched(uint32_t src_cb, uint32_t g_cb, uint32_t b_cb, uint32_t dst_cb, uint32_t B, bool pop_src) {
    rstd_1p_batch(src_cb, B, /*pop_src=*/false, /*pop_mean=*/false, /*skip_m1_init=*/false);
    cb_wait_front(cb_rstd, B);
    // Stage 1: sub(z, m1) -> cb_xc (all B rows, 1 init)
    reconfig_data_format(src_cb, cb_mean);
    pack_reconfig_data_format(cb_xc);
    sub_tiles_init(src_cb, cb_mean);
    cb_reserve_back(cb_xc, B * Kt);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t base = b * Kt;
        tile_regs_acquire();
        for (uint32_t i = 0; i < Kt; ++i) sub_tiles(src_cb, cb_mean, base + i, b, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < Kt; ++i) pack_tile(i, cb_xc);
        tile_regs_release();
    }
    cb_push_back(cb_xc, B * Kt);
    cb_pop_front(cb_mean, B);
    if (pop_src) cb_pop_front(src_cb, B * Kt);

    // Stage 2: mul(cb_xc, cb_rstd) -> cb_tmp (all B rows, 1 init)
    cb_wait_front(cb_xc, B * Kt);
    reconfig_data_format(cb_xc, cb_rstd);
    pack_reconfig_data_format(cb_tmp);
    mul_tiles_init(cb_xc, cb_rstd);
    ln_prologue::mul_math_init<BroadcastType::NONE, LN_CFID>(cb_xc, cb_rstd);
    cb_reserve_back(cb_tmp, B * Kt);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t base = b * Kt;
        tile_regs_acquire();
        for (uint32_t i = 0; i < Kt; ++i) {
            ln_prologue::mul<BroadcastType::NONE, LN_CFID>(cb_xc, cb_rstd, base + i, b, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < Kt; ++i) pack_tile(i, cb_tmp);
        tile_regs_release();
    }
    cb_push_back(cb_tmp, B * Kt);
    cb_pop_front(cb_xc, B * Kt);
    cb_pop_front(cb_rstd, B);

    // Stage 3: mul(cb_tmp, g_cb) -> cb_xc (all B rows, 1 init)
    cb_wait_front(cb_tmp, B * Kt);
    reconfig_data_format(cb_tmp, g_cb);
    pack_reconfig_data_format(cb_xc);
    mul_tiles_init(cb_tmp, g_cb);
    ln_prologue::mul_math_init<BroadcastType::NONE, LN_GFID>(cb_tmp, g_cb);
    cb_reserve_back(cb_xc, B * Kt);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t base = b * Kt;
        tile_regs_acquire();
        for (uint32_t i = 0; i < Kt; ++i) {
            ln_prologue::mul<BroadcastType::NONE, LN_GFID>(cb_tmp, g_cb, base + i, i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < Kt; ++i) pack_tile(i, cb_xc);
        tile_regs_release();
    }
    cb_push_back(cb_xc, B * Kt);
    cb_pop_front(cb_tmp, B * Kt);

    // Stage 4: add(cb_xc, b_cb) -> dst_cb (all B rows, 1 init)
    cb_wait_front(cb_xc, B * Kt);
    reconfig_data_format(cb_xc, b_cb);
    pack_reconfig_data_format(dst_cb);
    add_tiles_init(cb_xc, b_cb);
    cb_reserve_back(dst_cb, B * Kt);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t base = b * Kt;
        tile_regs_acquire();
        for (uint32_t i = 0; i < Kt; ++i) add_tiles(cb_xc, b_cb, base + i, i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < Kt; ++i) pack_tile(i, dst_cb);
        tile_regs_release();
    }
    cb_push_back(dst_cb, B * Kt);
    cb_pop_front(cb_xc, B * Kt);
}
#endif

ALWI void pack_silu_block4(uint32_t dst_cb) {
    cb_reserve_back(dst_cb, 4);
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
        semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    for (uint32_t i = 0; i < 4; ++i) silu_lut2_tile_pack_nostall(i);
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    pack_tile_block(0, dst_cb, 4);
    tile_regs_release();
    cb_push_back(dst_cb, 4);
}

void kernel_main() {
    static_assert(Kt == 4 && CT == 4 && NH % 4 == 0 && J_CHUNK % 4 == 0 && NH % J_CHUNK == 0);
    const uint32_t nrows = get_arg_val<uint32_t>(0);
    if (nrows == 0) return;

    mm_block_init(cb_x, cb_w12, cb_gate, false, 4, 1, Kt);
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));

    cb_wait_front(cb_w12, Kt * 2 * NH);
    cb_wait_front(cb_w3, NH * CT);
    cb_wait_front(cb_gamma, Kt);
    cb_wait_front(cb_beta, Kt);
    cb_wait_front(cb_scaler, 1);
#if (LN1P == 0) || (HM && !PB_FOLD)
    cb_wait_front(cb_eps, 1);
#endif
#if HM
    cb_wait_front(cb_wpb, Kt);
#if PB_FOLD
    cb_wait_front(cb_bpb, 1);
#else
    cb_wait_front(cb_gpb, Kt);
    cb_wait_front(cb_bpb, Kt);
#endif
#endif

    for (uint32_t r = 0; r < nrows; r += CMP_BATCH) {
        const uint32_t B = (nrows - r < CMP_BATCH) ? (nrows - r) : CMP_BATCH;

        if constexpr (ABL & 1) {
            cb_wait_front(cb_xraw, B * Kt);
            cb_pop_front(cb_xraw, B * Kt);
            cb_reserve_back(cb_out, B * CT);
            cb_push_back(cb_out, B * CT);
#if HM
            cb_reserve_back(cb_pbout, B);
            cb_push_back(cb_pbout, B);
#endif
            continue;
        }

        // ============================================================
        // STAGE A: LayerNorm(z) (cb_xraw -> cb_x; keep cb_xraw if DO_RESID!)
        // ============================================================
        if constexpr (STAGE_MASK & 1) {
#if LN1P == 1
            layer_norm_1p_indst(cb_xraw, cb_gamma, cb_beta, cb_x, B, /*pop_src=*/!(DO_RESID));
#elif LN1P == 2
            layer_norm_1p_batched(cb_xraw, cb_gamma, cb_beta, cb_x, B, /*pop_src=*/!(DO_RESID));
#else
            layer_norm_2p_batch(cb_xraw, cb_gamma, cb_beta, cb_x, B, /*pop_src=*/!(DO_RESID));
#endif
        } else {
            cb_wait_front(cb_xraw, B * Kt);
            if constexpr (!DO_RESID) cb_pop_front(cb_xraw, B * Kt);
            cb_reserve_back(cb_x, B * Kt);
            cb_push_back(cb_x, B * Kt);
        }
        cb_wait_front(cb_x, B * Kt);

        // ============================================================
        // STAGE B: SwiGLU (fc1 + silu + fc2 + gate -> cb_hid)
        // ============================================================
        if constexpr (STAGE_MASK & 14) {
            silu_lut2_init_pack();
#if B_MODE == 1
            // B_MODE == 1: pair_swiglu_ws-style fc1(next) + fc2(curr)*gate(curr) in-DST (NO cb_fc2!)
            const uint32_t ng = NH >> 2;
            const uint32_t nblk = B * ng;
            auto do_fc1 = [&](uint32_t idx) {
                const uint32_t b = idx / ng;
                const uint32_t j = (idx - b * ng) << 2;
                const uint32_t xbase = b * Kt;
                mm_block_init_short(cb_x, cb_w12, false, 4, 1, Kt);
                reconfig_data_format(cb_w12, cb_x);
                tile_regs_acquire();
                if constexpr (STAGE_MASK & 2) {
                    for (uint32_t k = 0; k < Kt; ++k) {
                        matmul_block(cb_x, cb_w12, xbase + k, k * 2 * NH + j, 0, false, 4, 1, Kt);
                    }
                }
                tile_regs_commit();
                pack_silu_block4(cb_gate);
            };
            pack_reconfig_data_format(cb_gate);
            do_fc1(0);
            for (uint32_t idx = 0; idx < nblk; ++idx) {
                if (idx + 1 < nblk) {
                    do_fc1(idx + 1);
                } else {
                    mm_block_init_short(cb_x, cb_w12, false, 4, 1, Kt);
                    reconfig_data_format(cb_w12, cb_x);
                }
                const uint32_t b = idx / ng;
                const uint32_t j = (idx - b * ng) << 2;
                const uint32_t xbase = b * Kt;
                tile_regs_acquire();
                if constexpr (STAGE_MASK & 4) {
                    for (uint32_t k = 0; k < Kt; ++k) {
                        matmul_block(cb_x, cb_w12, xbase + k, k * 2 * NH + NH + j, 0, false, 4, 1, Kt);
                    }
                }
                cb_wait_front(cb_gate, 4);
                if constexpr (STAGE_MASK & 8) {
                    reconfig_data_format_srca(cb_w12, cb_gate);
                    UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                        false, false, cb_gate)));
                    MATH((llk_math_eltwise_binary_init<ELWMUL, BroadcastType::NONE, GATE_FID,
                                                       EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
                    for (uint32_t i = 0; i < 4; ++i) {
                        UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                            cb_gate, i)));
                        MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, GATE_FID,
                                                      EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gate, cb_gate, i,
                                                                                                true)));
                    }
                }
                cb_pop_front(cb_gate, 4);
                tile_regs_commit();
                cb_reserve_back(cb_hid, 4);
                tile_regs_wait();
                pack_tile_block(0, cb_hid, 4);
                tile_regs_release();
                cb_push_back(cb_hid, 4);
            }
#else
            // B_MODE == 0 (interleaved 1x4) or B_MODE == 2 (interleaved 2x2):
            //   Alternates fc1 and fc2 in ONE mm_block_init_short (ZERO reconfigs!),
            //   100% overlapping pack-thread LUT2 SiLU with fc2 MATH, then runs 1 batched gate pass!
            if constexpr (J_CHUNK < NH) {
                cb_reserve_back(cb_hid, B * NH);
            }
            for (uint32_t j0 = 0; j0 < NH; j0 += J_CHUNK) {
                const bool use2x2 = (B_MODE == 2) && ((B & 1) == 0);
                reconfig_data_format(cb_w12, cb_x);
                pack_reconfig_data_format(cb_gate);
                if (use2x2) {
                    mm_block_init_short(cb_x, cb_w12, false, 2, 2, Kt);
                } else {
                    mm_block_init_short(cb_x, cb_w12, false, 4, 1, Kt);
                }

                if (use2x2) {
                    for (uint32_t b = 0; b < B; b += 2) {
                        const uint32_t xbase = b * Kt;
                        for (uint32_t jj = 0; jj < J_CHUNK; jj += 2) {
                            const uint32_t j = j0 + jj;
                            // fc1 (2x2) -> pack_silu_block4(cb_gate)
                            if constexpr (STAGE_MASK & 2) {
                                tile_regs_acquire();
                                for (uint32_t k = 0; k < Kt; ++k) {
                                    matmul_block(cb_x, cb_w12, xbase + k, k * 2 * NH + j, 0, false, 2, 2, Kt);
                                }
                                tile_regs_commit();
                                pack_silu_block4(cb_gate);
                            } else {
                                cb_reserve_back(cb_gate, 4);
                                cb_push_back(cb_gate, 4);
                            }
                            // fc2 (2x2) -> pack_tile_block(cb_fc2)
                            if constexpr (STAGE_MASK & 4) {
                                tile_regs_acquire();
                                for (uint32_t k = 0; k < Kt; ++k) {
                                    matmul_block(cb_x, cb_w12, xbase + k, k * 2 * NH + NH + j, 0, false, 2, 2, Kt);
                                }
                                tile_regs_commit();
                                cb_reserve_back(cb_fc2, 4);
                                tile_regs_wait();
                                pack_tile_block(0, cb_fc2, 4);
                                tile_regs_release();
                                cb_push_back(cb_fc2, 4);
                            } else {
                                cb_reserve_back(cb_fc2, 4);
                                cb_push_back(cb_fc2, 4);
                            }
                        }
                    }
                } else {
                    for (uint32_t b = 0; b < B; ++b) {
                        const uint32_t xbase = b * Kt;
                        for (uint32_t jj = 0; jj < J_CHUNK; jj += 4) {
                            const uint32_t j = j0 + jj;
                            // fc1 (1x4) -> pack_silu_block4(cb_gate)
                            if constexpr (STAGE_MASK & 2) {
                                tile_regs_acquire();
                                for (uint32_t k = 0; k < Kt; ++k) {
                                    matmul_block(cb_x, cb_w12, xbase + k, k * 2 * NH + j, 0, false, 4, 1, Kt);
                                }
                                tile_regs_commit();
                                pack_silu_block4(cb_gate);
                            } else {
                                cb_reserve_back(cb_gate, 4);
                                cb_push_back(cb_gate, 4);
                            }
                            // fc2 (1x4) -> pack_tile_block(cb_fc2)
                            if constexpr (STAGE_MASK & 4) {
                                tile_regs_acquire();
                                for (uint32_t k = 0; k < Kt; ++k) {
                                    matmul_block(cb_x, cb_w12, xbase + k, k * 2 * NH + NH + j, 0, false, 4, 1, Kt);
                                }
                                tile_regs_commit();
                                cb_reserve_back(cb_fc2, 4);
                                tile_regs_wait();
                                pack_tile_block(0, cb_fc2, 4);
                                tile_regs_release();
                                cb_push_back(cb_fc2, 4);
                            } else {
                                cb_reserve_back(cb_fc2, 4);
                                cb_push_back(cb_fc2, 4);
                            }
                        }
                    }
                }

                // Batched gate mul: cb_fc2 * cb_gate -> cb_hid (1 init for all B * J_CHUNK tiles!)
                cb_wait_front(cb_gate, B * J_CHUNK);
                cb_wait_front(cb_fc2, B * J_CHUNK);
                if constexpr (STAGE_MASK & 8) {
                    reconfig_data_format(cb_fc2, cb_gate);
                    mul_tiles_init(cb_fc2, cb_gate);
                    ln_prologue::mul_math_init<BroadcastType::NONE, GATE_FID>(cb_fc2, cb_gate);
                    if (use2x2) {
                        if constexpr (J_CHUNK == NH) cb_reserve_back(cb_hid, B * NH);
                        uint32_t idx = 0;
                        for (uint32_t b = 0; b < B; b += 2) {
                            for (uint32_t jj = 0; jj < J_CHUNK; jj += 2, idx += 4) {
                                const uint32_t r0i = b * NH + j0 + jj;
                                const uint32_t r1i = (b + 1) * NH + j0 + jj;
                                tile_regs_acquire();
                                for (uint32_t i = 0; i < 4; ++i) {
                                    ln_prologue::mul<BroadcastType::NONE, GATE_FID>(
                                        cb_fc2, cb_gate, idx + i, idx + i, i);
                                }
                                tile_regs_commit();
                                tile_regs_wait();
                                pack_tile<true>(0, cb_hid, r0i);
                                pack_tile<true>(1, cb_hid, r0i + 1);
                                pack_tile<true>(2, cb_hid, r1i);
                                pack_tile<true>(3, cb_hid, r1i + 1);
                                tile_regs_release();
                            }
                        }
                        if constexpr (J_CHUNK == NH) cb_push_back(cb_hid, B * NH);
                    } else if constexpr (J_CHUNK == NH) {
                        const uint32_t n4 = (B * NH) >> 2;
                        for (uint32_t t = 0; t < n4; ++t) {
                            const uint32_t idx = t << 2;
                            tile_regs_acquire();
                            for (uint32_t i = 0; i < 4; ++i) {
                                ln_prologue::mul<BroadcastType::NONE, GATE_FID>(
                                    cb_fc2, cb_gate, idx + i, idx + i, i);
                            }
                            tile_regs_commit();
                            cb_reserve_back(cb_hid, 4);
                            tile_regs_wait();
                            pack_tile_block(0, cb_hid, 4);
                            tile_regs_release();
                            cb_push_back(cb_hid, 4);
                        }
                    } else {
                        for (uint32_t b = 0; b < B; ++b) {
                            for (uint32_t jj = 0; jj < J_CHUNK; jj += 4) {
                                const uint32_t idx = b * J_CHUNK + jj;
                                const uint32_t hidx = b * NH + j0 + jj;
                                tile_regs_acquire();
                                for (uint32_t i = 0; i < 4; ++i) {
                                    ln_prologue::mul<BroadcastType::NONE, GATE_FID>(
                                        cb_fc2, cb_gate, idx + i, idx + i, i);
                                }
                                tile_regs_commit();
                                tile_regs_wait();
                                for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, cb_hid, hidx + i);
                                tile_regs_release();
                            }
                        }
                    }
                } else if constexpr (J_CHUNK == NH) {
                    cb_reserve_back(cb_hid, B * NH);
                    cb_push_back(cb_hid, B * NH);
                }
                cb_pop_front(cb_gate, B * J_CHUNK);
                cb_pop_front(cb_fc2, B * J_CHUNK);
            }
            if constexpr (J_CHUNK < NH) {
                cb_push_back(cb_hid, B * NH);
            }
#endif
        } else {
            cb_reserve_back(cb_hid, B * NH);
            cb_push_back(cb_hid, B * NH);
        }
        cb_pop_front(cb_x, B * Kt);

        // ------------------------------------------------------------
        // fc3 + residual z (cb_xraw) -> cb_out [+ cb_zb when HM=1]
        // ------------------------------------------------------------
        cb_wait_front(cb_hid, B * NH);
        if constexpr (STAGE_MASK & 16) {
#if DO_RESID && FC3_SEP
            const bool use2x2 = (MM2X2_FC3 != 0) && ((B & 1) == 0);
            reconfig_data_format(cb_w3, cb_hid);
            pack_reconfig_data_format(cb_fc3);
            if (use2x2) {
                mm_block_init_short(cb_hid, cb_w3, false, 2, 2, NH);
                cb_reserve_back(cb_fc3, B * CT);
                for (uint32_t b = 0; b < B; b += 2) {
                    const uint32_t hbase = b * NH;
                    for (uint32_t c = 0; c < CT; c += 2) {
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < NH; ++k) {
                            matmul_block(cb_hid, cb_w3, hbase + k, k * CT + c, 0, false, 2, 2, NH);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile<true>(0, cb_fc3, b * CT + c);
                        pack_tile<true>(1, cb_fc3, b * CT + c + 1);
                        pack_tile<true>(2, cb_fc3, (b + 1) * CT + c);
                        pack_tile<true>(3, cb_fc3, (b + 1) * CT + c + 1);
                        tile_regs_release();
                    }
                }
                cb_push_back(cb_fc3, B * CT);
            } else {
                mm_block_init_short(cb_hid, cb_w3, false, CT, 1, NH);
                cb_reserve_back(cb_fc3, B * CT);
                for (uint32_t b = 0; b < B; ++b) {
                    const uint32_t hbase = b * NH;
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < NH; ++k) {
                        matmul_block(cb_hid, cb_w3, hbase + k, k * CT, 0, false, CT, 1, NH);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t c = 0; c < CT; ++c) pack_tile(c, cb_fc3);
                    tile_regs_release();
                }
                cb_push_back(cb_fc3, B * CT);
            }
            cb_pop_front(cb_hid, B * NH);
            cb_wait_front(cb_fc3, B * CT);
            reconfig_data_format(cb_fc3, cb_xraw);
            pack_reconfig_data_format(cb_out);
            add_tiles_init(cb_fc3, cb_xraw);
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t base = b * CT;
                tile_regs_acquire();
                for (uint32_t c = 0; c < CT; ++c) add_tiles(cb_fc3, cb_xraw, base + c, base + c, c);
                tile_regs_commit();
                cb_reserve_back(cb_out, CT);
#if HM
                cb_reserve_back(cb_zb, CT);
#endif
                tile_regs_wait();
                pack_tile_block(0, cb_out, CT);
#if HM
                pack_tile_block(0, cb_zb, CT);
#endif
                tile_regs_release();
                cb_push_back(cb_out, CT);
#if HM
                cb_push_back(cb_zb, CT);
#endif
            }
            cb_pop_front(cb_fc3, B * CT);
            cb_pop_front(cb_xraw, B * Kt);
#else
            reconfig_data_format_srcb(cb_hid);
            pack_reconfig_data_format(cb_out);
#if !DO_RESID
            mm_block_init_short(cb_hid, cb_w3, false, CT, 1, NH);
            reconfig_data_format(cb_w3, cb_hid);
#endif
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t hbase = b * NH;
                const uint32_t rbase = b * CT;
                tile_regs_acquire();
#if DO_RESID
                copy_tile_to_dst_init_short(cb_xraw);
                reconfig_data_format_srca(cb_w3, cb_xraw);
                for (uint32_t c = 0; c < CT; ++c) copy_tile(cb_xraw, rbase + c, c);
                mm_block_init_short(cb_hid, cb_w3, false, CT, 1, NH);
                reconfig_data_format_srca(cb_xraw, cb_w3);
#endif
                for (uint32_t k = 0; k < NH; ++k) {
                    matmul_block(cb_hid, cb_w3, hbase + k, k * CT, 0, false, CT, 1, NH);
                }
                tile_regs_commit();
                cb_reserve_back(cb_out, CT);
#if HM
                cb_reserve_back(cb_zb, CT);
#endif
                tile_regs_wait();
                pack_tile_block(0, cb_out, CT);
#if HM
                pack_tile_block(0, cb_zb, CT);
#endif
                tile_regs_release();
                cb_push_back(cb_out, CT);
#if HM
                cb_push_back(cb_zb, CT);
#endif
            }
            cb_pop_front(cb_hid, B * NH);
#if DO_RESID
            cb_pop_front(cb_xraw, B * Kt);
#endif
#endif
        } else {
            cb_pop_front(cb_hid, B * NH);
#if DO_RESID
            cb_pop_front(cb_xraw, B * Kt);
#endif
            cb_reserve_back(cb_out, B * CT);
            cb_push_back(cb_out, B * CT);
#if HM
            cb_reserve_back(cb_zb, B * CT);
            cb_push_back(cb_zb, B * CT);
#endif
        }

        // ============================================================
        // STAGE C (HM == 1): Fused APB._pair_bias epilogue on cb_zb
        // ============================================================
#if HM
        if constexpr (STAGE_MASK & 32) {
#if PB_FOLD
            // Weight-folded 1-pass APB._pair_bias with ones-mm + dedicated cb_pb2/cb_m1sq:
            cb_wait_front(cb_zb, B * Kt);
            // 1. P = z' @ W_pb_c -> fp32 cb_pbtmp (1 acquire!)
            reconfig_data_format(cb_wpb, cb_zb);
            pack_reconfig_data_format(cb_pbtmp);
            mm_block_init_short(cb_zb, cb_wpb, false, 1, B, Kt);
            cb_reserve_back(cb_pbtmp, B);
            tile_regs_acquire();
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_block(cb_zb, cb_wpb, k, k, 0, false, 1, B, Kt);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) pack_tile(b, cb_pbtmp);
            tile_regs_release();
            cb_push_back(cb_pbtmp, B);

            // 2-4. rstd(z') via shared ones-mm 1-pass (reuses exact same bf16xbf16 mm_block init for m1!)
            rstd_1p_batch(cb_zb, B, /*pop_src=*/true, /*pop_mean=*/true, /*skip_m1_init=*/true);

            // 5. pb = P * rstd + b_pb -> dedicated B-tile bf16 cb_pb2 (NO bcast_cols needed!)
            cb_wait_front(cb_pbtmp, B);
            cb_wait_front(cb_rstd, B);
            reconfig_data_format(cb_pbtmp, cb_rstd);
            pack_reconfig_data_format(cb_pb2);
            mul_tiles_init(cb_pbtmp, cb_rstd);
            ln_prologue::mul_math_init<BroadcastType::NONE, MathFidelity::HiFi4>(cb_pbtmp, cb_rstd);
            cb_reserve_back(cb_pb2, B);
            tile_regs_acquire();
            for (uint32_t b = 0; b < B; ++b) {
                ln_prologue::mul<BroadcastType::NONE, MathFidelity::HiFi4>(cb_pbtmp, cb_rstd, b, b, b);
            }
            reconfig_data_format(cb_bpb, cb_pb2);
            UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                false, false, cb_bpb)));
            MATH((llk_math_eltwise_binary_init<ELWADD, BroadcastType::NONE, MathFidelity::HiFi4,
                                               EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
            for (uint32_t b = 0; b < B; ++b) {
                UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_bpb, 0)));
                MATH((llk_math_eltwise_binary<ELWADD, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
                                              EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_bpb, cb_bpb, b, true)));
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_pb2, B);
            tile_regs_release();
            cb_push_back(cb_pb2, B);
            cb_pop_front(cb_pbtmp, B);
            cb_pop_front(cb_rstd, B);

            // 6. transpose(cb_pb2) -> bf16 cb_pbout
            cb_wait_front(cb_pb2, B);
            cb_reserve_back(cb_pbout, B);
            reconfig_data_format(cb_pb2, cb_pb2);
            transpose_wh_init_short(cb_pb2);
            pack_reconfig_data_format(cb_pbout);
            tile_regs_acquire();
            for (uint32_t b = 0; b < B; ++b) transpose_wh_tile(cb_pb2, b, b);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_pbout, B);
            tile_regs_release();
            cb_pop_front(cb_pb2, B);
            cb_push_back(cb_pbout, B);
#else
            layer_norm_2p_batch(cb_zb, cb_gpb, cb_bpb, cb_x, B, /*pop_src=*/true);
            cb_wait_front(cb_x, B * Kt);
            cb_reserve_back(cb_pbtmp, B);
            reconfig_data_format(cb_wpb, cb_x);
            pack_reconfig_data_format(cb_pbtmp);
            mm_block_init_short(cb_x, cb_wpb, false, 1, B, Kt);
            tile_regs_acquire();
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_block(cb_x, cb_wpb, k, k, 0, false, 1, B, Kt);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) pack_tile(b, cb_pbtmp);
            tile_regs_release();
            cb_pop_front(cb_x, B * Kt);
            cb_push_back(cb_pbtmp, B);

            cb_wait_front(cb_pbtmp, B);
            cb_reserve_back(cb_pbout, B);
            transpose_wh_init_short(cb_pbtmp);
            pack_reconfig_data_format(cb_pbout);
            tile_regs_acquire();
            for (uint32_t b = 0; b < B; ++b) transpose_wh_tile(cb_pbtmp, b, b);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_pbout, B);
            tile_regs_release();
            cb_pop_front(cb_pbtmp, B);
            cb_push_back(cb_pbout, B);
#endif
        } else {
            cb_wait_front(cb_zb, B * Kt);
            cb_pop_front(cb_zb, B * Kt);
            cb_reserve_back(cb_pbout, B);
            cb_push_back(cb_pbout, B);
        }
#endif
    }
}
