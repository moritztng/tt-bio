// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The channel LayerNorm prologue of the resident pair kernels (trimul T1 and T2, pair_swiglu_ws; the
// RMSNorm form for pair_swiglu_ws under WS_RMS): one 32-row tile of
// x, Kt channel tiles, normalised with two-pass statistics in fp32 CBs (mean, then the biased
// variance of x - mean, as ttnn.layer_norm), times gamma plus beta broadcast from row 0.
//
// C names the circular buffers and Kt as static constexpr members (x, gamma, beta, scaler, eps,
// mean, var, rstd, xc, tmp). The last stage, + beta, leaves channel tile i in DST 0 and calls
// pack(i), so each kernel packs where its consumer reads: T1 into a reserved slot of its unit,
// T2 appended to its GEMM input. The pack hook does no CB bookkeeping; the caller reserves and
// pushes its output. Needs REDUCE_OP / REDUCE_DIM from the host (SUM, REDUCE_ROW) and the scaler
// tile holding 1/K.
#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/tile_move_copy.h"

// LN_ABL (bench-only, 0 in every model path; trimul_in_t1 maps ABL bits 128 / 256 to it): bit 0 skips the * gamma and
// + beta stages (the normalised tile is copied to the pack hook), bit 1 reduces x - mean directly instead of its
// square, bit 2 skips the statistics (mean reduce, square, variance reduce, rsqrt) and centres / scales by the eps
// tile instead: wrong values, the timing of a row whose mean and rstd arrive precomputed from the kernel that wrote x.
// Each prices what fusing those stages away could save.
#ifndef LN_ABL
#define LN_ABL 0
#endif
// LN_STATS (trimul_in_t1 T1STATS): the row statistics arrive precomputed from the kernel that wrote x, one fp32 tile of
// means and one of rstd = rsqrt(var + eps) per row tile (column 0), pushed by the reader into C::mean and C::rstd.
// layer_norm_row then only centres and scales (fp32, as the two-pass path does) before gamma and beta.
#ifndef LN_STATS
#define LN_STATS 0
#endif
// LN_BLK: channel tiles per dest acquire in layer_norm_row's eltwise stages (1 or 4, a half-sync fp32 dest holds 4).
// Same ops on the same values in other dest slots, so bit-identical; a kernel opts in with the define.
#ifndef LN_BLK
#define LN_BLK 1
#endif

// LN_FIDELITY: the math fidelity of the prologue's multiplies and row reductions (default the kernel's own, so every
// kernel that does not set it compiles to the same instructions). pair_swiglu_hsplit runs its matmuls at HiFi2 for bfp8
// weights and sets HiFi4 here: at HiFi2 the full-precision LN operands lose low bits (update rel_rms vs float64 0.030
// against 0.019 for ttnn.layer_norm, BH c_z 512, perf/opendde_v2/transos/ab.py).
#ifndef LN_FIDELITY
#ifdef UCK_CHLKC_MATH
#define LN_FIDELITY MATH_FIDELITY
#else
// MATH_FIDELITY exists only on the math TRISC (jit_build genfiles); unpack and pack see the fidelity only in template
// arguments whose MATH() bodies compile away, so any value works there.
#define LN_FIDELITY MathFidelity::HiFi4
#endif
#endif
// Per stage, each defaulting to LN_FIDELITY (same instructions unless a kernel sets one): LN_RFID the two row
// reductions, whose srcB operand is the 1/K scaler (a power of two for K = 32 Kt, so its low mantissa bits are zero),
// LN_QFID the square of x - mean, LN_CFID the * rstd, LN_GFID the * gamma.
#ifndef LN_RFID
#define LN_RFID LN_FIDELITY
#endif
#ifndef LN_QFID
#define LN_QFID LN_FIDELITY
#endif
#ifndef LN_CFID
#define LN_CFID LN_FIDELITY
#endif
#ifndef LN_GFID
#define LN_GFID LN_FIDELITY
#endif

namespace ln_prologue {

// The compute API's binary mul / reduce calls bake MATH_FIDELITY in; these issue the same LLK calls at LN_FIDELITY.
// Each follows the API init (unpacker, state), whose math init it replaces.
template <BroadcastType B, MathFidelity F = LN_FIDELITY>
ALWI void mul_math_init(uint32_t a, uint32_t b) {
    MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, B, F>(a, b)));
}

template <BroadcastType B, MathFidelity F = LN_FIDELITY>
ALWI void mul(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t d) {
    MATH((llk_math_eltwise_binary<ELWMUL, B, DST_ACCUM_MODE, F, EltwiseBinaryReuseDestType::NONE>(
        a, b, d, true)));
    UNPACK((llk_unpack_AB<B>(a, b, ia, ib)));
}

// LN_MMRED (pair_swiglu_hsplit under ws_hsplit_mmred, GATED): the row reductions as matmuls, in @ a tile whose
// every element is 1/K (the reader fills C::scaler whole), accumulated over the Kt tiles in one fp32 dest tile, so
// every column holds the row mean. Same sum in a different order: not bit-identical, graded against float64.
#ifndef LN_MMRED
#define LN_MMRED 0
#endif
#if LN_MMRED
#include "api/compute/matmul.h"
#endif

// Sum of each row of the Kt tiles at the front of `in`, times the 1/K scaler, into one tile.
template <class C>
ALWI void row_mean(uint32_t in, uint32_t out, bool pop) {
#if LN_MMRED
    reconfig_data_format(C::scaler, in);   // srcA = the 1/K tile, srcB = the rows
#else
    reconfig_data_format(in, C::scaler);
#endif
    pack_reconfig_data_format(out);
    cb_wait_front(in, C::Kt);
    cb_reserve_back(out, 1);
    tile_regs_acquire();
#if LN_MMRED
    UNPACK((llk_unpack_AB_matmul_init(in, C::scaler, 0)));
    MATH((llk_math_matmul_init<LN_RFID, MM_THROTTLE>(in, C::scaler, 0)));
    for (uint32_t i = 0; i < C::Kt; ++i) {
        UNPACK((llk_unpack_AB_matmul(in, C::scaler, i, 0)));
        MATH((llk_math_matmul<LN_RFID, MM_THROTTLE>(0)));
    }
#else
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(in, C::scaler, out);
    MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
    for (uint32_t i = 0; i < C::Kt; ++i) {
        MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(in, C::scaler, 0)));
        UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(in, C::scaler, i, 0)));
    }
    reduce_uninit<true>();
#endif
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    cb_push_back(out, 1);
    if (pop) cb_pop_front(in, C::Kt);
}

enum Op { SUB_COL, MUL_COL, MUL_ROW, MUL };

// out[i] = a[i] (op) b[i or 0], Kt tiles, BLK of them per dest acquire (4 fits a half-sync fp32 dest). Neither input
// is popped here.
template <class C, Op OP, uint32_t BLK = 1>
ALWI void stage(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    pack_reconfig_data_format(out);
    if constexpr (OP == SUB_COL) sub_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_COL) { mul_bcast_cols_init_short(a, b); mul_math_init<BroadcastType::COL, LN_CFID>(a, b); }
    if constexpr (OP == MUL_ROW) { mul_bcast_rows_init_short(a, b); mul_math_init<BroadcastType::ROW, LN_GFID>(a, b); }
    if constexpr (OP == MUL) { mul_tiles_init(a, b); mul_math_init<BroadcastType::NONE, LN_QFID>(a, b); }
    cb_reserve_back(out, C::Kt);
    for (uint32_t i0 = 0; i0 < C::Kt; i0 += BLK) {
        const uint32_t n = C::Kt - i0 < BLK ? C::Kt - i0 : BLK;
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t i = i0 + j;
            if constexpr (OP == SUB_COL) sub_tiles_bcast_cols(a, b, i, 0, j);
            if constexpr (OP == MUL_COL) mul<BroadcastType::COL, LN_CFID>(a, b, i, 0, j);
            if constexpr (OP == MUL_ROW) mul<BroadcastType::ROW, LN_GFID>(a, b, i, i, j);
            if constexpr (OP == MUL) mul<BroadcastType::NONE, LN_QFID>(a, b, i, i, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) pack_tile(j, out);
        tile_regs_release();
    }
    cb_push_back(out, C::Kt);
}

// rstd = rsqrt(var + eps) from the one tile at the front of C::var (popped) into C::rstd (waited on).
template <class C>
ALWI void rstd() {
    cb_wait_front(C::var, 1);
    reconfig_data_format(C::var, C::eps);
    pack_reconfig_data_format(C::rstd);
    add_tiles_init(C::var, C::eps);
    cb_reserve_back(C::rstd, 1);
    tile_regs_acquire();
    add_tiles(C::var, C::eps, 0, 0, 0);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, C::rstd);
    tile_regs_release();
    cb_push_back(C::rstd, 1);
    cb_pop_front(C::var, 1);
    cb_wait_front(C::rstd, 1);
}

// The two-pass statistics of the Kt tiles at the front of C::x: C::rstd gets rsqrt(var + eps) (column 0, waited on),
// C::xc x - mean (Kt tiles, waited on), C::mean the row means (column 0; popped under POP, and x with it, as soon as
// x - mean is formed). Shared by layer_norm_row and by the kernels that forward a row's statistics to the next
// LayerNorm (outer_residual OR_STATS), which keep x and the mean (POP false).
template <class C, bool POP>
ALWI void row_stats() {
    row_mean<C>(C::x, C::mean, false);                    // mean
    cb_wait_front(C::mean, 1);
    stage<C, SUB_COL, LN_BLK>(C::x, C::mean, C::xc);              // xc = x - mean
    if constexpr (POP) {
        cb_pop_front(C::x, C::Kt);
        cb_pop_front(C::mean, 1);
    }
    cb_wait_front(C::xc, C::Kt);
    if constexpr (LN_ABL & 2) {
        row_mean<C>(C::xc, C::var, false);
    } else {
        stage<C, MUL, LN_BLK>(C::xc, C::xc, C::tmp);              // xc^2
        row_mean<C>(C::tmp, C::var, true);                // var (biased, as layer_norm)
    }
    rstd<C>();                                            // rstd = rsqrt(var + eps)
}

// Kt tiles at the front of C::x (popped unless KEEP_X: the caller reads the raw row again and pops it) -> pack(i)
// for every channel tile i, `out` the CB pack writes to (its data format is configured here).
template <class C, class Pack, bool KEEP_X = false>
ALWI void layer_norm_row(uint32_t out, Pack pack) {
    if constexpr (LN_STATS) {
        cb_wait_front(C::x, C::Kt);
        cb_wait_front(C::mean, 1);
        stage<C, SUB_COL, LN_BLK>(C::x, C::mean, C::xc);          // xc = x - mean
        if constexpr (!KEEP_X) cb_pop_front(C::x, C::Kt);
        cb_pop_front(C::mean, 1);
        cb_wait_front(C::xc, C::Kt);
        cb_wait_front(C::rstd, 1);
        stage<C, MUL_COL, LN_BLK>(C::xc, C::rstd, C::tmp);        // norm = xc * rstd
        cb_pop_front(C::xc, C::Kt);
        cb_pop_front(C::rstd, 1);
        cb_wait_front(C::tmp, C::Kt);
    } else if constexpr (LN_ABL & 4) {
        cb_wait_front(C::x, C::Kt);
        stage<C, SUB_COL, LN_BLK>(C::x, C::eps, C::xc);
        if constexpr (!KEEP_X) cb_pop_front(C::x, C::Kt);
        cb_wait_front(C::xc, C::Kt);
        stage<C, MUL_COL, LN_BLK>(C::xc, C::eps, C::tmp);
        cb_pop_front(C::xc, C::Kt);
        cb_wait_front(C::tmp, C::Kt);
    } else {
    if constexpr (KEEP_X) {
        row_stats<C, false>();
        cb_pop_front(C::mean, 1);
    } else {
        row_stats<C, true>();
    }
    stage<C, MUL_COL, LN_BLK>(C::xc, C::rstd, C::tmp);            // norm = xc * rstd
    cb_pop_front(C::xc, C::Kt);
    cb_pop_front(C::rstd, 1);
    cb_wait_front(C::tmp, C::Kt);
    }
    if constexpr (LN_ABL & 1) {
        reconfig_data_format_srca(C::tmp);
        pack_reconfig_data_format(out);
        copy_tile_to_dst_init_short(C::tmp);
        for (uint32_t i = 0; i < C::Kt; ++i) {
            tile_regs_acquire();
            copy_tile(C::tmp, i, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack(i);
            tile_regs_release();
        }
        cb_pop_front(C::tmp, C::Kt);
        return;
    }
    stage<C, MUL_ROW, LN_BLK>(C::tmp, C::gamma, C::xc);           // * gamma
    cb_pop_front(C::tmp, C::Kt);
    cb_wait_front(C::xc, C::Kt);
    reconfig_data_format(C::xc, C::beta);                 // + beta, packed by the caller's hook
    pack_reconfig_data_format(out);
    add_bcast_rows_init_short(C::xc, C::beta);
    for (uint32_t i = 0; i < C::Kt; ++i) {
        tile_regs_acquire();
        add_tiles_bcast_rows(C::xc, C::beta, i, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack(i);
        tile_regs_release();
    }
    cb_pop_front(C::xc, C::Kt);
}

// RMSNorm, as ttnn.rms_norm: x * rsqrt(mean(x^2) + eps) * gamma, no centring and no beta. Same CBs
// and contract as layer_norm_row; C::beta and C::xc are not touched.
template <class C, class Pack, bool KEEP_X = false>
ALWI void rms_norm_row(uint32_t out, Pack pack) {
    cb_wait_front(C::x, C::Kt);
    stage<C, MUL>(C::x, C::x, C::tmp);                    // x^2
    row_mean<C>(C::tmp, C::var, true);                    // mean(x^2)
    rstd<C>();
    stage<C, MUL_COL>(C::x, C::rstd, C::tmp);             // x * rstd
    if constexpr (!KEEP_X) cb_pop_front(C::x, C::Kt);
    cb_pop_front(C::rstd, 1);
    cb_wait_front(C::tmp, C::Kt);
    reconfig_data_format(C::tmp, C::gamma);               // * gamma, packed by the caller's hook
    pack_reconfig_data_format(out);
    mul_bcast_rows_init_short(C::tmp, C::gamma);
    mul_math_init<BroadcastType::ROW>(C::tmp, C::gamma);
    for (uint32_t i = 0; i < C::Kt; ++i) {
        tile_regs_acquire();
        mul<BroadcastType::ROW>(C::tmp, C::gamma, i, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack(i);
        tile_regs_release();
    }
    cb_pop_front(C::tmp, C::Kt);
}

// layer_norm_row for the M row tiles at the front of C::x (M * Kt tiles, popped) in one pass: each stage's init and
// data-format reconfig runs once for all M rows instead of once a row, and the M rstd tiles share one dest acquire.
// Every tile sees the same operation on the same operands as in layer_norm_row, so bit-identical. C::mean, C::var and
// C::rstd hold M tiles, C::xc and C::tmp M * Kt; pack(i) gets channel tile i % Kt of row i / Kt. Two-pass statistics
// only (no LN_STATS / LN_ABL / LN_MMRED), M <= 4 (the rstd tiles of a half-sync fp32 dest).
template <class C, Op OP, uint32_t M>
ALWI void stage_rows(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    pack_reconfig_data_format(out);
    if constexpr (OP == SUB_COL) sub_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_COL) { mul_bcast_cols_init_short(a, b); mul_math_init<BroadcastType::COL, LN_CFID>(a, b); }
    if constexpr (OP == MUL_ROW) { mul_bcast_rows_init_short(a, b); mul_math_init<BroadcastType::ROW, LN_GFID>(a, b); }
    if constexpr (OP == MUL) { mul_tiles_init(a, b); mul_math_init<BroadcastType::NONE, LN_QFID>(a, b); }
    cb_reserve_back(out, M * C::Kt);
    for (uint32_t i = 0; i < M * C::Kt; ++i) {
        const uint32_t m = i / C::Kt, j = i % C::Kt;
        tile_regs_acquire();
        if constexpr (OP == SUB_COL) sub_tiles_bcast_cols(a, b, i, m, 0);
        if constexpr (OP == MUL_COL) mul<BroadcastType::COL, LN_CFID>(a, b, i, m, 0);
        if constexpr (OP == MUL_ROW) mul<BroadcastType::ROW, LN_GFID>(a, b, i, j, 0);
        if constexpr (OP == MUL) mul<BroadcastType::NONE, LN_QFID>(a, b, i, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out);
        tile_regs_release();
    }
    cb_push_back(out, M * C::Kt);
}

// row_mean of M rows: tiles m * Kt .. of `in` -> tile m of `out`.
template <class C, uint32_t M>
ALWI void row_means(uint32_t in, uint32_t out, bool pop) {
    reconfig_data_format(in, C::scaler);
    pack_reconfig_data_format(out);
    cb_wait_front(in, M * C::Kt);
    cb_reserve_back(out, M);
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(in, C::scaler, out);
    MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
    for (uint32_t m = 0; m < M; ++m) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < C::Kt; ++i) {
            MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(in, C::scaler, 0)));
            UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(in, C::scaler, m * C::Kt + i, 0)));
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out);
        tile_regs_release();
    }
    reduce_uninit<true>();
    cb_push_back(out, M);
    if (pop) cb_pop_front(in, M * C::Kt);
}

template <class C, uint32_t M, class Pack>
ALWI void layer_norm_rows(uint32_t out, Pack pack) {
    static_assert(M <= 4 && !LN_STATS && !LN_ABL && !LN_MMRED);
    row_means<C, M>(C::x, C::mean, false);
    cb_wait_front(C::mean, M);
    stage_rows<C, SUB_COL, M>(C::x, C::mean, C::xc);                    // xc = x - mean
    cb_pop_front(C::x, M * C::Kt);
    cb_pop_front(C::mean, M);
    cb_wait_front(C::xc, M * C::Kt);
    stage_rows<C, MUL, M>(C::xc, C::xc, C::tmp);                        // xc^2
    row_means<C, M>(C::tmp, C::var, true);                              // var
    cb_wait_front(C::var, M);
    reconfig_data_format(C::var, C::eps);
    pack_reconfig_data_format(C::rstd);
    add_tiles_init(C::var, C::eps);
    cb_reserve_back(C::rstd, M);
    tile_regs_acquire();
    for (uint32_t m = 0; m < M; ++m) add_tiles(C::var, C::eps, m, 0, m);
    rsqrt_tile_init();
    for (uint32_t m = 0; m < M; ++m) rsqrt_tile(m);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t m = 0; m < M; ++m) pack_tile(m, C::rstd);
    tile_regs_release();
    cb_push_back(C::rstd, M);
    cb_pop_front(C::var, M);
    cb_wait_front(C::rstd, M);
    stage_rows<C, MUL_COL, M>(C::xc, C::rstd, C::tmp);                  // norm = xc * rstd
    cb_pop_front(C::xc, M * C::Kt);
    cb_pop_front(C::rstd, M);
    cb_wait_front(C::tmp, M * C::Kt);
    stage_rows<C, MUL_ROW, M>(C::tmp, C::gamma, C::xc);                 // * gamma
    cb_pop_front(C::tmp, M * C::Kt);
    cb_wait_front(C::xc, M * C::Kt);
    reconfig_data_format(C::xc, C::beta);                               // + beta, packed by the caller's hook
    pack_reconfig_data_format(out);
    add_bcast_rows_init_short(C::xc, C::beta);
    for (uint32_t i = 0; i < M * C::Kt; ++i) {
        tile_regs_acquire();
        add_tiles_bcast_rows(C::xc, C::beta, i, i % C::Kt, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack(i);
        tile_regs_release();
    }
    cb_pop_front(C::xc, M * C::Kt);
}

}  // namespace ln_prologue
