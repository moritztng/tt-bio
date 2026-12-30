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
// LN_NO_GB: skip * gamma and + beta (folded into the following matmul's weights and bias on host); packs xc * rstd
// straight into `out` in blocks of LN_BLK, bypassing C::tmp, C::gamma and C::beta.
#ifndef LN_NO_GB
#define LN_NO_GB 0
#endif
// LN_FAST_MEAN / LN_FAST_VAR: collapse the Kt channel tiles into 1 fp32 tile in C::tmp via FPU acc_to_dest before a
// single row-reduction with C::scaler (mean: Kt/2 pairwise add_tiles; var: Kt mul_tiles of xc^2), replacing Kt
// reductions + (Kt-1) tmp packs with 1. Opt-in; default 0 leaves every other caller bit-identical.
#ifndef LN_FAST_MEAN
#define LN_FAST_MEAN 0
#endif
#ifndef LN_FAST_VAR
#define LN_FAST_VAR 0
#endif
#ifndef LN_TMP1
#define LN_TMP1 0
#endif
// LN_ONEPASS (opt-in, requires LN_NO_GB=1 and LN_MMRED=1 and even Kt >= 2): single-pass stats via
// Var(x) = max(E[x^2] - E[x]^2, 0) + eps, eliminating C::xc, SUB_COL, and 2x fp32 reads of xc.
// Default 0 leaves every other caller bit-identical.
#ifndef LN_ONEPASS
#define LN_ONEPASS 0
#endif
// LN_FUSE_RSTD (opt-in, requires LN_MMRED=1 and LN_EPS_BITS): fuse var reduction and rstd = rsqrt(var + eps)
// into one tile_regs acquire, skipping C::var pack/wait/reconfig. Safe for shifted means. Default 0.
#ifndef LN_FUSE_RSTD
#define LN_FUSE_RSTD 0
#endif
// LN_FAST_COL_RSQRT (opt-in, requires LN_FUSE_RSTD=1, LN_MMRED=1, LN_EPS_BITS): single-pass SFPU
// rsqrt(max(v, 0) + eps) with one Newton step (~20-bit fp32) instead of binop_with_scalar + rsqrt_tile.
#ifndef LN_FAST_COL_RSQRT
#define LN_FAST_COL_RSQRT 0
#endif
#if LN_FAST_COL_RSQRT && LN_FUSE_RSTD && defined(TRISC_MATH)
namespace ln_sfpu {
ALWI void init_rstd_eps() {
    sfpi::vConstIntPrgm0 = 0x5f0b3892;
    sfpi::vConstFloatPrgm1 = 1.89099014875f;
    union { uint32_t u; float f; } eb{LN_EPS_BITS};
    sfpi::vConstFloatPrgm2 = eb.f;
}
ALWI void rstd_eps_rows() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::vFloat lo = 0.0f;
        sfpi::vec_min_max(lo, v);
        v = v + sfpi::vConstFloatPrgm2;
        sfpi::vInt i = sfpi::reinterpret<sfpi::vInt>(sfpi::reinterpret<sfpi::vUInt>(v) >> 1);
        sfpi::vFloat y = sfpi::reinterpret<sfpi::vFloat>(sfpi::vConstIntPrgm0 - i);
        sfpi::vFloat c = v * y;
        sfpi::vFloat ny = -y;
        y = y * (sfpi::vConstFloatPrgm1 + ny * c);
        sfpi::vFloat xy = v * y;
        ny = -y;
        sfpi::vFloat err = sfpi::vConst1 + ny * xy;
        sfpi::vFloat half_y = sfpi::addexp(y, -1);
        sfpi::dst_reg[0] = err * half_y + y;
        sfpi::dst_reg++;
    }
}
}  // namespace ln_sfpu
#endif
#if LN_ONEPASS
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/relu.h"
#endif
#if LN_ONEPASS || LN_FUSE_RSTD
#include "api/compute/eltwise_unary/binop_with_scalar.h"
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

// Single-tile row reduction: reduces the one tile at the front of `in` (popped) with C::scaler into `out`.
template <class C>
ALWI void row_mean_1(uint32_t in, uint32_t out) {
#if LN_MMRED
    reconfig_data_format(C::scaler, in);
#else
    reconfig_data_format(in, C::scaler);
#endif
    pack_reconfig_data_format(out);
    cb_wait_front(in, 1);
    cb_reserve_back(out, 1);
    tile_regs_acquire();
#if LN_MMRED
    UNPACK((llk_unpack_AB_matmul_init(in, C::scaler, 0)));
    MATH((llk_math_matmul_init<LN_RFID, MM_THROTTLE>(in, C::scaler, 0)));
    UNPACK((llk_unpack_AB_matmul(in, C::scaler, 0, 0)));
    MATH((llk_math_matmul<LN_RFID, MM_THROTTLE>(0)));
#else
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(in, C::scaler, out);
    MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
    MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(in, C::scaler, 0)));
    UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(in, C::scaler, 0, 0)));
    reduce_uninit<true>();
#endif
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    cb_push_back(out, 1);
    cb_pop_front(in, 1);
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
    if constexpr (LN_FAST_MEAN && C::Kt >= 2 && (C::Kt % 2 == 0)) {
        cb_wait_front(C::x, C::Kt);
        reconfig_data_format(C::x, C::x);
        pack_reconfig_data_format(C::tmp);
        cb_reserve_back(C::tmp, 1);
        tile_regs_acquire();
        add_tiles_init(C::x, C::x, false);
        add_tiles(C::x, C::x, 0, 1, 0);
        if constexpr (C::Kt >= 4) {
            add_tiles_init(C::x, C::x, true);
            for (uint32_t i = 2; i < C::Kt; i += 2) {
                add_tiles(C::x, C::x, i, i + 1, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, C::tmp);
        tile_regs_release();
        cb_push_back(C::tmp, 1);
        row_mean_1<C>(C::tmp, C::mean);
    } else {
        row_mean<C>(C::x, C::mean, false);                // mean
    }
    cb_wait_front(C::mean, 1);
    stage<C, SUB_COL, LN_BLK>(C::x, C::mean, C::xc);              // xc = x - mean
    if constexpr (POP) {
        cb_pop_front(C::x, C::Kt);
        cb_pop_front(C::mean, 1);
    }
    cb_wait_front(C::xc, C::Kt);
    if constexpr (LN_ABL & 2) {
        row_mean<C>(C::xc, C::var, false);
    } else if constexpr (LN_FAST_VAR) {
        reconfig_data_format(C::xc, C::xc);
        pack_reconfig_data_format(C::tmp);
        cb_reserve_back(C::tmp, 1);
        tile_regs_acquire();
        mul_tiles_init(C::xc, C::xc);
        MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, LN_QFID>(C::xc, C::xc, false)));
        mul<BroadcastType::NONE, LN_QFID>(C::xc, C::xc, 0, 0, 0);
        if constexpr (C::Kt > 1) {
            MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, LN_QFID>(C::xc, C::xc, true)));
            for (uint32_t i = 1; i < C::Kt; ++i) {
                mul<BroadcastType::NONE, LN_QFID>(C::xc, C::xc, i, i, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, C::tmp);
        tile_regs_release();
        cb_push_back(C::tmp, 1);
#if LN_FUSE_RSTD && LN_MMRED
        reconfig_data_format(C::scaler, C::tmp);
        pack_reconfig_data_format(C::rstd);
        cb_wait_front(C::tmp, 1);
        cb_reserve_back(C::rstd, 1);
        tile_regs_acquire();
        UNPACK((llk_unpack_AB_matmul_init(C::tmp, C::scaler, 0)));
        MATH((llk_math_matmul_init<LN_RFID, MM_THROTTLE>(C::tmp, C::scaler, 0)));
        UNPACK((llk_unpack_AB_matmul(C::tmp, C::scaler, 0, 0)));
        MATH((llk_math_matmul<LN_RFID, MM_THROTTLE>(0)));
#if LN_FAST_COL_RSQRT
        rsqrt_tile_init();
        MATH((ln_sfpu::init_rstd_eps()));
        MATH((_llk_math_eltwise_unary_sfpu_params_<false>(ln_sfpu::rstd_eps_rows, 0, static_cast<int>(VectorMode::C))));
#else
        binop_with_scalar_tile_init();
        add_unary_tile(0, LN_EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, C::rstd);
        tile_regs_release();
        cb_push_back(C::rstd, 1);
        cb_pop_front(C::tmp, 1);
        cb_wait_front(C::rstd, 1);
    } else {
        stage<C, MUL, LN_BLK>(C::xc, C::xc, C::tmp);              // xc^2
        row_mean<C>(C::tmp, C::var, true);                // var (biased, as layer_norm)
        rstd<C>();                                        // rstd = rsqrt(var + eps)
    }
#else
        row_mean_1<C>(C::tmp, C::var);
    } else {
        stage<C, MUL, LN_BLK>(C::xc, C::xc, C::tmp);              // xc^2
        row_mean<C>(C::tmp, C::var, true);                // var (biased, as layer_norm)
    }
    rstd<C>();                                            // rstd = rsqrt(var + eps)
#endif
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
#if LN_ONEPASS && LN_NO_GB && LN_MMRED
    static_assert(C::Kt >= 2 && (C::Kt % 2 == 0));
    cb_wait_front(C::x, C::Kt);
    // Pass 1: accumulate sum(x) into DEST 0 and sum(x^2) into DEST 1 directly from C::x (bf16).
    reconfig_data_format(C::x, C::x);
    pack_reconfig_data_format(C::tmp);
    cb_reserve_back(C::tmp, 2);
    tile_regs_acquire();
    add_tiles_init(C::x, C::x, false);
    add_tiles(C::x, C::x, 0, 1, 0);
    if constexpr (C::Kt >= 4) {
        add_tiles_init(C::x, C::x, true);
        for (uint32_t i = 2; i < C::Kt; i += 2) {
            add_tiles(C::x, C::x, i, i + 1, 0);
        }
    }
    mul_tiles_init(C::x, C::x);
    MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, LN_QFID>(C::x, C::x, false)));
    mul<BroadcastType::NONE, LN_QFID>(C::x, C::x, 0, 0, 1);
    MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, LN_QFID>(C::x, C::x, true)));
    for (uint32_t i = 1; i < C::Kt; ++i) {
        mul<BroadcastType::NONE, LN_QFID>(C::x, C::x, i, i, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, C::tmp);
    pack_tile(1, C::tmp);
    tile_regs_release();
    cb_push_back(C::tmp, 2);
    // Reduce both tiles with C::scaler (1/K) and compute rstd in one dest acquire.
    cb_wait_front(C::tmp, 2);
    reconfig_data_format(C::scaler, C::tmp);
    pack_reconfig_data_format(C::mean);
    cb_reserve_back(C::mean, 1);
    cb_reserve_back(C::rstd, 1);
    tile_regs_acquire();
    UNPACK((llk_unpack_AB_matmul_init(C::tmp, C::scaler, 0)));
    MATH((llk_math_matmul_init<LN_RFID, MM_THROTTLE>(C::tmp, C::scaler, 0)));
    UNPACK((llk_unpack_AB_matmul(C::tmp, C::scaler, 0, 0)));
    MATH((llk_math_matmul<LN_RFID, MM_THROTTLE>(0)));   // DEST 0 = mean
    UNPACK((llk_unpack_AB_matmul(C::tmp, C::scaler, 1, 0)));
    MATH((llk_math_matmul<LN_RFID, MM_THROTTLE>(1)));   // DEST 1 = E[x^2]
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(0, 2);        // DEST 2 = mean
    mul_binary_tile_init();
    mul_binary_tile(2, 2, 2);                           // DEST 2 = mean^2
    sub_binary_tile_init();
    sub_binary_tile(1, 2, 1);                           // DEST 1 = E[x^2] - mean^2
    relu_tile_init();
    relu_tile(1);                                       // clamp rounding negatives to 0
    binop_with_scalar_tile_init();
    add_unary_tile(1, LN_EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(1);                                      // DEST 1 = rstd
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, C::mean);
    pack_reconfig_data_format(C::rstd);
    pack_tile(1, C::rstd);
    tile_regs_release();
    cb_push_back(C::mean, 1);
    cb_push_back(C::rstd, 1);
    cb_pop_front(C::tmp, 2);
    // Pass 2: (x - mean) * rstd straight from bf16 C::x into `out` (no C::xc round-trip).
    cb_wait_front(C::mean, 1);
    cb_wait_front(C::rstd, 1);
    pack_reconfig_data_format(out);
    for (uint32_t i0 = 0; i0 < C::Kt; i0 += 3) {
        const uint32_t n = C::Kt - i0 < 3 ? C::Kt - i0 : 3;
        tile_regs_acquire();
        reconfig_data_format_srca(C::rstd);
        copy_tile_to_dst_init_short(C::rstd);
        copy_tile(C::rstd, 0, 3);
        reconfig_data_format(C::x, C::mean);
        sub_bcast_cols_init_short(C::x, C::mean);
        for (uint32_t j = 0; j < n; ++j) {
            sub_tiles_bcast_cols(C::x, C::mean, i0 + j, 0, j);
        }
        mul_binary_tile_init();
        for (uint32_t j = 0; j < n; ++j) {
            mul_binary_tile(j, 3, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) pack_tile(j, out);
        tile_regs_release();
    }
    if constexpr (!KEEP_X) cb_pop_front(C::x, C::Kt);
    cb_pop_front(C::mean, 1);
    cb_pop_front(C::rstd, 1);
    return;
#endif
    if constexpr (KEEP_X) {
        row_stats<C, false>();
        cb_pop_front(C::mean, 1);
    } else {
        row_stats<C, true>();
    }
#if LN_NO_GB
    reconfig_data_format(C::xc, C::rstd);
    pack_reconfig_data_format(out);
    mul_bcast_cols_init_short(C::xc, C::rstd);
    mul_math_init<BroadcastType::COL, LN_CFID>(C::xc, C::rstd);
    for (uint32_t i0 = 0; i0 < C::Kt; i0 += LN_BLK) {
        const uint32_t n = C::Kt - i0 < LN_BLK ? C::Kt - i0 : LN_BLK;
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            mul<BroadcastType::COL, LN_CFID>(C::xc, C::rstd, i0 + j, 0, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) pack_tile(j, out);
        tile_regs_release();
    }
    cb_pop_front(C::xc, C::Kt);
    cb_pop_front(C::rstd, 1);
    return;
#endif
#if LN_TMP1
    static_assert(LN_FAST_MEAN && LN_FAST_VAR, "LN_TMP1 requires LN_FAST_MEAN and LN_FAST_VAR");
    for (uint32_t i = 0; i < C::Kt; ++i) {
        reconfig_data_format(C::xc, C::rstd);
        pack_reconfig_data_format(C::tmp);
        mul_bcast_cols_init_short(C::xc, C::rstd);
        mul_math_init<BroadcastType::COL, LN_CFID>(C::xc, C::rstd);
        cb_reserve_back(C::tmp, 1);
        tile_regs_acquire();
        mul<BroadcastType::COL, LN_CFID>(C::xc, C::rstd, i, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, C::tmp);
        tile_regs_release();
        cb_push_back(C::tmp, 1);

        cb_wait_front(C::tmp, 1);
        reconfig_data_format(C::tmp, C::gamma);
        pack_reconfig_data_format(C::var);
        mul_bcast_rows_init_short(C::tmp, C::gamma);
        mul_math_init<BroadcastType::ROW, LN_GFID>(C::tmp, C::gamma);
        cb_reserve_back(C::var, 1);
        tile_regs_acquire();
        mul<BroadcastType::ROW, LN_GFID>(C::tmp, C::gamma, 0, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, C::var);
        tile_regs_release();
        cb_push_back(C::var, 1);
        cb_pop_front(C::tmp, 1);

        cb_wait_front(C::var, 1);
        reconfig_data_format(C::var, C::beta);
        pack_reconfig_data_format(out);
        add_bcast_rows_init_short(C::var, C::beta);
        tile_regs_acquire();
        add_tiles_bcast_rows(C::var, C::beta, 0, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack(i);
        tile_regs_release();
        cb_pop_front(C::var, 1);
    }
    cb_pop_front(C::xc, C::Kt);
    cb_pop_front(C::rstd, 1);
    return;
#endif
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
#ifdef LN_PACK_BLK
    for (uint32_t i0 = 0; i0 < C::Kt; i0 += LN_BLK) {
        const uint32_t n = C::Kt - i0 < LN_BLK ? C::Kt - i0 : LN_BLK;
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            add_tiles_bcast_rows(C::xc, C::beta, i0 + j, i0 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) pack_tile(j, out);
        tile_regs_release();
    }
#else
    for (uint32_t i = 0; i < C::Kt; ++i) {
        tile_regs_acquire();
        add_tiles_bcast_rows(C::xc, C::beta, i, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack(i);
        tile_regs_release();
    }
#endif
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

}  // namespace ln_prologue
