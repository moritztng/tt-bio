// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// trimul input side T1, weights resident. Per unit (b, xt, yt), 32 row tiles R_il of the raw pair z:
//   1. layer_norm, row tile by row tile: T2's prologue (two-pass statistics in fp32 CBs, scaler 1/K,
//      * gamma + beta broadcast from row 0), the result packed bf16 into c_1 at slot dt * 32 + il,
//      the slot order gin_moved's reader gives its activation, so step 3 is gin_moved's loop as is.
//   2. g_out = xn @ Wg_out per row tile (in1 = Wg_out, untransposed), packed to c_19 in z's layout.
//   3. per output channel tile q of [a | b]: 32 tiles W^T[q] @ xn_il^T (value pass, gate pass with
//      the sigmoid in DST), then a = p * sigmoid(g) [* m] packed in il order for the writer, which
//      gathers them into the [B, C, S, S] tiles the einsum reads.
// One launch covers the channel group reader.cpp names (Q0, QN of CT2; NG g_out tiles) and IL row
// tiles per unit (32, or 16 where c_z 256 would not fit L1); every "32" above is IL then.
// fp32 DEST (the statistics), the caller's fidelity. Step 1 is kernels/common/ln_prologue.hpp.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#include "../trimul_gin_moved/sigmoid_lut2.hpp"
#include "unit.hpp"
#if defined(T1_PSIG) && defined(TRISC_PACK)
#include "llk_math_eltwise_unary_sfpu_silu.h"   // the packer-side SFPU init, as pair_swiglu_ws's WS_PACK_SILU
#endif
#if defined(ABL) && (ABL & 1408)
#define LN_ABL (((ABL >> 7) & 3) | ((ABL >> 8) & 4))   // bench-only LN stage skips, see ln_prologue.hpp
#endif
#if defined(T1STATS) && T1STATS
#define LN_STATS 1   // the reader pushes each row tile's mean and rstd into cb_mean / cb_rstd (ln_prologue.hpp)
#endif
#include "../common/ln_prologue.hpp"
// ABL (bench-only define, trimul_tail.T1_ABL; 0 in every model path): bits that skip one stage's
// work while keeping its circular-buffer traffic, to time each stage by difference (perf/spd_trimul/in_t1.py --abl).
//   1 layer_norm, 2 g_out matmul, 4 [a | b] matmuls, 8 gate multiply, 16 z reads, 32 writer gather, 64 writer writes,
//   128 the layer_norm's gamma / beta stages, 256 its variance square (ln_prologue.hpp LN_ABL),
//   512 the gate sigmoid, 1024 the layer_norm's statistics (mean, variance, rsqrt; LN_ABL 4).
#ifndef ABL
#define ABL 0
#endif
// T1XOUT / T1PRE (trimul_tail.T1_LN1, the c_z 256 / 384 plans' channel groups): the first launch also packs
// every normalised tile to c_20 for the writer, which stores xn in z's layout; the later launches skip the
// layer_norm and take xn from the reader straight into xn_cb. The same bf16 tiles feed every matmul either way.
#ifndef T1XOUT
#define T1XOUT 0
#endif
#ifndef T1PRE
#define T1PRE 0
#endif
// T1SPLIT (trimul_tail.T1_SPLIT): even channel tiles q go to c_21 for reader.cpp's gather, odd ones to c_2 for the
// writer's, so both data-movement cores gather.
#ifndef T1SPLIT
#define T1SPLIT 0
#endif
// T1FGATE (trimul_tail.t1_fgate, lever trimul_t1_fgate): step 3 as one 2 x 2 matmul block per two row tiles, w_cb rows
// q (p) and QN + q (g) against xn rows il, il + 1, so DST holds p0 p1 g0 g1; the packer thread computes
// p * sigmoid(g) into tiles 0 and 1 on its own dest half and packs them. p and g stay fp32 into the product, and
// nothing goes through p_cb / g_cb. Unmasked here (a 0/1 mask is folded by the gathers, T1GMASK), packer sigmoid
// (T1_PSIG), no RNE: the host gates it.
#ifndef T1FGATE
#define T1FGATE 0
#endif

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t QN = get_compile_time_arg_val(1);        // [a | b] channel tiles of this launch
constexpr uint32_t SBW = get_compile_time_arg_val(2);
constexpr uint32_t MASK = get_compile_time_arg_val(3);
constexpr uint32_t SIGPOLY = get_compile_time_arg_val(4);   // 1/2: sigmoid_poly.hpp's degree-8/6 polynomial
// Round to nearest even before a pack (the pack truncates): bit 0 the output, bit 1 p and g.
constexpr uint32_t RNE = get_compile_time_arg_val(5);
constexpr uint32_t NG = get_compile_time_arg_val(6);        // g_out channel tiles of this launch, 0: none
constexpr uint32_t Q0 = get_compile_time_arg_val(7);        // first [a | b] channel tile of this launch
constexpr uint32_t CT2 = get_compile_time_arg_val(8);       // [a | b] channel tiles in all; q < CT2 / 2 is a
constexpr uint32_t IL = get_compile_time_arg_val(9);        // row tiles per unit, 32 or 16 (reader.cpp)
constexpr uint32_t GSBW = NG % 4 == 0 ? 4 : (NG % 2 == 0 ? 2 : 1);
static_assert(IL % SBW == 0 && IL % 4 == 0 && SBW <= 4, "fp32 half-sync DST holds 4 tiles");

constexpr uint32_t w_cb = tt::CBIndex::c_0;      // [Wp^T | Wg^T] of the group, 2 * QN * Kt, resident
constexpr uint32_t xn_cb = tt::CBIndex::c_1;     // layer_norm(z) of the unit, bf16, IL * Kt
constexpr uint32_t out_cb = tt::CBIndex::c_2;    // a / b tiles to the writer
constexpr uint32_t out_rd_cb = tt::CBIndex::c_21;  // T1SPLIT: the even channel tiles, to the reader
constexpr uint32_t p_cb = tt::CBIndex::c_4;
constexpr uint32_t g_cb = tt::CBIndex::c_5;
constexpr uint32_t m_cb = tt::CBIndex::c_6;
// g * m of one 4-tile block. The mask goes into g through its own CB and p * (g m) is a plain binary op:
// reusing DEST for p * (g m) left every unit but each core's last wrong on Wormhole at c_z 256 and 384,
// the unit's tail racing the next unit's layer_norm.
constexpr uint32_t gm_cb = tt::CBIndex::c_15;
constexpr uint32_t cb_x = tt::CBIndex::c_7;      // raw z rows, Kt per row tile
constexpr uint32_t cb_gamma = tt::CBIndex::c_8;
constexpr uint32_t cb_beta = tt::CBIndex::c_9;
constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
constexpr uint32_t cb_eps = tt::CBIndex::c_11;   // fp32, every element eps
constexpr uint32_t cb_mean = tt::CBIndex::c_12;  // fp32, one tile (column 0)
constexpr uint32_t cb_var = tt::CBIndex::c_13;
constexpr uint32_t cb_rstd = tt::CBIndex::c_14;
constexpr uint32_t cb_xc = tt::CBIndex::c_16;    // fp32, Kt tiles
constexpr uint32_t cb_tmp = tt::CBIndex::c_17;   // fp32, Kt tiles
constexpr uint32_t wo_cb = tt::CBIndex::c_18;    // Wg_out [Kt x NG] of the group, resident
constexpr uint32_t go_cb = tt::CBIndex::c_19;    // g_out of one row tile, NG tiles
constexpr uint32_t xo_cb = tt::CBIndex::c_20;    // T1XOUT: one row tile of xn to the writer, Kt tiles

ALWI void sigmoid_bf16_tile(uint32_t idst) {
    MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(idst, (int)VectorMode::RC)));
}

struct LnCbs {
    static constexpr uint32_t Kt = ::Kt, x = cb_x, gamma = cb_gamma, beta = cb_beta, scaler = cb_scaler,
        eps = cb_eps, mean = cb_mean, var = cb_var, rstd = cb_rstd, xc = cb_xc, tmp = cb_tmp;
};

// Row tile il: Kt tiles at the front of cb_x (popped) -> slots dt * IL + il of the reserved xn_cb.
ALWI void layer_norm_row(uint32_t il) {
    if constexpr (ABL & 1) {
        cb_wait_front(cb_x, Kt);
        cb_pop_front(cb_x, Kt);
        if constexpr (T1XOUT) {
            cb_reserve_back(xo_cb, Kt);
            cb_push_back(xo_cb, Kt);
        }
        return;
    }
    if constexpr (T1XOUT) {
        cb_reserve_back(xo_cb, Kt);
        ln_prologue::layer_norm_row<LnCbs>(xn_cb, [il](uint32_t i) {
            pack_tile<true>(0, xn_cb, i * IL + il);
            pack_tile<true>(0, xo_cb, i);
        });
        cb_push_back(xo_cb, Kt);
    } else {
        ln_prologue::layer_norm_row<LnCbs>(xn_cb, [il](uint32_t i) { pack_tile<true>(0, xn_cb, i * IL + il); });
    }
}

#ifdef T1_LN_BATCH
// Batched LayerNorm for 4 rows b0..b0+3 of the unit (4-phase stage-major, 4-tile DST acquires; bit-exact with
// ln_prologue::layer_norm_row when T1_LN_FUSED is off, single-pass Phase 4 when T1_LN_FUSED is on).
ALWI void layer_norm_batch_4(uint32_t b0) {
    constexpr uint32_t Mb = 4;
    constexpr uint32_t MK = Mb * Kt;
    if constexpr (ABL & 1) {
        cb_wait_front(cb_x, MK);
        cb_pop_front(cb_x, MK);
        return;
    }
    cb_wait_front(cb_x, MK);
    // Phase 1: row means for all 4 rows in 1 DST acquire.
    reconfig_data_format(cb_x, cb_scaler);
    pack_reconfig_data_format(cb_mean);
    cb_reserve_back(cb_mean, Mb);
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(cb_x, cb_scaler, cb_mean);
    MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
    tile_regs_acquire();
    for (uint32_t j = 0; j < Mb; ++j) {
        const uint32_t base = j * Kt;
        for (uint32_t i = 0; i < Kt; ++i) {
            MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(
                cb_x, cb_scaler, j)));
            UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(cb_x, cb_scaler, base + i, 0)));
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < Mb; ++j) pack_tile(j, cb_mean);
    tile_regs_release();
    reduce_uninit<true>();
    cb_push_back(cb_mean, Mb);

    // Phase 2: xc = x - mean across all 4 rows.
    cb_wait_front(cb_mean, Mb);
    reconfig_data_format(cb_x, cb_mean);
    pack_reconfig_data_format(cb_xc);
    sub_bcast_cols_init_short(cb_x, cb_mean);
    cb_reserve_back(cb_xc, MK);
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        for (uint32_t i0 = 0; i0 < Kt; i0 += 4) {
            const uint32_t n = Kt - i0 < 4 ? Kt - i0 : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) sub_tiles_bcast_cols(cb_x, cb_mean, mi * Kt + i0 + j, mi, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_xc);
            tile_regs_release();
        }
    }
    cb_push_back(cb_xc, MK);
    cb_pop_front(cb_x, MK);
    cb_pop_front(cb_mean, Mb);

    // Phase 3: tmp = xc^2, var = row_mean(tmp), rstd = rsqrt(var + eps).
    cb_wait_front(cb_xc, MK);
    reconfig_data_format(cb_xc, cb_xc);
    pack_reconfig_data_format(cb_tmp);
    mul_tiles_init(cb_xc, cb_xc);
    ln_prologue::mul_math_init<BroadcastType::NONE, LN_QFID>(cb_xc, cb_xc);
    cb_reserve_back(cb_tmp, MK);
    for (uint32_t t0 = 0; t0 < MK; t0 += 4) {
        const uint32_t n = MK - t0 < 4 ? MK - t0 : 4;
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j)
            ln_prologue::mul<BroadcastType::NONE, LN_QFID>(cb_xc, cb_xc, t0 + j, t0 + j, j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_tmp);
        tile_regs_release();
    }
    cb_push_back(cb_tmp, MK);

    cb_wait_front(cb_tmp, MK);
    reconfig_data_format(cb_tmp, cb_scaler);
    pack_reconfig_data_format(cb_var);
    cb_reserve_back(cb_var, Mb);
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(cb_tmp, cb_scaler, cb_var);
    MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
    tile_regs_acquire();
    for (uint32_t j = 0; j < Mb; ++j) {
        const uint32_t base = j * Kt;
        for (uint32_t i = 0; i < Kt; ++i) {
            MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(
                cb_tmp, cb_scaler, j)));
            UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(cb_tmp, cb_scaler, base + i, 0)));
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < Mb; ++j) pack_tile(j, cb_var);
    tile_regs_release();
    reduce_uninit<true>();
    cb_push_back(cb_var, Mb);
    cb_pop_front(cb_tmp, MK);

    cb_wait_front(cb_var, Mb);
    reconfig_data_format(cb_var, cb_eps);
    pack_reconfig_data_format(cb_rstd);
    add_tiles_init(cb_var, cb_eps);
    cb_reserve_back(cb_rstd, Mb);
    tile_regs_acquire();
    for (uint32_t j = 0; j < Mb; ++j) add_tiles(cb_var, cb_eps, j, 0, j);
    rsqrt_tile_init();
    for (uint32_t j = 0; j < Mb; ++j) rsqrt_tile(j);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < Mb; ++j) pack_tile(j, cb_rstd);
    tile_regs_release();
    cb_push_back(cb_rstd, Mb);
    cb_pop_front(cb_var, Mb);
    cb_wait_front(cb_rstd, Mb);

    // Phase 4: xn_cb[dt * IL + b0 + mi] = (xc * rstd) * gamma + beta.
    reconfig_data_format(cb_xc, cb_rstd);
    pack_reconfig_data_format(cb_tmp);
    mul_bcast_cols_init_short(cb_xc, cb_rstd);
    ln_prologue::mul_math_init<BroadcastType::COL, LN_CFID>(cb_xc, cb_rstd);
    cb_reserve_back(cb_tmp, MK);
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        for (uint32_t i0 = 0; i0 < Kt; i0 += 4) {
            const uint32_t n = Kt - i0 < 4 ? Kt - i0 : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j)
                ln_prologue::mul<BroadcastType::COL, LN_CFID>(cb_xc, cb_rstd, mi * Kt + i0 + j, mi, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_tmp);
            tile_regs_release();
        }
    }
    cb_push_back(cb_tmp, MK);
    cb_pop_front(cb_xc, MK);
    cb_pop_front(cb_rstd, Mb);

    cb_wait_front(cb_tmp, MK);
    reconfig_data_format(cb_tmp, cb_gamma);
    pack_reconfig_data_format(cb_xc);
    mul_bcast_rows_init_short(cb_tmp, cb_gamma);
    ln_prologue::mul_math_init<BroadcastType::ROW, LN_GFID>(cb_tmp, cb_gamma);
    cb_reserve_back(cb_xc, MK);
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        for (uint32_t i0 = 0; i0 < Kt; i0 += 4) {
            const uint32_t n = Kt - i0 < 4 ? Kt - i0 : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j)
                ln_prologue::mul<BroadcastType::ROW, LN_GFID>(cb_tmp, cb_gamma, mi * Kt + i0 + j, i0 + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_xc);
            tile_regs_release();
        }
    }
    cb_push_back(cb_xc, MK);
    cb_pop_front(cb_tmp, MK);

    cb_wait_front(cb_xc, MK);
    reconfig_data_format(cb_xc, cb_beta);
    pack_reconfig_data_format(xn_cb);
    add_bcast_rows_init_short(cb_xc, cb_beta);
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        for (uint32_t i0 = 0; i0 < Kt; i0 += 4) {
            const uint32_t n = Kt - i0 < 4 ? Kt - i0 : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) add_tiles_bcast_rows(cb_xc, cb_beta, mi * Kt + i0 + j, i0 + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile<true>(j, xn_cb, (i0 + j) * IL + b0 + mi);
            tile_regs_release();
        }
    }
    cb_pop_front(cb_xc, MK);
}
#ifdef T1_LN_FAST
// Faster 4-row-tile batch layer norm:
// 1. mean via matmul_tiles against full 1/K scaler tile -> replicated in all 32 cols (eliminates col-bcast on sub).
// 2. sum_k xc^2 accumulated in-DST -> 4 tiles instead of 16 in cb_tmp.
// 3. var via matmul_tiles against full 1/K scaler tile -> replicated in all 32 cols (eliminates col-bcast on mul).
// 4. (xc * rstd) * gamma + beta fused in-DST via binary_dest_reuse_tiles against row-replicated gamma/beta
//    (eliminates 32 fp32 L1 tile round-trips through cb_tmp and cb_xc).
static inline void layer_norm_batch_4_fast(uint32_t b0) {
    constexpr uint32_t Mb = 4;
    constexpr uint32_t MK = Mb * Kt;
    if constexpr (ABL & 1) {
        cb_wait_front(cb_x, MK);
        cb_pop_front(cb_x, MK);
        return;
    }

    // Phase 1: mean[mi] = sum_k x[mi, k] @ (1/K) (replicated across all 32 cols).
    // 1/128 = 2^-7 is exact in LoFi srcA (5-bit mantissa) and srcB keeps all 7 bf16 mantissa bits.
    cb_wait_front(cb_x, MK);
    reconfig_data_format(cb_scaler, cb_x);
    pack_reconfig_data_format(cb_mean);
    cb_reserve_back(cb_mean, Mb);
    tile_regs_acquire();
    UNPACK((llk_unpack_AB_matmul_init(cb_x, cb_scaler, 0)));
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE>(cb_x, cb_scaler, 0)));
    for (uint32_t j = 0; j < Mb; ++j)
        for (uint32_t i = 0; i < Kt; ++i) {
            UNPACK((llk_unpack_AB_matmul(cb_x, cb_scaler, j * Kt + i, 0)));
            MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE>(j)));
        }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < Mb; ++j) pack_tile(j, cb_mean);
    tile_regs_release();
    cb_push_back(cb_mean, Mb);

    // Phase 2: xc = x - mean (non-broadcast, full-tile).
    cb_wait_front(cb_mean, Mb);
    reconfig_data_format(cb_x, cb_mean);
    pack_reconfig_data_format(cb_xc);
    sub_tiles_init(cb_x, cb_mean);
    cb_reserve_back(cb_xc, MK);
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        for (uint32_t i0 = 0; i0 < Kt; i0 += 4) {
            const uint32_t n = Kt - i0 < 4 ? Kt - i0 : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) sub_tiles(cb_x, cb_mean, mi * Kt + i0 + j, mi, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_xc);
            tile_regs_release();
        }
    }
    cb_push_back(cb_xc, MK);
    cb_pop_front(cb_x, MK);
    cb_pop_front(cb_mean, Mb);

    // Phase 3: tmp[mi] = sum_k xc[mi, k]^2 accumulated in-DST (4 tiles instead of 16), then var = tmp @ (1/K) + eps -> rstd.
    cb_wait_front(cb_xc, MK);
    reconfig_data_format(cb_xc, cb_xc);
    pack_reconfig_data_format(cb_tmp);
    mul_tiles_init(cb_xc, cb_xc);
    ln_prologue::mul_math_init<BroadcastType::NONE, LN_QFID>(cb_xc, cb_xc);
    cb_reserve_back(cb_tmp, Mb);
    tile_regs_acquire();
    for (uint32_t mi = 0; mi < Mb; ++mi)
        for (uint32_t k = 0; k < Kt; ++k)
            ln_prologue::mul<BroadcastType::NONE, LN_QFID>(cb_xc, cb_xc, mi * Kt + k, mi * Kt + k, mi);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t mi = 0; mi < Mb; ++mi) pack_tile(mi, cb_tmp);
    tile_regs_release();
    cb_push_back(cb_tmp, Mb);

    // Fuse var = tmp @ (1/K), + eps, and rsqrt(var + eps) into ONE DST acquire (eliminates cb_var round-trip!).
    cb_wait_front(cb_tmp, Mb);
    reconfig_data_format(cb_scaler, cb_tmp);
    pack_reconfig_data_format(cb_rstd);
    cb_reserve_back(cb_rstd, Mb);
    tile_regs_acquire();
    UNPACK((llk_unpack_AB_matmul_init(cb_tmp, cb_scaler, 0)));
    MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE>(cb_tmp, cb_scaler, 0)));
    for (uint32_t j = 0; j < Mb; ++j) {
        UNPACK((llk_unpack_AB_matmul(cb_tmp, cb_scaler, j, 0)));
        MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE>(j)));
    }
    reconfig_data_format(cb_eps, cb_eps);
    binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_eps);
    for (uint32_t j = 0; j < Mb; ++j)
        binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_eps, 0, j);
    rsqrt_tile_init();
    for (uint32_t j = 0; j < Mb; ++j) rsqrt_tile(j);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < Mb; ++j) pack_tile(j, cb_rstd);
    tile_regs_release();
    cb_push_back(cb_rstd, Mb);
    cb_pop_front(cb_tmp, Mb);
    cb_wait_front(cb_rstd, Mb);

    // Phase 4: xn_cb = (xc * rstd) * gamma + beta fused in-DST (zero intermediate L1 round-trips).
    pack_reconfig_data_format(xn_cb);
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        for (uint32_t i0 = 0; i0 < Kt; i0 += 4) {
            const uint32_t n = Kt - i0 < 4 ? Kt - i0 : 4;
            tile_regs_acquire();
            reconfig_data_format(cb_xc, cb_rstd);
            mul_tiles_init(cb_xc, cb_rstd);
            for (uint32_t j = 0; j < n; ++j) mul_tiles(cb_xc, cb_rstd, mi * Kt + i0 + j, mi, j);
            reconfig_data_format_srcb(cb_gamma);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gamma);
            for (uint32_t j = 0; j < n; ++j)
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_gamma, i0 + j, j);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_beta);
            for (uint32_t j = 0; j < n; ++j)
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_beta, i0 + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile<true>(j, xn_cb, (i0 + j) * IL + b0 + mi);
            tile_regs_release();
        }
    }
    cb_pop_front(cb_xc, MK);
    cb_pop_front(cb_rstd, Mb);
}
#endif
#endif

void kernel_main() {
    const uint32_t nunits = get_arg_val<uint32_t>(0);

    mm_init(w_cb, xn_cb, p_cb, 1);
#ifdef T1_PSIG
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));   // the packer thread's SFPU address modes
#endif
    cb_wait_front(w_cb, 2 * QN * Kt);
    cb_wait_front(cb_gamma, Kt);
    cb_wait_front(cb_beta, Kt);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);
    if constexpr (NG) cb_wait_front(wo_cb, Kt * NG);

    for (uint32_t u = 0; u < nunits; ++u) {
        // 1. layer_norm of the unit's IL row tiles (T1PRE: the reader fills xn_cb with them).
        if constexpr (!T1PRE) {
            cb_reserve_back(xn_cb, IL * Kt);
#ifdef T1_LN_BATCH
#ifdef T1_LN_FAST
            for (uint32_t b0 = 0; b0 < IL; b0 += 4) layer_norm_batch_4_fast(b0);
#else
            for (uint32_t b0 = 0; b0 < IL; b0 += 4) layer_norm_batch_4(b0);
#endif
#else
            for (uint32_t il = 0; il < IL; ++il) layer_norm_row(il);
#endif
            cb_push_back(xn_cb, IL * Kt);
        }
        cb_wait_front(xn_cb, IL * Kt);

        // 2. g_out = xn @ Wg_out, row tile by row tile, one K block in k order.
        if constexpr (NG) {
            mm_block_init_short(xn_cb, wo_cb, false, GSBW, 1, Kt);
            reconfig_data_format(wo_cb, xn_cb);
            pack_reconfig_data_format(go_cb);
            for (uint32_t il = 0; il < IL; ++il) {
                cb_reserve_back(go_cb, NG);
                for (uint32_t n0 = 0; n0 < NG && !(ABL & 2); n0 += GSBW) {
                    tile_regs_acquire();
                    uint32_t i0 = il;
                    uint32_t i1 = n0;
                    for (uint32_t k = 0; k < Kt; ++k, i0 += IL, i1 += NG)
                        matmul_block(xn_cb, wo_cb, i0, i1, 0, false, GSBW, 1, Kt);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < GSBW; ++i) pack_tile<true>(i, go_cb, n0 + i);
                    tile_regs_release();
                }
                cb_push_back(go_cb, NG);
            }
        }

        // 3. gin_moved's gated projection on xn. The sigmoid is re-initialised every unit: the
        // prologue's rsqrt init reprograms the SFPU (as in T2).
#if defined(T1_PSIG) && defined(T1_PSIG_NOSTALL)
        // Skip MATH sigmoid_tile_init under nostall packer sigmoid; packer SFPU constants load on qi == 0 after SEMWAIT.
#else
        sigmoid_tile_init();
#endif
        if constexpr (MASK) cb_wait_front(m_cb, IL);
        constexpr uint32_t QORD =
#ifdef T1_Q_ORDER
            T1_Q_ORDER;
#else
            0;
#endif
        auto map_q = [](uint32_t qi) -> uint32_t {
            if constexpr (QORD == 1 && QN % 2 == 0) {
                // Even qi -> a (reader), odd qi -> b (writer).
                return (qi >> 1) + (qi & 1u) * (QN / 2);
            } else if constexpr (QORD == 2 && QN % 4 == 0) {
                // Alternating pairs: (a0, a1, b0, b1, a2, a3, b2, b3) so both reader and writer alternate a (L1) / b (DRAM).
                const uint32_t blk = qi >> 2;
                const uint32_t rem = qi & 3u;
                return (rem < 2 ? 0 : QN / 2) + blk * 2 + (rem & 1u);
            } else if constexpr (QORD == 3 && QN % 2 == 0) {
                // Even qi -> b (reader), odd qi -> a (writer): splits b DRAM writes (NOC 0) from g_out DRAM writes (NOC 1).
                return (qi >> 1) + (1u - (qi & 1u)) * (QN / 2);
            } else if constexpr (QORD == 4 && QN % 4 == 0) {
                // Alternating pairs, b first: (b0, b1, a0, a1, b2, b3, a2, a3) so the final tiles are fast L1 `a` writes.
                const uint32_t blk = qi >> 2;
                const uint32_t rem = qi & 3u;
                return (rem < 2 ? QN / 2 : 0) + blk * 2 + (rem & 1u);
            } else {
                return qi;
            }
        };
#if T1FGATE
        static_assert(!MASK && !(RNE & 1) && IL % 2 == 0, "T1FGATE: unmasked, no output RNE, even IL");
        mm_block_init_short(w_cb, xn_cb, true, 2, 2, QN * Kt);
        reconfig_data_format(xn_cb, w_cb);
        pack_reconfig_data_format(out_cb);
        for (uint32_t qi = 0; qi < QN; ++qi) {
            const uint32_t q = map_q(qi);
            const uint32_t ocb = T1SPLIT && !(qi & 1) ? out_rd_cb : out_cb;
            cb_reserve_back(ocb, IL);
            for (uint32_t il0 = 0; il0 < IL; il0 += 2) {
                tile_regs_acquire();
                if constexpr (!(ABL & 4)) {
                    uint32_t i0 = q * Kt;   // the block's second w row is QN * Kt further: g of the same channel tile
                    uint32_t i1 = il0;
                    for (uint32_t k = 0; k < Kt; ++k, ++i0, i1 += IL)
                        matmul_block(w_cb, xn_cb, i0, i1, 0, true, 2, 2, QN * Kt);
                }
                tile_regs_commit();
#ifdef T1_PSIG_NOSTALL
                PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
                                 semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
                PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                if constexpr (!(ABL & 512)) {
                    if constexpr (SIGPOLY == 4) {
                        if (qi == 0 && il0 == 0) gate_lut2z_init_pack();
                        gate_lut2z_tiles_pack_nostall<2, 2>(0);
                    } else if constexpr (SIGPOLY == 5) {
                        if (qi == 0 && il0 == 0) gate_lut2z60_init_pack();
                        gate_lut2z_tiles_pack_nostall<2, 2>(0);
                    } else {
                        if (qi == 0 && il0 == 0) sigmoid_poly_pack_init<SIGPOLY>();
                        gate_poly_tiles_pack_nostall<SIGPOLY, 2, 2, false>(0);
                    }
                }
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
#else
                PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG,
                                 semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
                PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                if constexpr (!(ABL & 512)) {
                    gate_poly_tile_pack<SIGPOLY, 2>(0);
                    gate_poly_tile_pack<SIGPOLY, 2>(1);
                }
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
#endif
                pack_tile<true>(0, ocb, il0);
                pack_tile<true>(1, ocb, il0 + 1);
                tile_regs_release();
            }
            cb_push_back(ocb, IL);
        }
#else
        auto emit_g = [&](uint32_t q, bool first_g) {
            pack_reconfig_data_format(g_cb);
            cb_reserve_back(g_cb, IL);
            for (uint32_t il0 = 0; il0 < IL && !(ABL & 4); il0 += SBW) {
                tile_regs_acquire();
                uint32_t i0 = (QN + q) * Kt;
                uint32_t i1 = il0;
                for (uint32_t k = 0; k < Kt; ++k, ++i0, i1 += IL)
                    matmul_block(w_cb, xn_cb, i0, i1, 0, true, SBW, 1, Kt);
#ifndef T1_PSIG
                if constexpr (!(ABL & 512)) {
                    if constexpr (SIGPOLY == 3) {
                        if (first_g && il0 == 0) sigmoid_lut2_init();
                        for (uint32_t i = 0; i < SBW; ++i) sigmoid_lut2_tile_noinit(i);
                    } else if constexpr (SIGPOLY) {
                        for (uint32_t i = 0; i < SBW; ++i) sigmoid_poly_tile<SIGPOLY>(i);
                    } else {
                        for (uint32_t i = 0; i < SBW; ++i) sigmoid_bf16_tile(i);
                    }
                }
#endif
                if constexpr (RNE & 2) {
                    for (uint32_t i = 0; i < SBW; ++i) round_bf16_rne_tile(i);
                }
                tile_regs_commit();
#ifdef T1_PSIG
#ifdef T1_PSIG_NOSTALL
                PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
                                 semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
                PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                if constexpr (!(ABL & 512)) {
                    if constexpr (SIGPOLY == 3) {
                        if (first_g && il0 == 0) sigmoid_lut2_init_pack();
                        sigmoid_lut2_tiles_pack_nostall<SBW>(0);
                    } else {
                        if (first_g && il0 == 0) sigmoid_poly_pack_init<SIGPOLY>();
                        sigmoid_poly_tiles_pack_nostall<SIGPOLY, SBW, false>(0);
                    }
                }
#else
                PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG,
                                 semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
                PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                if constexpr (!(ABL & 512)) {
                    if constexpr (SIGPOLY == 3) {
                        if (first_g && il0 == 0) sigmoid_lut2_init_pack();
                        sigmoid_lut2_tiles_pack_nostall<SBW>(0);
                    } else {
                        for (uint32_t i = 0; i < SBW; ++i) sigmoid_poly_tile_pack<SIGPOLY>(i);
                    }
                }
#endif
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
#else
                tile_regs_wait();
#endif
                for (uint32_t i = 0; i < SBW; ++i) pack_tile<true>(i, g_cb, il0 + i);
                tile_regs_release();
            }
            cb_push_back(g_cb, IL);
        };
        auto emit_p = [&](uint32_t q) {
            pack_reconfig_data_format(p_cb);
            cb_reserve_back(p_cb, IL);
            for (uint32_t il0 = 0; il0 < IL && !(ABL & 4); il0 += SBW) {
                tile_regs_acquire();
                uint32_t i0 = q * Kt;
                uint32_t i1 = il0;
                for (uint32_t k = 0; k < Kt; ++k, ++i0, i1 += IL)
                    matmul_block(w_cb, xn_cb, i0, i1, 0, true, SBW, 1, Kt);
                if constexpr (RNE & 2) {
                    for (uint32_t i = 0; i < SBW; ++i) round_bf16_rne_tile(i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < SBW; ++i) pack_tile<true>(i, p_cb, il0 + i);
                tile_regs_release();
            }
            cb_push_back(p_cb, IL);
        };
        auto emit_gate = [&](uint32_t qi, uint32_t q) {
            const uint32_t ocb = T1SPLIT && !(qi & 1) ? out_rd_cb : out_cb;
            cb_wait_front(p_cb, IL);
            cb_wait_front(g_cb, IL);
            cb_reserve_back(ocb, IL);
            reconfig_data_format(p_cb, g_cb);
            if constexpr (!(ABL & 8)) {
                const bool masked = MASK && t1_q::Route<CT2, Q0, QN>::is_a(Q0 + q);
                if (masked) {
#ifdef T1_LN_BATCH
                    // Hoist init/reconfig across GM_BLK tiles (IL when IL <= 16, else 4 to keep IL=32 L1 budget).
                    constexpr uint32_t GM_BLK = IL <= 16 ? IL : 4;
#else
                    constexpr uint32_t GM_BLK = 4;
#endif
                    for (uint32_t g0 = 0; g0 < IL; g0 += GM_BLK) {
                        cb_reserve_back(gm_cb, GM_BLK);
                        mul_bcast_rows_init_short(g_cb, m_cb);
                        pack_reconfig_data_format(gm_cb);
                        for (uint32_t t0 = 0; t0 < GM_BLK; t0 += 4) {
                            tile_regs_acquire();
                            for (uint32_t i = 0; i < 4; ++i)
                                mul_tiles_bcast_rows(g_cb, m_cb, g0 + t0 + i, g0 + t0 + i, i);
                            tile_regs_commit();
                            tile_regs_wait();
                            for (uint32_t i = 0; i < 4; ++i) pack_tile(i, gm_cb);
                            tile_regs_release();
                        }
                        cb_push_back(gm_cb, GM_BLK);
                        cb_wait_front(gm_cb, GM_BLK);
                        mul_tiles_init(p_cb, gm_cb);
                        pack_reconfig_data_format(ocb);
                        for (uint32_t t0 = 0; t0 < GM_BLK; t0 += 4) {
                            tile_regs_acquire();
                            for (uint32_t i = 0; i < 4; ++i) mul_tiles(p_cb, gm_cb, g0 + t0 + i, t0 + i, i);
                            if constexpr (RNE & 1) {
                                for (uint32_t i = 0; i < 4; ++i) round_bf16_rne_tile(i);
                            }
                            tile_regs_commit();
                            tile_regs_wait();
                            for (uint32_t i = 0; i < 4; ++i) pack_tile(i, ocb);
                            tile_regs_release();
                        }
                        cb_pop_front(gm_cb, GM_BLK);
                    }
                } else {
                    mul_tiles_init(p_cb, g_cb);
                    pack_reconfig_data_format(ocb);
                    for (uint32_t t0 = 0; t0 < IL; t0 += 4) {
                        tile_regs_acquire();
                        for (uint32_t i = 0; i < 4; ++i) mul_tiles(p_cb, g_cb, t0 + i, t0 + i, i);
                        if constexpr (RNE & 1) {
                            for (uint32_t i = 0; i < 4; ++i) round_bf16_rne_tile(i);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t i = 0; i < 4; ++i) pack_tile(i, ocb);
                        tile_regs_release();
                    }
                }
            }
            cb_push_back(ocb, IL);
            cb_pop_front(p_cb, IL);
            cb_pop_front(g_cb, IL);
        };
#if defined(T1_PIPE_G) && defined(T1_PSIG)
        // 1-channel lookahead on g (g_cb depth = 2*IL): hides V=1 packer sigmoid behind p[qi] + g[qi+1]
        // without delaying out_cb[0] until all QN channels finish.
        mm_block_init_short(w_cb, xn_cb, true, SBW, 1, Kt);
        reconfig_data_format(xn_cb, w_cb);
        emit_g(map_q(0), true);
        for (uint32_t qi = 0; qi < QN; ++qi) {
            const uint32_t q = map_q(qi);
            if (qi > 0) {
                mm_block_init_short(w_cb, xn_cb, true, SBW, 1, Kt);
                reconfig_data_format(xn_cb, w_cb);
            }
            emit_p(q);
            if (qi + 1 < QN) emit_g(map_q(qi + 1), false);
            emit_gate(qi, q);
        }
#else
        for (uint32_t qi = 0; qi < QN; ++qi) {
            const uint32_t q = map_q(qi);
#if defined(T1_PSIG) && defined(T1_PSIG_FIRST)
            mm_block_init_short(w_cb, xn_cb, true, SBW, 1, Kt);
            reconfig_data_format(xn_cb, w_cb);
            emit_g(q, qi == 0);
            emit_p(q);
#else
            mm_block_init_short(w_cb, xn_cb, true, SBW, 1, Kt);
            reconfig_data_format(xn_cb, w_cb);
            emit_p(q);
            mm_block_init_short(w_cb, xn_cb, true, SBW, 1, Kt);
            reconfig_data_format(xn_cb, w_cb);
            emit_g(q, qi == 0);
#endif
            emit_gate(qi, q);
        }
#endif
#endif
        cb_pop_front(xn_cb, IL * Kt);
        if constexpr (MASK) cb_pop_front(m_cb, IL);
    }
}
