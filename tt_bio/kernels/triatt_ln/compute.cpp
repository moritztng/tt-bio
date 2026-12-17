// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// triatt_ln compute (tt_bio/triatt_ln.py): per row tile of the raw pair x, the channel LayerNorm
// (kernels/common/ln_prologue.hpp, as trimul T1) packed bf16 into c_1, then xn @ W for the NW
// output tiles [q | k | v | g | bias], SBW tiles a DST block, packed in n order to c_2.
// fp32 DEST (the statistics), the caller's fidelity. LNS (= G): the G cores of a row block, one per column group,
// each norm every G-th row and project the partners' xn for the rest, so no row is normed twice.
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
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/transpose_wh.h"
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#include "../common/ln_prologue.hpp"

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t NW = get_compile_time_arg_val(1);
constexpr uint32_t RNE = get_compile_time_arg_val(2);   // 1: round to nearest even before the pack
// Bench-only stage skips (triatt_ln.ABL, perf/spd_m_protenix/tl_attr.py), the output then wrong by design: 1 the
// layer_norm, 2 the projection, 4 the writer's DRAM writes, 8 the reader's DRAM reads of x. 0 in production.
constexpr uint32_t ABL = get_compile_time_arg_val(3);
#ifndef NQ
#define NQ 0   // triatt_ln_b8: tiles n < nq (runtime arg 1: q, k, v) pack bfp8 to c_2, the rest bf16 to c_4 at n - nq
#endif
#ifndef HM
#define HM 0   // triatt_ln.BIAS_HEADS: the bias tile (this group's tile runtime arg 3) leaves transposed, h rows x j
#endif
#ifndef LNS
#define LNS 0  // triatt_ln.LN_SHARE: G; this core norms rows i % G == runtime arg 2 and takes the others' xn in c_5
#endif
#ifndef OPT_CMP
#define OPT_CMP 0  // 1: skip redundant per-block pack_reconfig and end-of-row transpose_bias mm_init
#endif
#ifndef CMP_BATCH
#define CMP_BATCH 0  // >1: process up to CMP_BATCH rows stage-major in LN + bias-first batched projection
#endif
#ifndef BBLK
#define BBLK 4       // tiles per DST acquire inside CMP_BATCH LN eltwise stages (1..4)
#endif
#ifndef MM2X2
#define MM2X2 0      // 1: 2x2 subblock matmul in CMP_BATCH projection (reuses both xn and w)
#endif
#ifndef LN_FUSE
#define LN_FUSE 0    // 1: fuse var+rstd and (xc*rstd)*gamma+beta in DEST via binary_dest_reuse_tiles
#endif
constexpr uint32_t SBW = 4;                              // fp32 half-sync DST holds 4 tiles
constexpr uint32_t NFULL = NW / SBW * SBW;

constexpr uint32_t w_cb = tt::CBIndex::c_0;      // W [Kt x NW], resident
constexpr uint32_t xn_cb = tt::CBIndex::c_1;     // layer_norm(x) of one row tile, Kt tiles
constexpr uint32_t xp_cb = tt::CBIndex::c_5;     // LNS: the partner cores' xn of the rows they norm (reader.cpp)
constexpr uint32_t tok_cb = tt::CBIndex::c_6;    // LNS: one empty page per own xn, tells the writer it is in c_1
constexpr uint32_t out_cb = tt::CBIndex::c_2;    // NW tiles a row tile to the writer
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
constexpr uint32_t bias_cb = tt::CBIndex::c_18;  // HM: the bias tile packed as it is, unpacked transposed

struct LnCbs {
    static constexpr uint32_t Kt = ::Kt, x = cb_x, gamma = cb_gamma, beta = cb_beta, scaler = cb_scaler,
        eps = cb_eps, mean = cb_mean, var = cb_var, rstd = cb_rstd, xc = cb_xc, tmp = cb_tmp;
};

// HM: the bias tile is packed bf16 to c_18 and comes back through the unpacker's transpose, so it leaves exactly
// as the permute would have left it. transpose_wh_dest in DST after the matmul moved q, k, v and g as well as the
// bias (perf/mol1_triattn/bh_diag.py): it stalls on a srcA valid the matmul does not leave and clears the next one.
ALWI void transpose_bias(uint32_t a_cb, uint32_t cb, uint32_t slot, bool reinit_mm) {
    cb_wait_front(bias_cb, 1);
    transpose_wh_init_short(bias_cb);
    tile_regs_acquire();
    transpose_wh_tile(bias_cb, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, cb, slot);
    tile_regs_release();
    cb_pop_front(bias_cb, 1);
    if (reinit_mm) {
        mm_block_init_short(a_cb, w_cb, false, SBW, 1, Kt);   // the next full block's; a tail inits its own
        reconfig_data_format(w_cb, a_cb);
    }
}

template <uint32_t W>
ALWI void project(uint32_t a_cb, uint32_t n0, uint32_t nq, uint32_t bi, uint32_t a_off = 0) {
    const uint32_t b = HM ? bi - n0 : W;   // the bias tile's place in this block, W (or more) if not here
    if (HM && b < W) cb_reserve_back(bias_cb, 1);
    tile_regs_acquire();
    uint32_t i1 = n0;
    for (uint32_t k = 0; k < Kt; ++k, i1 += NW) matmul_block(a_cb, w_cb, a_off + k, i1, 0, false, W, 1, Kt);
    if constexpr (RNE) {
        for (uint32_t i = 0; i < W; ++i) round_bf16_rne_tile(i);
    }
    tile_regs_commit();
    tile_regs_wait();
    // nq is a multiple of SBW, so a block never straddles the two buffers
    const uint32_t cb = NQ && n0 >= nq ? (uint32_t)tt::CBIndex::c_4 : out_cb, at = NQ && n0 >= nq ? n0 - nq : n0;
    if constexpr (NQ) {
        if constexpr (!OPT_CMP) {
            pack_reconfig_data_format(cb);
        } else if (n0 == nq) {
            pack_reconfig_data_format(cb);
        }
    }
    for (uint32_t i = 0; i < W; ++i) {
        if (HM && i == b) {
            if constexpr (OPT_CMP && NQ) {
                if (cb == out_cb) pack_reconfig_data_format(bias_cb);
            }
            pack_tile<true>(i, bias_cb, 0);
            if constexpr (OPT_CMP && NQ) {
                if (cb == out_cb) pack_reconfig_data_format(cb);
            }
        } else {
            pack_tile<true>(i, cb, at + i);
        }
    }
    tile_regs_release();
    if (HM && b < W) {
        cb_push_back(bias_cb, 1);
        transpose_bias(a_cb, cb, at + b, !OPT_CMP || (n0 + W < NW));
    }
}

#if CMP_BATCH > 1
static_assert(!LNS, "CMP_BATCH requires LNS == 0");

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
    if constexpr (OP == B_MUL) { mul_tiles_init(a, b_cb); ln_prologue::mul_math_init<BroadcastType::NONE, LN_QFID>(a, b_cb); }
    if constexpr (OP == B_MUL_COL) { mul_bcast_cols_init_short(a, b_cb); ln_prologue::mul_math_init<BroadcastType::COL, LN_CFID>(a, b_cb); }
    if constexpr (OP == B_MUL_ROW) { mul_bcast_rows_init_short(a, b_cb); ln_prologue::mul_math_init<BroadcastType::ROW, LN_GFID>(a, b_cb); }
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

ALWI void layer_norm_batch(uint32_t B) {
    row_mean_batch(cb_x, cb_mean, B, false);
    cb_wait_front(cb_mean, B);
    stage_batch<B_SUB_COL>(cb_x, cb_mean, cb_xc, B);
    cb_pop_front(cb_x, B * Kt);
    cb_pop_front(cb_mean, B);
    cb_wait_front(cb_xc, B * Kt);
    stage_batch<B_MUL>(cb_xc, cb_xc, cb_tmp, B);
#if LN_FUSE
    reconfig_data_format(cb_tmp, cb_scaler);
    pack_reconfig_data_format(cb_rstd);
    cb_wait_front(cb_tmp, B * Kt);
    cb_reserve_back(cb_rstd, B);
    tile_regs_acquire();
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(cb_tmp, cb_scaler, cb_rstd);
    MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t i = 0; i < Kt; ++i) {
            MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(cb_tmp, cb_scaler, b)));
            UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(cb_tmp, cb_scaler, b * Kt + i, 0)));
        }
    }
    reduce_uninit<true>();
    reconfig_data_format(cb_tmp, cb_eps);
    binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_eps);
    for (uint32_t b = 0; b < B; ++b) {
        binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_eps, 0, b);
    }
    rsqrt_tile_init();
    for (uint32_t b = 0; b < B; ++b) rsqrt_tile(b);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < B; ++b) pack_tile(b, cb_rstd);
    tile_regs_release();
    cb_push_back(cb_rstd, B);
    cb_pop_front(cb_tmp, B * Kt);

    cb_wait_front(cb_rstd, B);
    pack_reconfig_data_format(xn_cb);
    cb_reserve_back(xn_cb, B * Kt);
    for (uint32_t row = 0; row < B; ++row) {
        const uint32_t base = row * Kt;
        for (uint32_t i0 = 0; i0 < Kt; i0 += BBLK) {
            const uint32_t n = (Kt - i0 < BBLK) ? (Kt - i0) : BBLK;
            tile_regs_acquire();
            reconfig_data_format(cb_xc, cb_rstd);
            mul_bcast_cols_init_short(cb_xc, cb_rstd);
            ln_prologue::mul_math_init<BroadcastType::COL, LN_CFID>(cb_xc, cb_rstd);
            for (uint32_t j = 0; j < n; ++j) {
                ln_prologue::mul<BroadcastType::COL, LN_CFID>(cb_xc, cb_rstd, base + i0 + j, row, j);
            }
            reconfig_data_format(cb_xc, cb_gamma);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gamma);
            for (uint32_t j = 0; j < n; ++j) {
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_gamma, i0 + j, j);
            }
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_beta);
            for (uint32_t j = 0; j < n; ++j) {
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_beta, i0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, xn_cb);
            tile_regs_release();
        }
    }
    cb_push_back(xn_cb, B * Kt);
    cb_pop_front(cb_xc, B * Kt);
    cb_pop_front(cb_rstd, B);
#else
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
    stage_batch<B_ADD_ROW>(cb_xc, cb_beta, xn_cb, B);
    cb_pop_front(cb_xc, B * Kt);
#endif
}

ALWI void project_batch(uint32_t B, uint32_t nq, uint32_t bi) {
    if (NQ && HM && bi == NFULL && NW == NFULL + 1 && nq == NFULL) {
        // Step 1: B x 1 batched bias matmul + B-tile transpose_wh -> c_4 (so writer can stream immediately in Step 2)
        cb_reserve_back(bias_cb, B);
        mm_block_init_short(xn_cb, w_cb, false, 1, B, Kt);
        reconfig_data_format(w_cb, xn_cb);
        pack_reconfig_data_format(bias_cb);
        tile_regs_acquire();
        for (uint32_t k = 0, i1 = NFULL; k < Kt; ++k, i1 += NW) {
            matmul_block(xn_cb, w_cb, k, i1, 0, false, 1, B, Kt);
        }
        if constexpr (RNE) {
            for (uint32_t b = 0; b < B; ++b) round_bf16_rne_tile(b);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t b = 0; b < B; ++b) pack_tile<true>(b, bias_cb, b);
        tile_regs_release();
        cb_push_back(bias_cb, B);

        cb_wait_front(bias_cb, B);
        cb_reserve_back(tt::CBIndex::c_4, B);
        transpose_wh_init_short(bias_cb);
        pack_reconfig_data_format(tt::CBIndex::c_4);
        tile_regs_acquire();
        for (uint32_t b = 0; b < B; ++b) transpose_wh_tile(bias_cb, b, b);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t b = 0; b < B; ++b) pack_tile<true>(b, tt::CBIndex::c_4, b);
        tile_regs_release();
        cb_pop_front(bias_cb, B);
        cb_push_back(tt::CBIndex::c_4, B);

        // Step 2: q, k, v, g projection streamed to out_cb with zero reconfigs
        uint32_t b = 0;
#if MM2X2
        if (B >= 2) {
            mm_block_init_short(xn_cb, w_cb, false, 2, 2, Kt);
            reconfig_data_format(w_cb, xn_cb);
            pack_reconfig_data_format(out_cb);
            for (; b + 2 <= B; b += 2) {
                cb_reserve_back(out_cb, 2 * nq);
                for (uint32_t n0 = 0; n0 < NFULL; n0 += 2) {
                    tile_regs_acquire();
                    for (uint32_t k = 0, i1 = n0; k < Kt; ++k, i1 += NW) {
                        matmul_block(xn_cb, w_cb, b * Kt + k, i1, 0, false, 2, 2, Kt);
                    }
                    if constexpr (RNE) {
                        for (uint32_t i = 0; i < 4; ++i) round_bf16_rne_tile(i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile<true>(0, out_cb, n0);
                    pack_tile<true>(1, out_cb, n0 + 1);
                    pack_tile<true>(2, out_cb, nq + n0);
                    pack_tile<true>(3, out_cb, nq + n0 + 1);
                    tile_regs_release();
                }
                cb_push_back(out_cb, 2 * nq);
            }
        }
#endif
        if (b < B) {
            mm_block_init_short(xn_cb, w_cb, false, SBW, 1, Kt);
            reconfig_data_format(w_cb, xn_cb);
            pack_reconfig_data_format(out_cb);
            for (; b < B; ++b) {
                cb_reserve_back(out_cb, nq);
                for (uint32_t n0 = 0; n0 < NFULL; n0 += SBW) {
                    tile_regs_acquire();
                    for (uint32_t k = 0, i1 = n0; k < Kt; ++k, i1 += NW) {
                        matmul_block(xn_cb, w_cb, b * Kt + k, i1, 0, false, SBW, 1, Kt);
                    }
                    if constexpr (RNE) {
                        for (uint32_t i = 0; i < SBW; ++i) round_bf16_rne_tile(i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < SBW; ++i) pack_tile<true>(i, out_cb, n0 + i);
                    tile_regs_release();
                }
                cb_push_back(out_cb, nq);
            }
        }
        return;
    }
    // General fallback for non-HM / bf16 / non-17-col shapes
    for (uint32_t b = 0; b < B; ++b) {
        cb_reserve_back(out_cb, NQ ? nq : NW);
        if constexpr (NQ) cb_reserve_back(tt::CBIndex::c_4, NW - nq);
        mm_block_init_short(xn_cb, w_cb, false, SBW, 1, Kt);
        reconfig_data_format(w_cb, xn_cb);
        pack_reconfig_data_format(out_cb);
        for (uint32_t n0 = 0; n0 < NFULL; n0 += SBW) project<SBW>(xn_cb, n0, nq, bi, b * Kt);
        if constexpr (NW % SBW) {
            mm_block_init_short(xn_cb, w_cb, false, NW % SBW, 1, Kt);
            project<NW % SBW>(xn_cb, NFULL, nq, bi, b * Kt);
        }
        cb_push_back(out_cb, NQ ? nq : NW);
        if constexpr (NQ) cb_push_back(tt::CBIndex::c_4, NW - nq);
    }
}
#endif

void kernel_main() {
    const uint32_t nrows = get_arg_val<uint32_t>(0);
    const uint32_t nq = NQ ? get_arg_val<uint32_t>(1) : 0;
    const uint32_t bi = HM ? get_arg_val<uint32_t>(3) : 0xFFFF;

    mm_init(xn_cb, w_cb, out_cb, 0);
    cb_wait_front(w_cb, Kt * NW);
    cb_wait_front(cb_gamma, Kt);
    cb_wait_front(cb_beta, Kt);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

#if CMP_BATCH > 1
    for (uint32_t r = 0; r < nrows; r += CMP_BATCH) {
        const uint32_t B = (nrows - r < CMP_BATCH) ? (nrows - r) : CMP_BATCH;
        if constexpr (ABL & 1) {
            cb_wait_front(cb_x, B * Kt);
            cb_pop_front(cb_x, B * Kt);
            cb_reserve_back(xn_cb, B * Kt);
            cb_push_back(xn_cb, B * Kt);
        } else {
            layer_norm_batch(B);
        }
        cb_wait_front(xn_cb, B * Kt);
        if constexpr (ABL & 2) {
            for (uint32_t b = 0; b < B; ++b) {
                cb_reserve_back(out_cb, NQ ? nq : NW);
                if constexpr (NQ) cb_reserve_back(tt::CBIndex::c_4, NW - nq);
                cb_push_back(out_cb, NQ ? nq : NW);
                if constexpr (NQ) cb_push_back(tt::CBIndex::c_4, NW - nq);
            }
        } else {
            project_batch(B, nq, bi);
        }
        cb_pop_front(xn_cb, B * Kt);
    }
#else
    // LNS walks rows in groups of G: norm this core's row of the group first, then project all G, so the G cores
    // norm at the same time instead of each waiting on another's norm between projections.
    const uint32_t own = LNS ? get_arg_val<uint32_t>(2) : 0;
    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t base = LNS ? r - r % (LNS ? LNS : 1) : r, o = base + own;   // the row this core norms in r's group
        if (r == base && o < nrows) {
            cb_reserve_back(xn_cb, Kt);
            if constexpr (ABL & 1) {
                cb_wait_front(cb_x, Kt);
                cb_pop_front(cb_x, Kt);
            } else {
                ln_prologue::layer_norm_row<LnCbs>(xn_cb, [](uint32_t i) { pack_tile<true>(0, xn_cb, i); });
            }
            cb_push_back(xn_cb, Kt);
            if constexpr (LNS) {
                cb_reserve_back(tok_cb, 1);
                cb_push_back(tok_cb, 1);
            }
        }
        const uint32_t a_cb = r == o ? xn_cb : xp_cb;
        cb_wait_front(a_cb, Kt);

        cb_reserve_back(out_cb, NQ ? nq : NW);
        if constexpr (NQ) cb_reserve_back(tt::CBIndex::c_4, NW - nq);
        if constexpr (!(ABL & 2)) {
            mm_block_init_short(a_cb, w_cb, false, SBW, 1, Kt);
            reconfig_data_format(w_cb, a_cb);
            pack_reconfig_data_format(out_cb);
            for (uint32_t n0 = 0; n0 < NFULL; n0 += SBW) project<SBW>(a_cb, n0, nq, bi);
            if constexpr (NW % SBW) {
                mm_block_init_short(a_cb, w_cb, false, NW % SBW, 1, Kt);
                project<NW % SBW>(a_cb, NFULL, nq, bi);
            }
        }
        cb_push_back(out_cb, NQ ? nq : NW);
        if constexpr (NQ) cb_push_back(tt::CBIndex::c_4, NW - nq);
        cb_pop_front(a_cb, Kt);
    }
#endif
}
