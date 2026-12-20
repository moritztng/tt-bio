// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// ln_split compute (tt_bio/ln_split.py): the LayerNorm of this core's KC column tiles of one row tile, with row
// statistics over all KT tiles of the row from the G cores that share it. Two-pass as ttnn.layer_norm: the partial
// row sum (x 1/K) goes to the writer, the G partials come back and their sum is the mean; then the same for the
// biased variance of x - mean. Sums of partials are SFPU adds in fp32 DEST. Then (x - mean) * rstd [* gamma] [+ beta]
// to c_2 (ln_prologue.hpp's stages), rounded to nearest even before the bf16 pack. x - mean and its square come out
// of one DEST acquire (the square on the SFPU in fp32), not a second pass that re-reads x - mean through srcA.
// FULL (AdaLN, `ln_split.adaln`): gamma and beta are this row tile's own KC tiles, a per-row scale and shift,
// multiplied and added tile by tile instead of broadcast from row 0.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#include "../common/ln_prologue.hpp"

constexpr uint32_t KC = get_compile_time_arg_val(0);
constexpr uint32_t G = get_compile_time_arg_val(1);
constexpr uint32_t HAS_W = get_compile_time_arg_val(2);
constexpr uint32_t HAS_B = get_compile_time_arg_val(3);
constexpr uint32_t FULL = get_compile_time_arg_val(4);
constexpr uint32_t SIG_W = get_compile_time_arg_val(5);

constexpr uint32_t cb_out = tt::CBIndex::c_2;
constexpr uint32_t cb_x = tt::CBIndex::c_7;
constexpr uint32_t cb_gamma = tt::CBIndex::c_8;
constexpr uint32_t cb_beta = tt::CBIndex::c_9;
constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
constexpr uint32_t cb_eps = tt::CBIndex::c_11;
constexpr uint32_t cb_p1 = tt::CBIndex::c_12;     // partial row sum / K, to the writer
constexpr uint32_t cb_parts1 = tt::CBIndex::c_13; // the G partials
constexpr uint32_t cb_mean = tt::CBIndex::c_14;
constexpr uint32_t cb_p2 = tt::CBIndex::c_15;
constexpr uint32_t cb_xc = tt::CBIndex::c_16;
constexpr uint32_t cb_tmp = tt::CBIndex::c_17;
constexpr uint32_t cb_parts2 = tt::CBIndex::c_18;
constexpr uint32_t cb_var = tt::CBIndex::c_19;
constexpr uint32_t cb_rstd = tt::CBIndex::c_20;
constexpr uint32_t cb_sig = tt::CBIndex::c_21;

constexpr uint32_t cb_m = (G == 1) ? cb_p1 : cb_mean;
constexpr uint32_t cb_v = (G == 1) ? cb_p2 : cb_var;

struct LnCbs {
    static constexpr uint32_t Kt = KC, x = cb_x, gamma = cb_gamma, beta = cb_beta, scaler = cb_scaler, eps = cb_eps,
        mean = cb_m, var = cb_v, rstd = cb_rstd, xc = cb_xc, tmp = cb_tmp;
};

// out = sum of the G tiles of `in` (popped), in fp32 DEST.
ALWI void sum_parts(uint32_t in, uint32_t out) {
    cb_wait_front(in, G);
    cb_reserve_back(out, 1);
    reconfig_data_format_srca(in);
    pack_reconfig_data_format(out);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(in);
    copy_tile(in, 0, 0);
    for (uint32_t k = 1; k < G; ++k) {
        copy_tile_to_dst_init_short(in);
        copy_tile(in, k, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    cb_push_back(out, 1);
    cb_pop_front(in, G);
}

// xc = x - mean and tmp = xc^2, KC tiles each, two tiles a DEST acquire (four fp32 slots of a half-sync dest). The
// subtraction runs twice per tile rather than an SFPU dest copy, which not every tt-metal here has.
ALWI void center_and_square() {
    reconfig_data_format(cb_x, cb_m);
    pack_reconfig_data_format(cb_xc);
    cb_reserve_back(cb_xc, KC);
    cb_reserve_back(cb_tmp, KC);
    for (uint32_t i0 = 0; i0 < KC; i0 += 2) {
        const uint32_t n = KC - i0 < 2 ? KC - i0 : 2;
        tile_regs_acquire();
        sub_bcast_cols_init_short(cb_x, cb_m);
        for (uint32_t j = 0; j < n; ++j) {
            sub_tiles_bcast_cols(cb_x, cb_m, i0 + j, 0, j);
            sub_tiles_bcast_cols(cb_x, cb_m, i0 + j, 0, 2 + j);
        }
        square_tile_init();
        for (uint32_t j = 0; j < n; ++j) square_tile(2 + j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_xc);
        for (uint32_t j = 0; j < n; ++j) pack_tile(2 + j, cb_tmp);
        tile_regs_release();
    }
    cb_push_back(cb_xc, KC);
    cb_push_back(cb_tmp, KC);
}

// `in` (KC tiles, popped) + beta, or a copy of it, packed to c_2.
ALWI void finish(uint32_t in) {
    cb_wait_front(in, KC);
    pack_reconfig_data_format(cb_out);
    if constexpr (HAS_B) {
        cb_wait_front(cb_beta, KC);
        reconfig_data_format(in, cb_beta);
        if constexpr (FULL) add_tiles_init(in, cb_beta);
        else add_bcast_rows_init_short(in, cb_beta);
    } else {
        reconfig_data_format_srca(in);
        copy_tile_to_dst_init_short(in);
    }
#if defined(LN_FAST) && LN_FAST
    cb_reserve_back(cb_out, KC);
    for (uint32_t i0 = 0; i0 < KC; i0 += 4) {
        const uint32_t n = KC - i0 < 4 ? KC - i0 : 4;
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            if constexpr (HAS_B && FULL) add_tiles(in, cb_beta, i0 + j, i0 + j, j);
            else if constexpr (HAS_B) add_tiles_bcast_rows(in, cb_beta, i0 + j, i0 + j, j);
            else copy_tile(in, i0 + j, j);
            round_bf16_rne_tile(j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_out);
        tile_regs_release();
    }
    cb_push_back(cb_out, KC);
#else
    for (uint32_t i = 0; i < KC; ++i) {   // one tile at a time, so the writer's DRAM writes overlap this stage
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
        if constexpr (HAS_B && FULL) add_tiles(in, cb_beta, i, i, 0);
        else if constexpr (HAS_B) add_tiles_bcast_rows(in, cb_beta, i, i, 0);
        else copy_tile(in, i, 0);
        round_bf16_rne_tile(0);   // the packer truncates; ttnn.layer_norm's output rounds
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
#endif
    cb_pop_front(in, KC);
}


// Exact bf16 sigmoid of cb_gamma (KC tiles, popped) into cb_sig, matching ttnn.sigmoid on bf16 bit for bit
// (exp_21f, one reciprocal iteration, fp16b rounding) even though this kernel runs with fp32_dest_acc_en=true.
ALWI void sigmoid_bf16_gamma() {
    cb_wait_front(cb_gamma, KC);
    cb_reserve_back(cb_sig, KC);
    reconfig_data_format_srca(cb_gamma);
    pack_reconfig_data_format(cb_sig);
    for (uint32_t i0 = 0; i0 < KC; i0 += 4) {
        const uint32_t n = KC - i0 < 4 ? KC - i0 : 4;
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_gamma);
        for (uint32_t j = 0; j < n; ++j) copy_tile(cb_gamma, i0 + j, j);
        MATH((llk_math_eltwise_unary_sfpu_sigmoid_init<false>()));
        for (uint32_t j = 0; j < n; ++j) {
            MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(j, VectorMode::RC)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_sig);
        tile_regs_release();
    }
    cb_push_back(cb_sig, KC);
    cb_pop_front(cb_gamma, KC);
}

void kernel_main() {
    if constexpr (G == 1) {
        const uint32_t nr = get_arg_val<uint32_t>(0);
        if (nr == 0) return;
        binary_op_init_common(cb_x, cb_scaler, cb_mean);
        cb_wait_front(cb_scaler, 1);
        cb_wait_front(cb_eps, 1);
        for (uint32_t r = 0; r < nr; ++r) {
            ln_prologue::row_mean<LnCbs>(cb_x, cb_mean, false);
            cb_wait_front(cb_mean, 1);
            center_and_square();
            cb_pop_front(cb_x, KC);
            cb_pop_front(cb_mean, 1);
            cb_wait_front(cb_xc, KC);
            ln_prologue::row_mean<LnCbs>(cb_tmp, cb_var, true);
            if constexpr (SIG_W && HAS_W) sigmoid_bf16_gamma();
            ln_prologue::rstd<LnCbs>();
            if constexpr (HAS_W && HAS_B && FULL) {
                constexpr uint32_t cb_w = SIG_W ? cb_sig : cb_gamma;
                cb_wait_front(cb_w, KC);
                cb_wait_front(cb_beta, KC);
                pack_reconfig_data_format(cb_out);
                cb_reserve_back(cb_out, KC);
                for (uint32_t i0 = 0; i0 < KC; i0 += 4) {
                    const uint32_t n = KC - i0 < 4 ? KC - i0 : 4;
                    reconfig_data_format(cb_xc, cb_rstd);
                    mul_bcast_cols_init_short(cb_xc, cb_rstd);
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < n; ++j) mul_tiles_bcast_cols(cb_xc, cb_rstd, i0 + j, 0, j);
                    reconfig_data_format_srcb(cb_w);
                    binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_w);
                    for (uint32_t j = 0; j < n; ++j)
                        binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_w, i0 + j, j);
                    reconfig_data_format_srcb(cb_beta);
                    binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_beta);
                    for (uint32_t j = 0; j < n; ++j) {
                        binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_beta, i0 + j, j);
                        round_bf16_rne_tile(j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile_block(0, cb_out, n);
                    tile_regs_release();
                }
                cb_push_back(cb_out, KC);
                cb_pop_front(cb_xc, KC);
                cb_pop_front(cb_rstd, 1);
                if constexpr (SIG_W) cb_pop_front(cb_sig, KC);
                else cb_pop_front(cb_gamma, KC);
                cb_pop_front(cb_beta, KC);
            } else {
                ln_prologue::stage<LnCbs, ln_prologue::MUL_COL, 4>(cb_xc, cb_rstd, cb_tmp);
                cb_pop_front(cb_xc, KC);
                cb_pop_front(cb_rstd, 1);
                if constexpr (HAS_W) {
                    constexpr uint32_t cb_w = SIG_W ? cb_sig : cb_gamma;
                    cb_wait_front(cb_w, KC);
                    cb_wait_front(cb_tmp, KC);
                    ln_prologue::stage<LnCbs, FULL ? ln_prologue::MUL : ln_prologue::MUL_ROW, 4>(cb_tmp, cb_w, cb_xc);
                    cb_pop_front(cb_tmp, KC);
                    if constexpr (SIG_W) cb_pop_front(cb_sig, KC);
                    else cb_pop_front(cb_gamma, KC);
                    finish(cb_xc);
                } else {
                    finish(cb_tmp);
                }
                if constexpr (HAS_B) cb_pop_front(cb_beta, KC);
            }
        }
        return;
    }
    binary_op_init_common(cb_x, cb_scaler, cb_p1);
    cb_wait_front(cb_scaler, 1);
#if !defined(LN_FAST) || !LN_FAST
    cb_wait_front(cb_eps, 1);
#endif

    ln_prologue::row_mean<LnCbs>(cb_x, cb_p1, false);         // partial sum / K (full mean if G == 1)
    if constexpr (G > 1) sum_parts(cb_parts1, cb_mean);       // mean
    cb_wait_front(cb_m, 1);
    center_and_square();
    cb_pop_front(cb_x, KC);
    cb_pop_front(cb_m, 1);
    cb_wait_front(cb_xc, KC);
    ln_prologue::row_mean<LnCbs>(cb_tmp, cb_p2, true);        // partial sum (x - mean)^2 / K (full var if G == 1)
    if constexpr (SIG_W && HAS_W) sigmoid_bf16_gamma();       // overlaps writer all-gather of cb_parts2
    if constexpr (G > 1) sum_parts(cb_parts2, cb_var);        // biased variance
#if defined(LN_FAST) && LN_FAST
    cb_wait_front(cb_eps, 1);
#endif
    ln_prologue::rstd<LnCbs>();
#if defined(LN_FAST) && LN_FAST
    if constexpr (HAS_W && HAS_B && FULL) {
        constexpr uint32_t cb_w = SIG_W ? cb_sig : cb_gamma;
        cb_wait_front(cb_w, KC);
        cb_wait_front(cb_beta, KC);
        pack_reconfig_data_format(cb_out);
        cb_reserve_back(cb_out, KC);
        for (uint32_t i0 = 0; i0 < KC; i0 += 4) {
            const uint32_t n = KC - i0 < 4 ? KC - i0 : 4;
            reconfig_data_format(cb_xc, cb_rstd);
            mul_bcast_cols_init_short(cb_xc, cb_rstd);
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) mul_tiles_bcast_cols(cb_xc, cb_rstd, i0 + j, 0, j);
            reconfig_data_format_srcb(cb_w);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_w);
            for (uint32_t j = 0; j < n; ++j)
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_w, i0 + j, j);
            reconfig_data_format_srcb(cb_beta);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_beta);
            for (uint32_t j = 0; j < n; ++j) {
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_beta, i0 + j, j);
                round_bf16_rne_tile(j);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_out, n);
            tile_regs_release();
        }
        cb_push_back(cb_out, KC);
        cb_pop_front(cb_xc, KC);
        cb_pop_front(cb_rstd, 1);
        if constexpr (SIG_W) cb_pop_front(cb_sig, KC);
        return;
    }
#endif
    ln_prologue::stage<LnCbs, ln_prologue::MUL_COL, 4>(cb_xc, cb_rstd, cb_tmp);
    cb_pop_front(cb_xc, KC);
    cb_pop_front(cb_rstd, 1);
    if constexpr (HAS_W) {
        constexpr uint32_t cb_w = SIG_W ? cb_sig : cb_gamma;
        cb_wait_front(cb_w, KC);   // read after x: the statistics do not wait for it
        cb_wait_front(cb_tmp, KC);
        ln_prologue::stage<LnCbs, FULL ? ln_prologue::MUL : ln_prologue::MUL_ROW, 4>(cb_tmp, cb_w, cb_xc);
        cb_pop_front(cb_tmp, KC);
        if constexpr (SIG_W) cb_pop_front(cb_sig, KC);
        finish(cb_xc);
    } else {
        finish(cb_tmp);
    }
}
