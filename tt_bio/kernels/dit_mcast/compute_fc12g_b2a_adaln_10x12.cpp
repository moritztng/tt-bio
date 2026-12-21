// SPDX-License-Identifier: Apache-2.0
// TRISC: Zero-RTA 10x12 (120-core) fused AdaLN + fc12g -> b_to_a compute kernel.
// Splices 12-core distributed 2-pass LayerNorm (reusing cb_resid as input `a`) directly
// in front of the proven fc12g_b2a_10x12 Stage 1 + Stage 2 body.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reduce.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#ifdef TRISC_PACK
#include "llk_math_eltwise_unary_sfpu_silu.h"
#endif
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#include "../common/ln_prologue.hpp"
#ifdef MM_GRES_SIG
#ifndef MM_GRES_SIG_BF16
#include "../dit_ew_f32/dit_ew_sfpu.hpp"
#endif
#endif

void kernel_main() {
    constexpr uint32_t KB1 = get_compile_time_arg_val(0); // 8
    constexpr uint32_t NB1 = get_compile_time_arg_val(1); // 3
    constexpr uint32_t MY_PAIRS = get_compile_time_arg_val(2);
    if constexpr (MY_PAIRS == 0) return;

    constexpr uint32_t cb_a        = tt::CBIndex::c_0;  // 48t bf16
    constexpr uint32_t cb_w1       = tt::CBIndex::c_1;  // 192t bfp8_b
    constexpr uint32_t cb_gate1    = tt::CBIndex::c_2;  // 8t bf16
    constexpr uint32_t cb_b_local  = tt::CBIndex::c_3;  // 8t bf16
    constexpr uint32_t cb_b_mcast  = tt::CBIndex::c_4;  // 96t bf16
    constexpr uint32_t cb_w2       = tt::CBIndex::c_5;  // 96t bfp8_b
    constexpr uint32_t cb_gate2    = tt::CBIndex::c_6;  // 4t bf16
    constexpr uint32_t cb_resid    = tt::CBIndex::c_7;  // 4t bf16 (input a, reused as resid!)
    constexpr uint32_t cb_out      = tt::CBIndex::c_8;  // 4t bf16
    constexpr uint32_t cb_f32      = tt::CBIndex::c_9;  // 4t fp32
    constexpr uint32_t cb_sig2     = tt::CBIndex::c_11; // 4t bf16
    constexpr uint32_t cb_sc       = tt::CBIndex::c_12; // 4t bf16
    constexpr uint32_t cb_sb       = tt::CBIndex::c_13; // 4t bf16
    constexpr uint32_t cb_scaler   = tt::CBIndex::c_14; // 1t bf16
    constexpr uint32_t cb_eps      = tt::CBIndex::c_15; // 1t fp32
    constexpr uint32_t cb_ln_p     = tt::CBIndex::c_16; // 2t fp32
    constexpr uint32_t cb_ln_parts = tt::CBIndex::c_17; // 24t fp32
    constexpr uint32_t cb_ln_stats = tt::CBIndex::c_18; // 2t fp32
    constexpr uint32_t cb_ln_xc    = tt::CBIndex::c_19; // 4t fp32
    constexpr uint32_t cb_at_loc   = tt::CBIndex::c_20; // 4t bf16

#ifndef FC12G_M_CHUNKS
#define FC12G_M_CHUNKS 2
#endif
#ifdef FC12G_TWO_PROD
constexpr uint32_t FC12G_NPRODS = 2;
#else
constexpr uint32_t FC12G_NPRODS = 3;
#endif
constexpr uint32_t FC12G_SC_TILES = FC12G_NPRODS * 48;
constexpr uint32_t FC12G_W1_TILES = 2 * FC12G_SC_TILES;
    mm_block_init(cb_a, cb_w1, cb_gate1, false, 2, 2, KB1);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    auto sum_parts_2rows = [&]() {
        cb_wait_front(cb_ln_parts, 24);
        cb_reserve_back(cb_ln_stats, 2);
        reconfig_data_format(cb_ln_parts, cb_ln_parts);
        pack_reconfig_data_format(cb_ln_stats);
        tile_regs_acquire();
        for (uint32_t r = 0; r < 2; ++r) {
            const uint32_t base = r * 12;
            add_tiles_init(cb_ln_parts, cb_ln_parts, false);
            add_tiles(cb_ln_parts, cb_ln_parts, base + 0, base + 1, r);
            add_tiles_init(cb_ln_parts, cb_ln_parts, true);
            for (uint32_t k = 2; k < 12; k += 2) {
                add_tiles(cb_ln_parts, cb_ln_parts, base + k, base + k + 1, r);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ln_stats);
        pack_tile(1, cb_ln_stats);
        tile_regs_release();
        cb_push_back(cb_ln_stats, 2);
        cb_pop_front(cb_ln_parts, 24);
    };

    for (uint32_t mc = 0; mc < MY_PAIRS; ++mc) {
        // ================= STAGE 0: 12-core distributed AdaLN =================
        cb_wait_front(cb_resid, 4);
        cb_wait_front(cb_sc, 4);
        cb_wait_front(cb_sb, 4);

        // Pass 1: partial row sums (x * 1/768) for row0 (tiles 0,1) and row1 (tiles 2,3).
        cb_reserve_back(cb_ln_p, 2);
        reconfig_data_format(cb_resid, cb_scaler);
        pack_reconfig_data_format(cb_ln_p);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_resid, cb_scaler, cb_ln_p);
        tile_regs_acquire();
        reduce_tile(cb_resid, cb_scaler, 0, 0, 0);
        reduce_tile(cb_resid, cb_scaler, 1, 0, 0);
        reduce_tile(cb_resid, cb_scaler, 2, 0, 1);
        reduce_tile(cb_resid, cb_scaler, 3, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ln_p);
        pack_tile(1, cb_ln_p);
        tile_regs_release();
        reduce_uninit();
        cb_push_back(cb_ln_p, 2);

        sum_parts_2rows();

        // Center (xc = a - mean) and square (tmp = xc^2 in cb_f32[4]). Keep cb_resid!
        cb_wait_front(cb_ln_stats, 2);
        cb_reserve_back(cb_ln_xc, 4);
        cb_reserve_back(cb_f32, 4);
        reconfig_data_format(cb_resid, cb_ln_stats);
        pack_reconfig_data_format(cb_ln_xc);
        for (uint32_t r = 0; r < 2; ++r) {
            const uint32_t t0 = r * 2;
            tile_regs_acquire();
            sub_bcast_cols_init_short(cb_resid, cb_ln_stats);
            sub_tiles_bcast_cols(cb_resid, cb_ln_stats, t0 + 0, r, 0);
            sub_tiles_bcast_cols(cb_resid, cb_ln_stats, t0 + 1, r, 1);
            sub_tiles_bcast_cols(cb_resid, cb_ln_stats, t0 + 0, r, 2);
            sub_tiles_bcast_cols(cb_resid, cb_ln_stats, t0 + 1, r, 3);
            square_tile_init();
            square_tile(2);
            square_tile(3);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_ln_xc);
            pack_tile(1, cb_ln_xc);
            pack_tile(2, cb_f32);
            pack_tile(3, cb_f32);
            tile_regs_release();
        }
        cb_push_back(cb_ln_xc, 4);
        cb_push_back(cb_f32, 4);
        cb_pop_front(cb_ln_stats, 2);

        // Pass 2: partial variance sums (xc^2 * 1/768).
        cb_wait_front(cb_f32, 4);
        cb_reserve_back(cb_ln_p, 2);
        reconfig_data_format(cb_f32, cb_scaler);
        pack_reconfig_data_format(cb_ln_p);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_f32, cb_scaler, cb_ln_p);
        tile_regs_acquire();
        reduce_tile(cb_f32, cb_scaler, 0, 0, 0);
        reduce_tile(cb_f32, cb_scaler, 1, 0, 0);
        reduce_tile(cb_f32, cb_scaler, 2, 0, 1);
        reduce_tile(cb_f32, cb_scaler, 3, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ln_p);
        pack_tile(1, cb_ln_p);
        tile_regs_release();
        reduce_uninit();
        cb_push_back(cb_ln_p, 2);
        cb_pop_front(cb_f32, 4);

        // Overlap sigmoid(sc) into cb_sig2[4] with Pass 2 partial-sum ring!
        cb_reserve_back(cb_sig2, 4);
        reconfig_data_format_srca(cb_sc);
        pack_reconfig_data_format(cb_sig2);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_sc);
        for (uint32_t j = 0; j < 4; ++j) copy_tile(cb_sc, j, j);
#ifdef ADALN_SIG_POLY
        sigmoid_poly_init();
        for (uint32_t j = 0; j < 4; ++j) sigmoid_poly_tile_noinit<1>(j);
#else
        MATH((llk_math_eltwise_unary_sfpu_sigmoid_init<false>()));
        for (uint32_t j = 0; j < 4; ++j)
            MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(j, VectorMode::RC)));
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile_block(0, cb_sig2, 4);
        tile_regs_release();
        cb_push_back(cb_sig2, 4);
        cb_pop_front(cb_sc, 4);

        sum_parts_2rows();

        // rstd = rsqrt(var + eps) -> cb_f32[2].
        cb_wait_front(cb_ln_stats, 2);
        cb_reserve_back(cb_f32, 2);
        reconfig_data_format(cb_ln_stats, cb_eps);
        pack_reconfig_data_format(cb_f32);
        add_tiles_init(cb_ln_stats, cb_eps);
        tile_regs_acquire();
        add_tiles(cb_ln_stats, cb_eps, 0, 0, 0);
        add_tiles(cb_ln_stats, cb_eps, 1, 0, 1);
        rsqrt_tile_init();
        rsqrt_tile(0);
        rsqrt_tile(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_f32);
        pack_tile(1, cb_f32);
        tile_regs_release();
        cb_push_back(cb_f32, 2);
        cb_pop_front(cb_ln_stats, 2);

        // Affine: round_bf16_rne(xc * rstd * sig(sc) + sb) -> cb_at_loc[4].
        cb_wait_front(cb_ln_xc, 4);
        cb_wait_front(cb_f32, 2);
        cb_wait_front(cb_sig2, 4);
        cb_reserve_back(cb_at_loc, 4);
        pack_reconfig_data_format(cb_at_loc);
        tile_regs_acquire();
        reconfig_data_format(cb_ln_xc, cb_f32);
        mul_bcast_cols_init_short(cb_ln_xc, cb_f32);
        mul_tiles_bcast_cols(cb_ln_xc, cb_f32, 0, 0, 0);
        mul_tiles_bcast_cols(cb_ln_xc, cb_f32, 1, 0, 1);
        mul_tiles_bcast_cols(cb_ln_xc, cb_f32, 2, 1, 2);
        mul_tiles_bcast_cols(cb_ln_xc, cb_f32, 3, 1, 3);
        reconfig_data_format_srcb(cb_sig2);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sig2);
        for (uint32_t j = 0; j < 4; ++j)
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sig2, j, j);
        reconfig_data_format_srcb(cb_sb);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sb);
        for (uint32_t j = 0; j < 4; ++j) {
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sb, j, j);
            round_bf16_rne_tile(j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile_block(0, cb_at_loc, 4);
        tile_regs_release();
        cb_push_back(cb_at_loc, 4);
        cb_pop_front(cb_ln_xc, 4);
        cb_pop_front(cb_f32, 2);
        cb_pop_front(cb_sig2, 4);
        cb_pop_front(cb_sb, 4);

    // Reconfig unpack/pack/math for Stage 1 matmul after Stage 0 AdaLN.
    reconfig_data_format(cb_w1, cb_a);
    pack_reconfig_data_format(cb_gate1);
    mm_block_init_short(cb_a, cb_w1, false, 2, 2, KB1);
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));
    // ================= STAGE 1: fc12g (2 sub-cols x 3 products) =================
    for (uint32_t sc = 0; sc < 2; ++sc) {
        // --- p = 0: w_gt (2x2 subblock, PACK-thread silu_f32 -> cb_gate1[4]) ---
        if (sc > 0) {
#ifdef FC12G_MUL_FPU
            reconfig_data_format(cb_w1, cb_a);
            mm_block_init_short(cb_a, cb_w1, false, 2, 2, KB1);
#else
            mm_block_init_short_with_dt(cb_a, cb_w1, cb_gate1, false, 2, 2, KB1);
#endif
#if FC12G_M_CHUNKS > 1
            if (mc == 0) cb_wait_front(cb_w1, FC12G_SC_TILES + 48);
#else
            cb_wait_front(cb_w1, 48);
#endif
        }
#ifdef FC12G_EXACT_PARTIALS
        PACK((pack_reconfig_data_format(cb_f32)));
        for (uint32_t kb = 0; kb < NB1; ++kb) {
            if (sc == 0) {
                cb_wait_front(cb_a, (kb + 1) * 16);
#if FC12G_M_CHUNKS > 1
                if (mc == 0) cb_wait_front(cb_w1, (kb + 1) * 16);
#else
                cb_wait_front(cb_w1, (kb + 1) * 16);
#endif
            }
            tile_regs_acquire();
            if (kb > 0) {
                copy_tile_to_dst_init_short_with_dt(cb_w1, cb_f32);
                cb_wait_front(cb_f32, 4);
                copy_block_matmul_partials(cb_f32, 0, 0, 4);
                cb_pop_front(cb_f32, 4);
                mm_block_init_short_with_dt(cb_a, cb_w1, cb_f32, false, 2, 2, KB1);
            }
            const uint32_t a_off = kb * 16;
#if FC12G_M_CHUNKS > 1
            const uint32_t w_off = sc * FC12G_SC_TILES + kb * 16;
#else
            const uint32_t w_off = kb * 16;
#endif
            for (uint32_t k = 0; k < KB1; ++k) {
                matmul_block(cb_a, cb_w1, a_off + k, w_off + k * 2, 0, false, 2, 2, KB1);
            }
            tile_regs_commit();
            if (kb + 1 < NB1) {
                cb_reserve_back(cb_f32, 4);
                tile_regs_wait();
                pack_tile_block(0, cb_f32, 4);
                tile_regs_release();
                cb_push_back(cb_f32, 4);
            } else {
                PACK((pack_reconfig_data_format(cb_gate1)));
                cb_reserve_back(cb_gate1, 4);
                PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK),
                                 p_stall::STALL_ON_ZERO));
                PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                for (uint32_t i = 0; i < 4; ++i) {
                    PACK((llk_math_eltwise_unary_sfpu_silu<true, DST_ACCUM_MODE>(i)));
                }
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                pack_tile_block(0, cb_gate1, 4);
                tile_regs_release();
                cb_push_back(cb_gate1, 4);
            }
        }
#else
        tile_regs_acquire();
        for (uint32_t kb = 0; kb < NB1; ++kb) {
            if (sc == 0) {
                cb_wait_front(cb_a, (kb + 1) * 16);
#if FC12G_M_CHUNKS > 1
                if (mc == 0) cb_wait_front(cb_w1, (kb + 1) * 16);
#else
                cb_wait_front(cb_w1, (kb + 1) * 16);
#endif
            }
            const uint32_t a_off = kb * 16;
#if FC12G_M_CHUNKS > 1
            const uint32_t w_off = sc * FC12G_SC_TILES + kb * 16;
#else
            const uint32_t w_off = kb * 16;
#endif
            for (uint32_t k = 0; k < KB1; ++k) {
                matmul_block(cb_a, cb_w1, a_off + k, w_off + k * 2, 0, false, 2, 2, KB1);
            }
        }
        tile_regs_commit();
        cb_reserve_back(cb_gate1, 4);
        PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK),
                         p_stall::STALL_ON_ZERO));
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
        for (uint32_t i = 0; i < 4; ++i) {
            PACK((llk_math_eltwise_unary_sfpu_silu<true, DST_ACCUM_MODE>(i)));
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        pack_tile_block(0, cb_gate1, 4);
        tile_regs_release();
        cb_push_back(cb_gate1, 4);
#endif
#if FC12G_M_CHUNKS == 1
        cb_pop_front(cb_w1, 48);
#endif

        // --- p = 1 (w_sw -> cb_gate1) and p = 2 (w_ab -> cb_b_local); under FC12G_TWO_PROD only p = 1 -> cb_b_local ---
#ifdef FC12G_TWO_PROD
        for (uint32_t p = 1; p < 2; ++p) {
            const uint32_t dst_cb = cb_b_local;
#else
        for (uint32_t p = 1; p < 3; ++p) {
            const uint32_t dst_cb = (p == 1) ? cb_gate1 : cb_b_local;
#endif
#if FC12G_M_CHUNKS > 1
            if (mc == 0) cb_wait_front(cb_w1, (sc * FC12G_NPRODS + p + 1) * 48);
#else
            cb_wait_front(cb_w1, 48);
#endif
#ifdef FC12G_MUL_FPU
            reconfig_data_format(cb_w1, cb_a);
            mm_block_init_short(cb_a, cb_w1, false, 2, 2, KB1);
            tile_regs_acquire();
            for (uint32_t kb = 0; kb < NB1; ++kb) {
                const uint32_t a_off = kb * 16;
#if FC12G_M_CHUNKS > 1
                const uint32_t w_off = (sc * FC12G_NPRODS + p) * 48 + kb * 16;
#else
                const uint32_t w_off = kb * 16;
#endif
                for (uint32_t k = 0; k < KB1; ++k) {
                    matmul_block(cb_a, cb_w1, a_off + k, w_off + k * 2, 0, false, 2, 2, KB1);
                }
            }
            cb_wait_front(cb_gate1, 4);
            reconfig_data_format(cb_f32, cb_gate1);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gate1);
            for (uint32_t i = 0; i < 4; ++i) {
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gate1, i, i);
            }
            cb_pop_front(cb_gate1, 4);
            tile_regs_commit();
            cb_reserve_back(dst_cb, 4);
            tile_regs_wait();
            pack_tile_block(0, dst_cb, 4);
            tile_regs_release();
            cb_push_back(dst_cb, 4);
#else
            for (uint32_t h = 0; h < 2; ++h) {
                mm_block_init_short_with_dt(cb_a, cb_w1, (p == 1 && h == 0) ? cb_w1 : cb_gate1, false, 2, 1, KB1);
#ifdef FC12G_EXACT_PARTIALS
                PACK((pack_reconfig_data_format(cb_f32)));
                for (uint32_t kb = 0; kb < NB1; ++kb) {
                    tile_regs_acquire();
                    if (kb > 0) {
                        copy_tile_to_dst_init_short_with_dt(cb_w1, cb_f32);
                        cb_wait_front(cb_f32, 2);
                        copy_block_matmul_partials(cb_f32, 0, 0, 2);
                        cb_pop_front(cb_f32, 2);
                        mm_block_init_short_with_dt(cb_a, cb_w1, cb_f32, false, 2, 1, KB1);
                    }
                    const uint32_t a_off = kb * 16 + h * 8;
#if FC12G_M_CHUNKS > 1
                    const uint32_t w_off = (sc * FC12G_NPRODS + p) * 48 + kb * 16;
#else
                    const uint32_t w_off = kb * 16;
#endif
                    for (uint32_t k = 0; k < KB1; ++k) {
                        matmul_block(cb_a, cb_w1, a_off + k, w_off + k * 2, 0, false, 2, 1, KB1);
                    }
                    if (kb + 1 < NB1) {
                        tile_regs_commit();
                        cb_reserve_back(cb_f32, 2);
                        tile_regs_wait();
                        pack_tile_block(0, cb_f32, 2);
                        tile_regs_release();
                        cb_push_back(cb_f32, 2);
                    } else {
                        cb_wait_front(cb_gate1, 2);
                        copy_tile_to_dst_init_short_with_dt(cb_w1, cb_gate1);
                        copy_tile(cb_gate1, 0, 2);
                        copy_tile(cb_gate1, 1, 3);
                        mul_binary_tile_init();
                        mul_binary_tile(0, 2, 0);
                        mul_binary_tile(1, 3, 1);
                        cb_pop_front(cb_gate1, 2);
                        tile_regs_commit();
                        PACK((pack_reconfig_data_format(dst_cb)));
                        cb_reserve_back(dst_cb, 2);
                        tile_regs_wait();
                        pack_tile_block(0, dst_cb, 2);
                        tile_regs_release();
                        cb_push_back(dst_cb, 2);
                    }
                }
#else
                tile_regs_acquire();
                for (uint32_t kb = 0; kb < NB1; ++kb) {
                    const uint32_t a_off = kb * 16 + h * 8;
#if FC12G_M_CHUNKS > 1
                    const uint32_t w_off = (sc * FC12G_NPRODS + p) * 48 + kb * 16;
#else
                    const uint32_t w_off = kb * 16;
#endif
                    for (uint32_t k = 0; k < KB1; ++k) {
                        matmul_block(cb_a, cb_w1, a_off + k, w_off + k * 2, 0, false, 2, 1, KB1);
                    }
                }
                cb_wait_front(cb_gate1, 2);
                copy_tile_to_dst_init_short_with_dt(cb_w1, cb_gate1);
                copy_tile(cb_gate1, 0, 2);
                copy_tile(cb_gate1, 1, 3);
                mul_binary_tile_init();
                mul_binary_tile(0, 2, 0);
                mul_binary_tile(1, 3, 1);
                cb_pop_front(cb_gate1, 2);
                tile_regs_commit();
                cb_reserve_back(dst_cb, 2);
                tile_regs_wait();
                pack_tile_block(0, dst_cb, 2);
                tile_regs_release();
                cb_push_back(dst_cb, 2);
#endif
            }
#endif
#if FC12G_M_CHUNKS == 1
            cb_pop_front(cb_w1, 48);
#endif
        }
    }
    cb_pop_front(cb_a, 48);

#ifdef MM_GRES_SIG
    // Pre-compute exact fp32-DST sigmoid of gate2 -> cb_sig2 while Stage 2B ring completes!
    cb_wait_front(cb_gate2, 4);
    cb_reserve_back(cb_sig2, 4);
    reconfig_data_format_srca(cb_gate2);
    pack_reconfig_data_format(cb_sig2);
    copy_tile_to_dst_init_short(cb_gate2);
#ifdef MM_GRES_SIG_BF16
    MATH((llk_math_eltwise_unary_sfpu_sigmoid_init<false>()));
#else
    MATH((ckernel::sfpu::_dit_ew_sfpu_init_()));
#endif
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; ++i) copy_tile(cb_gate2, i, i);
#ifdef MM_GRES_SIG_BF16
    for (uint32_t i = 0; i < 4; ++i)
        MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(i, VectorMode::RC)));
#else
    for (uint32_t i = 0; i < 4; ++i) dit_ew_f32_tile<0, 0, 2>(i);
#endif
    tile_regs_commit();
    tile_regs_wait();
    pack_tile_block(0, cb_sig2, 4);
    tile_regs_release();
    cb_pop_front(cb_gate2, 4);
    cb_push_back(cb_sig2, 4);
    pack_reconfig_data_format(cb_out);
#endif

    // ================= STAGE 2: b_to_a (12 steps x 4 K-tiles) =================
#ifdef MM_GRES_SIG
    constexpr uint32_t g2_cb = cb_sig2;
#else
    constexpr uint32_t g2_cb = cb_gate2;
#endif
#ifdef FC12G_EXACT_PARTIALS
    reconfig_data_format(cb_w2, cb_b_mcast);
    pack_reconfig_data_format(cb_f32);
    mm_block_init_short(cb_b_mcast, cb_w2, false, 2, 2, 2);
    cb_reserve_back(cb_f32, 4);
    for (uint32_t half = 0; half < 2; ++half) {
#if FC12G_M_CHUNKS > 1
        if (mc == 0) cb_wait_front(cb_w2, (half + 1) * 48);
        const uint32_t w2_base = half * 48;
#else
        cb_wait_front(cb_w2, 48);
        const uint32_t w2_base = 0;
#endif
        for (uint32_t step = 0; step < 6; ++step) {
            cb_wait_front(cb_b_mcast, 8);
            const uint32_t w_off = w2_base + step * 8;
            tile_regs_acquire();
            matmul_block(cb_b_mcast, cb_w2, 0, w_off + 0, 0, false, 2, 2, 2);
            matmul_block(cb_b_mcast, cb_w2, 1, w_off + 2, 0, false, 2, 2, 2);
            matmul_block(cb_b_mcast, cb_w2, 4, w_off + 4, 0, false, 2, 2, 2);
            matmul_block(cb_b_mcast, cb_w2, 5, w_off + 6, 0, false, 2, 2, 2);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 4; ++i) {
                pack_tile<true>(i, cb_f32, i);
            }
            tile_regs_release();
            cb_pop_front(cb_b_mcast, 8);
            if (half == 0 && step == 0) {
                PACK((llk_pack_reconfig_l1_acc(1)));
            }
        }
#if FC12G_M_CHUNKS == 1
        cb_pop_front(cb_w2, 48);
#endif
    }
    cb_push_back(cb_f32, 4);
    PACK((llk_pack_reconfig_l1_acc(0)));

    cb_wait_front(cb_f32, 4);
    cb_wait_front(g2_cb, 4);
    pack_reconfig_data_format(cb_out);
    reconfig_data_format(cb_f32, g2_cb);
    mul_tiles_init(cb_f32, g2_cb);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; ++i) {
        mul_tiles(cb_f32, g2_cb, i, i, i);
    }
    cb_pop_front(cb_f32, 4);
    cb_pop_front(g2_cb, 4);
#else
    reconfig_data_format(cb_w2, cb_b_mcast);
    mm_block_init_short(cb_b_mcast, cb_w2, false, 2, 2, 2);
    tile_regs_acquire();
    for (uint32_t half = 0; half < 2; ++half) {
#if FC12G_M_CHUNKS > 1
        if (mc == 0) cb_wait_front(cb_w2, (half + 1) * 48);
        const uint32_t w2_base = half * 48;
#else
        cb_wait_front(cb_w2, 48);
        const uint32_t w2_base = 0;
#endif
        for (uint32_t step = 0; step < 6; ++step) {
            cb_wait_front(cb_b_mcast, 8);
            const uint32_t w_off = w2_base + step * 8;
            matmul_block(cb_b_mcast, cb_w2, 0, w_off + 0, 0, false, 2, 2, 2);
            matmul_block(cb_b_mcast, cb_w2, 1, w_off + 2, 0, false, 2, 2, 2);
            matmul_block(cb_b_mcast, cb_w2, 4, w_off + 4, 0, false, 2, 2, 2);
            matmul_block(cb_b_mcast, cb_w2, 5, w_off + 6, 0, false, 2, 2, 2);
            cb_pop_front(cb_b_mcast, 8);
        }
#if FC12G_M_CHUNKS == 1
        cb_pop_front(cb_w2, 48);
#endif
    }
    cb_wait_front(g2_cb, 4);
    reconfig_data_format(cb_f32, g2_cb);
    binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(g2_cb);
    for (uint32_t i = 0; i < 4; ++i) {
        binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(g2_cb, i, i);
    }
    cb_pop_front(g2_cb, 4);
#endif

    cb_wait_front(cb_resid, 4);
    binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid);
    reconfig_data_format_srcb(cb_resid);
    for (uint32_t i = 0; i < 4; ++i) {
        binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid, i, i);
    }
    cb_pop_front(cb_resid, 4);

    tile_regs_commit();
    cb_reserve_back(cb_out, 4);
    tile_regs_wait();
    pack_tile_block(0, cb_out, 4);
    tile_regs_release();
    cb_push_back(cb_out, 4);
    }
    cb_pop_front(cb_w1, FC12G_W1_TILES);
    cb_pop_front(cb_w2, 96);
    cb_pop_front(cb_scaler, 1);
    cb_pop_front(cb_eps, 1);
}
