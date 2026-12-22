// SPDX-License-Identifier: Apache-2.0
// TRISC: Zero-RTA 8x8 (64-core) Wormhole fused AdaLN + fc12g (2-branch SwiGLU) -> b_to_a compute.
// Stage 0: 8-core distributed 2-pass LN prologue (3 K-tiles/row/core, <=4 fp32 DST tiles/acquire).
// Reuses cb_resid (c_7) as a_loc (kept alive for final out = resid + gate2 * f32).
// Stage 1: 3 sub-cols x 2 branches (KB1=3, NB1=8, FPU ELWMUL, PACK silu_f32 or silu_lut2).
// Stage 2: 8 cores x 6 K-tiles of 2x3 matmul_block over cb_b_mcast[96] + cb_w2[144] + gated residual.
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
#ifdef FC12G_SILU_POLY
#ifndef WS_PACK_SILU
#define WS_PACK_SILU 1
#endif
#ifndef WS_SILU_LUT2
#define WS_SILU_LUT2 1
#endif
#endif
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#include "../common/ln_prologue.hpp"
#ifndef FC12G_SILU_POLY
#ifdef TRISC_PACK
#include "llk_math_eltwise_unary_sfpu_silu.h"
#endif
#endif
#ifdef MM_GRES_SIG
#ifndef MM_GRES_SIG_BF16
#include "../dit_ew_f32/dit_ew_sfpu.hpp"
#endif
#endif

void kernel_main() {
    constexpr uint32_t KB1 = get_compile_time_arg_val(0); // 3
    constexpr uint32_t NB1 = get_compile_time_arg_val(1); // 8

    constexpr uint32_t cb_a        = tt::CBIndex::c_0;  // 48t bf16 (8 x 6t)
    constexpr uint32_t cb_w1       = tt::CBIndex::c_1;  // 96t bfp8_b
    constexpr uint32_t cb_gate1    = tt::CBIndex::c_2;  // 8t bf16
    constexpr uint32_t cb_b_local  = tt::CBIndex::c_3;  // 12t bf16
    constexpr uint32_t cb_b_mcast  = tt::CBIndex::c_4;  // 96t bf16
    constexpr uint32_t cb_w2       = tt::CBIndex::c_5;  // 144t bfp8_b
    constexpr uint32_t cb_gate2    = tt::CBIndex::c_6;  // 6t bf16
    constexpr uint32_t cb_resid    = tt::CBIndex::c_7;  // 6t bf16 (also a_loc)
    constexpr uint32_t cb_out      = tt::CBIndex::c_8;  // 6t bf16
    constexpr uint32_t cb_f32      = tt::CBIndex::c_9;  // 6t fp32
    constexpr uint32_t cb_sig2     = tt::CBIndex::c_11; // 6t bf16 (shared: sc sigmoid, then gate2 sigmoid)
    constexpr uint32_t cb_sc       = tt::CBIndex::c_12; // 6t bf16
    constexpr uint32_t cb_sb       = tt::CBIndex::c_13; // 6t bf16
    constexpr uint32_t cb_scaler   = tt::CBIndex::c_14; // 1t bf16
    constexpr uint32_t cb_eps      = tt::CBIndex::c_15; // 1t fp32
    constexpr uint32_t cb_ln_p     = tt::CBIndex::c_16; // 2t fp32
    constexpr uint32_t cb_ln_parts = tt::CBIndex::c_17; // 16t fp32
    constexpr uint32_t cb_ln_stats = tt::CBIndex::c_18; // 2t fp32
    constexpr uint32_t cb_ln_xc    = tt::CBIndex::c_19; // 6t fp32
    constexpr uint32_t cb_at_loc   = tt::CBIndex::c_20; // 6t bf16

    mm_block_init(cb_a, cb_w1, cb_gate1, false, 2, 2, KB1);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    auto sum_parts_2rows = [&]() {
        cb_wait_front(cb_ln_parts, 16);
        cb_reserve_back(cb_ln_stats, 2);
        reconfig_data_format(cb_ln_parts, cb_ln_parts);
        pack_reconfig_data_format(cb_ln_stats);
        tile_regs_acquire();
        for (uint32_t r = 0; r < 2; ++r) {
            const uint32_t base = r * 8;
            add_tiles_init(cb_ln_parts, cb_ln_parts, false);
            add_tiles(cb_ln_parts, cb_ln_parts, base + 0, base + 1, r);
            add_tiles_init(cb_ln_parts, cb_ln_parts, true);
            for (uint32_t k = 2; k < 8; k += 2) {
                add_tiles(cb_ln_parts, cb_ln_parts, base + k, base + k + 1, r);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ln_stats);
        pack_tile(1, cb_ln_stats);
        tile_regs_release();
        cb_push_back(cb_ln_stats, 2);
        cb_pop_front(cb_ln_parts, 16);
    };

    // ================= STAGE 0: 8-core distributed AdaLN =================
    cb_wait_front(cb_resid, 6);
    cb_wait_front(cb_sc, 6);
    cb_wait_front(cb_sb, 6);

    cb_reserve_back(cb_ln_p, 2);
    reconfig_data_format(cb_resid, cb_scaler);
    pack_reconfig_data_format(cb_ln_p);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_resid, cb_scaler, cb_ln_p);
    tile_regs_acquire();
    reduce_tile(cb_resid, cb_scaler, 0, 0, 0);
    reduce_tile(cb_resid, cb_scaler, 1, 0, 0);
    reduce_tile(cb_resid, cb_scaler, 2, 0, 0);
    reduce_tile(cb_resid, cb_scaler, 3, 0, 1);
    reduce_tile(cb_resid, cb_scaler, 4, 0, 1);
    reduce_tile(cb_resid, cb_scaler, 5, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_ln_p);
    pack_tile(1, cb_ln_p);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(cb_ln_p, 2);

    sum_parts_2rows();

    cb_wait_front(cb_ln_stats, 2);
    cb_reserve_back(cb_ln_xc, 6);
    cb_reserve_back(cb_f32, 6);
    reconfig_data_format(cb_resid, cb_ln_stats);
    pack_reconfig_data_format(cb_ln_xc);
    for (uint32_t r = 0; r < 2; ++r) {
        const uint32_t t0 = r * 3;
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

        tile_regs_acquire();
        sub_bcast_cols_init_short(cb_resid, cb_ln_stats);
        sub_tiles_bcast_cols(cb_resid, cb_ln_stats, t0 + 2, r, 0);
        sub_tiles_bcast_cols(cb_resid, cb_ln_stats, t0 + 2, r, 1);
        square_tile_init();
        square_tile(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ln_xc);
        pack_tile(1, cb_f32);
        tile_regs_release();
    }
    cb_push_back(cb_ln_xc, 6);
    cb_push_back(cb_f32, 6);
    cb_pop_front(cb_ln_stats, 2);
    // Keep cb_resid alive for the final residual epilogue.

    cb_wait_front(cb_f32, 6);
    cb_reserve_back(cb_ln_p, 2);
    reconfig_data_format(cb_f32, cb_scaler);
    pack_reconfig_data_format(cb_ln_p);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_f32, cb_scaler, cb_ln_p);
    tile_regs_acquire();
    reduce_tile(cb_f32, cb_scaler, 0, 0, 0);
    reduce_tile(cb_f32, cb_scaler, 1, 0, 0);
    reduce_tile(cb_f32, cb_scaler, 2, 0, 0);
    reduce_tile(cb_f32, cb_scaler, 3, 0, 1);
    reduce_tile(cb_f32, cb_scaler, 4, 0, 1);
    reduce_tile(cb_f32, cb_scaler, 5, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_ln_p);
    pack_tile(1, cb_ln_p);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(cb_ln_p, 2);
    cb_pop_front(cb_f32, 6);

    // Overlap sigmoid(sc) with Pass 2 partial-sum ring.
    cb_reserve_back(cb_sig2, 6);
    reconfig_data_format_srca(cb_sc);
    pack_reconfig_data_format(cb_sig2);
    for (uint32_t r = 0; r < 2; ++r) {
        const uint32_t t0 = r * 3;
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_sc);
        for (uint32_t j = 0; j < 3; ++j) copy_tile(cb_sc, t0 + j, j);
#ifdef ADALN_SIG_POLY
        sigmoid_poly_init();
        for (uint32_t j = 0; j < 3; ++j) sigmoid_poly_tile_noinit<1>(j);
#else
        MATH((llk_math_eltwise_unary_sfpu_sigmoid_init<false>()));
        for (uint32_t j = 0; j < 3; ++j)
            MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(j, VectorMode::RC)));
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile_block(0, cb_sig2, 3);
        tile_regs_release();
    }
    cb_push_back(cb_sig2, 6);
    cb_pop_front(cb_sc, 6);

    sum_parts_2rows();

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

    cb_wait_front(cb_ln_xc, 6);
    cb_wait_front(cb_f32, 2);
    cb_wait_front(cb_sig2, 6);
    cb_reserve_back(cb_at_loc, 6);
    pack_reconfig_data_format(cb_at_loc);
    for (uint32_t r = 0; r < 2; ++r) {
        const uint32_t t0 = r * 3;
        tile_regs_acquire();
        reconfig_data_format(cb_ln_xc, cb_f32);
        mul_bcast_cols_init_short(cb_ln_xc, cb_f32);
        for (uint32_t j = 0; j < 3; ++j)
            mul_tiles_bcast_cols(cb_ln_xc, cb_f32, t0 + j, r, j);
        reconfig_data_format_srcb(cb_sig2);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sig2);
        for (uint32_t j = 0; j < 3; ++j)
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sig2, t0 + j, j);
        reconfig_data_format_srcb(cb_sb);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sb);
        for (uint32_t j = 0; j < 3; ++j) {
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sb, t0 + j, j);
            round_bf16_rne_tile(j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile_block(0, cb_at_loc, 3);
        tile_regs_release();
    }
    cb_push_back(cb_at_loc, 6);
    cb_pop_front(cb_ln_xc, 6);
    cb_pop_front(cb_f32, 2);
    cb_pop_front(cb_sig2, 6);
    cb_pop_front(cb_sb, 6);
    cb_pop_front(cb_scaler, 1);
    cb_pop_front(cb_eps, 1);

    // ================= STAGE 1: 3 sub-cols x 2 branches (w_la, w_lb) =================
#ifdef FC12G_SILU_POLY
    silu_lut2_init_pack();
#else
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));
#endif
    reconfig_data_format(cb_w1, cb_a);
    pack_reconfig_data_format(cb_gate1);
    mm_block_init_short(cb_a, cb_w1, false, 2, 2, KB1);
    cb_wait_front(cb_a, 48);

    for (uint32_t sc = 0; sc < 3; ++sc) {
        // Branch 0: w_la -> PACK silu -> cb_gate1[4]
        if (sc > 0) {
            reconfig_data_format(cb_w1, cb_a);
            mm_block_init_short(cb_a, cb_w1, false, 2, 2, KB1);
        }
        cb_wait_front(cb_w1, 48);
        tile_regs_acquire();
        for (uint32_t kb = 0; kb < NB1; ++kb) {
            const uint32_t a_off = kb * 6;
            const uint32_t w_off = kb * 6;
            for (uint32_t k = 0; k < KB1; ++k) {
                matmul_block(cb_a, cb_w1, a_off + k, w_off + k * 2, 0, false, 2, 2, KB1);
            }
        }
        tile_regs_commit();
        cb_reserve_back(cb_gate1, 4);
        PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK),
                         p_stall::STALL_ON_ZERO));
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
#ifdef FC12G_SILU_POLY
        for (uint32_t i = 0; i < 4; ++i) silu_lut2_tile_pack_nostall(i);
#else
        for (uint32_t i = 0; i < 4; ++i) PACK((llk_math_eltwise_unary_sfpu_silu<true, DST_ACCUM_MODE>(i)));
#endif
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        pack_tile_block(0, cb_gate1, 4);
        tile_regs_release();
        cb_push_back(cb_gate1, 4);
        cb_pop_front(cb_w1, 48);

        // Branch 1: w_lb * cb_gate1 -> cb_b_local[4]
        cb_wait_front(cb_w1, 48);
        reconfig_data_format(cb_w1, cb_a);
        mm_block_init_short(cb_a, cb_w1, false, 2, 2, KB1);
        tile_regs_acquire();
        for (uint32_t kb = 0; kb < NB1; ++kb) {
            const uint32_t a_off = kb * 6;
            const uint32_t w_off = kb * 6;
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
        cb_reserve_back(cb_b_local, 4);
        tile_regs_wait();
        pack_tile_block(0, cb_b_local, 4);
        tile_regs_release();
        cb_push_back(cb_b_local, 4);
        cb_pop_front(cb_w1, 48);
    }
    cb_pop_front(cb_a, 48);

#ifdef MM_GRES_SIG
    cb_wait_front(cb_gate2, 6);
    reconfig_data_format_srca(cb_gate2);
    pack_reconfig_data_format(cb_sig2);
    copy_tile_to_dst_init_short(cb_gate2);
#ifdef MM_GRES_SIG_BF16
#ifdef MM_GRES_SIG_POLY
    sigmoid_poly_init<2>();
#else
    MATH((llk_math_eltwise_unary_sfpu_sigmoid_init<false>()));
#endif
#else
    MATH((ckernel::sfpu::_dit_ew_sfpu_init_()));
#endif
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t base = h * 3;
        cb_reserve_back(cb_sig2, 3);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 3; ++i) copy_tile(cb_gate2, base + i, i);
#ifdef MM_GRES_SIG_BF16
#ifdef MM_GRES_SIG_POLY
        sigmoid_poly_init<2>();
        for (uint32_t i = 0; i < 3; ++i) sigmoid_poly_tile_noinit<2>(i);
#else
        for (uint32_t i = 0; i < 3; ++i)
            MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(i, VectorMode::RC)));
#endif
#else
        for (uint32_t i = 0; i < 3; ++i) dit_ew_f32_tile<0, 0, 2>(i);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile_block(0, cb_sig2, 3);
        tile_regs_release();
        cb_push_back(cb_sig2, 3);
    }
    cb_pop_front(cb_gate2, 6);
#endif

    // ================= STAGE 2: b_to_a (8 steps x 6 K-tiles -> 2x3 via two 1x3 rows) =================
#ifdef MM_GRES_SIG
    constexpr uint32_t g2_cb = cb_sig2;
#else
    constexpr uint32_t g2_cb = cb_gate2;
#endif
    reconfig_data_format(cb_w2, cb_b_mcast);
    pack_reconfig_data_format(cb_f32);
    mm_block_init_short(cb_b_mcast, cb_w2, false, 3, 1, 1);
    cb_reserve_back(cb_f32, 6);
    for (uint32_t half = 0; half < 2; ++half) {
        cb_wait_front(cb_w2, 72);
        for (uint32_t step = 0; step < 4; ++step) {
            cb_wait_front(cb_b_mcast, 12);
            const uint32_t w_off = step * 18;
            tile_regs_acquire();
            matmul_block(cb_b_mcast, cb_w2, 0, w_off + 0,  0, false, 3, 1, 1);
            matmul_block(cb_b_mcast, cb_w2, 1, w_off + 3,  0, false, 3, 1, 1);
            matmul_block(cb_b_mcast, cb_w2, 4, w_off + 6,  0, false, 3, 1, 1);
            matmul_block(cb_b_mcast, cb_w2, 5, w_off + 9,  0, false, 3, 1, 1);
            matmul_block(cb_b_mcast, cb_w2, 8, w_off + 12, 0, false, 3, 1, 1);
            matmul_block(cb_b_mcast, cb_w2, 9, w_off + 15, 0, false, 3, 1, 1);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 3; ++i) pack_tile<true>(i, cb_f32, i);
            tile_regs_release();

            tile_regs_acquire();
            matmul_block(cb_b_mcast, cb_w2, 2,  w_off + 0,  0, false, 3, 1, 1);
            matmul_block(cb_b_mcast, cb_w2, 3,  w_off + 3,  0, false, 3, 1, 1);
            matmul_block(cb_b_mcast, cb_w2, 6,  w_off + 6,  0, false, 3, 1, 1);
            matmul_block(cb_b_mcast, cb_w2, 7,  w_off + 9,  0, false, 3, 1, 1);
            matmul_block(cb_b_mcast, cb_w2, 10, w_off + 12, 0, false, 3, 1, 1);
            matmul_block(cb_b_mcast, cb_w2, 11, w_off + 15, 0, false, 3, 1, 1);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 3; ++i) pack_tile<true>(i, cb_f32, 3 + i);
            tile_regs_release();
            cb_pop_front(cb_b_mcast, 12);
            if (half == 0 && step == 0) {
                PACK((llk_pack_reconfig_l1_acc(1)));
            }
        }
        cb_pop_front(cb_w2, 72);
    }
    cb_push_back(cb_f32, 6);
    PACK((llk_pack_reconfig_l1_acc(0)));

    // Epilogue: out = resid + gate2 * f32 (two batches of 3 tiles)
    cb_wait_front(cb_f32, 6);
    cb_wait_front(g2_cb, 6);
    pack_reconfig_data_format(cb_out);
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t base = h * 3;
        reconfig_data_format(cb_f32, g2_cb);
        mul_tiles_init(cb_f32, g2_cb);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 3; ++i) {
            mul_tiles(cb_f32, g2_cb, base + i, base + i, i);
        }
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid);
        reconfig_data_format_srcb(cb_resid);
        for (uint32_t i = 0; i < 3; ++i) {
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                cb_resid, base + i, i);
        }
        tile_regs_commit();
        cb_reserve_back(cb_out, 3);
        tile_regs_wait();
        pack_tile_block(0, cb_out, 3);
        tile_regs_release();
        cb_push_back(cb_out, 3);
    }
    cb_pop_front(cb_f32, 6);
    cb_pop_front(g2_cb, 6);
    cb_pop_front(cb_resid, 6);
}
