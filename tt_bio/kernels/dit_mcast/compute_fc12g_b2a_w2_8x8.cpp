// SPDX-License-Identifier: Apache-2.0
// TRISC: Zero-RTA 8x8 (64-core) Wormhole fused fc12g (2-branch SwiGLU) -> b_to_a L1-resident compute kernel.
// Stage 1: 3 sub-cols x 2 branches (w_la, w_lb) with cb_a (48t) resident, PACK-thread silu_f32 + fp32 SFPU mul (or FPU).
// Stage 2: 8 cores x 6 K-tiles of 2x3 (two 1x3 rows) matmul_block over 96t cb_b_mcast + 144t cb_w2 + gated residual.
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_api.h"
#ifdef FC12G_SILU_POLY
#ifndef WS_PACK_SILU
#define WS_PACK_SILU 1
#endif
#ifndef WS_SILU_LUT2
#define WS_SILU_LUT2 1
#endif
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#else
#ifdef TRISC_PACK
#include "llk_math_eltwise_unary_sfpu_silu.h"
#endif
#endif
#ifdef MM_GRES_SIG
#ifdef MM_GRES_SIG_BF16
#ifndef FC12G_SILU_POLY
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#endif
#else
#include "../dit_ew_f32/dit_ew_sfpu.hpp"
#endif
#endif

void kernel_main() {
    constexpr uint32_t KB1 = get_compile_time_arg_val(0); // 8
    constexpr uint32_t NB1 = get_compile_time_arg_val(1); // 3

    constexpr uint32_t cb_a       = tt::CBIndex::c_0;  // 48t bf16
    constexpr uint32_t cb_w1      = tt::CBIndex::c_1;  // 96t (mc=1) or 288t (mc>1)
    constexpr uint32_t cb_gate1   = tt::CBIndex::c_2;  // 12t bf16 (4t live)
    constexpr uint32_t cb_b_local = tt::CBIndex::c_3;  // 12t bf16 (3 sub-cols x 4t)
    constexpr uint32_t cb_b_mcast = tt::CBIndex::c_4;  // 96t bf16 (8 cores x 12t)
    constexpr uint32_t cb_w2      = tt::CBIndex::c_5;  // 144t (2 x 72t)
    constexpr uint32_t cb_gate2   = tt::CBIndex::c_6;  // 6t bf16
    constexpr uint32_t cb_resid   = tt::CBIndex::c_7;  // 6t bf16
    constexpr uint32_t cb_out     = tt::CBIndex::c_8;  // 6t bf16
    constexpr uint32_t cb_f32     = tt::CBIndex::c_9;  // 6t fp32
    constexpr uint32_t cb_sig2    = tt::CBIndex::c_11; // 6t bf16 (MM_GRES_SIG)

#ifndef FC12G_M_CHUNKS
#define FC12G_M_CHUNKS 1
#endif
    mm_block_init(cb_a, cb_w1, cb_gate1, false, 2, 2, KB1);
#ifdef FC12G_SILU_POLY
    silu_lut2_init_pack();
#else
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));
#endif

    for (uint32_t mc = 0; mc < FC12G_M_CHUNKS; ++mc) {
        if (mc > 0) {
            reconfig_data_format(cb_w1, cb_a);
            pack_reconfig_data_format(cb_gate1);
            mm_block_init_short(cb_a, cb_w1, false, 2, 2, KB1);
#ifdef MM_GRES_SIG
#ifdef FC12G_SILU_POLY
            silu_lut2_init_pack();
#else
            PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));
#endif
#endif
        }

        // ================= STAGE 1: 3 sub-cols x 2 branches (w_la, w_lb) =================
        for (uint32_t sc = 0; sc < 3; ++sc) {
            // --- Branch 0: w_la -> PACK silu_f32 -> cb_gate1[4] ---
            if (sc > 0) {
#ifdef FC12G_MUL_FPU
                reconfig_data_format(cb_w1, cb_a);
                mm_block_init_short(cb_a, cb_w1, false, 2, 2, KB1);
#else
                mm_block_init_short_with_dt(cb_a, cb_w1, cb_gate1, false, 2, 2, KB1);
#endif
#if FC12G_M_CHUNKS > 1
                if (mc == 0) cb_wait_front(cb_w1, (sc * 2 + 1) * 48);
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
                const uint32_t w_off = sc * 96 + kb * 16;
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
#ifdef FC12G_SILU_POLY
                    for (uint32_t i = 0; i < 4; ++i) {
                        silu_lut2_tile_pack_nostall(i);
                    }
#else
                    for (uint32_t i = 0; i < 4; ++i) {
                        PACK((llk_math_eltwise_unary_sfpu_silu<true, DST_ACCUM_MODE>(i)));
                    }
#endif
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
                const uint32_t w_off = sc * 96 + kb * 16;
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
#ifdef FC12G_SILU_POLY
            for (uint32_t i = 0; i < 4; ++i) {
                silu_lut2_tile_pack_nostall(i);
            }
#else
            for (uint32_t i = 0; i < 4; ++i) {
                PACK((llk_math_eltwise_unary_sfpu_silu<true, DST_ACCUM_MODE>(i)));
            }
#endif
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            pack_tile_block(0, cb_gate1, 4);
            tile_regs_release();
            cb_push_back(cb_gate1, 4);
#endif
#if FC12G_M_CHUNKS == 1
            cb_pop_front(cb_w1, 48);
#endif

            // --- Branch 1: w_lb * cb_gate1 -> cb_b_local[4] ---
#if FC12G_M_CHUNKS > 1
            if (mc == 0) cb_wait_front(cb_w1, (sc * 2 + 2) * 48);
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
                const uint32_t w_off = (sc * 2 + 1) * 48 + kb * 16;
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
            cb_reserve_back(cb_b_local, 4);
            tile_regs_wait();
            pack_tile_block(0, cb_b_local, 4);
            tile_regs_release();
            cb_push_back(cb_b_local, 4);
#else
            for (uint32_t h = 0; h < 2; ++h) {
                mm_block_init_short_with_dt(cb_a, cb_w1, (h == 0) ? cb_w1 : cb_gate1, false, 2, 1, KB1);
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
                    const uint32_t w_off = (sc * 2 + 1) * 48 + kb * 16;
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
                        PACK((pack_reconfig_data_format(cb_b_local)));
                        cb_reserve_back(cb_b_local, 2);
                        tile_regs_wait();
                        pack_tile_block(0, cb_b_local, 2);
                        tile_regs_release();
                        cb_push_back(cb_b_local, 2);
                    }
                }
#else
                tile_regs_acquire();
                for (uint32_t kb = 0; kb < NB1; ++kb) {
                    const uint32_t a_off = kb * 16 + h * 8;
#if FC12G_M_CHUNKS > 1
                    const uint32_t w_off = (sc * 2 + 1) * 48 + kb * 16;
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
                cb_reserve_back(cb_b_local, 2);
                tile_regs_wait();
                pack_tile_block(0, cb_b_local, 2);
                tile_regs_release();
                cb_push_back(cb_b_local, 2);
#endif
            }
#endif
#if FC12G_M_CHUNKS == 1
            cb_pop_front(cb_w1, 48);
#endif
        }
        cb_pop_front(cb_a, 48);

#ifdef MM_GRES_SIG
        // Precompute sigmoid of gate2 -> cb_sig2 while Stage 2C ring finishes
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
            for (uint32_t i = 0; i < 3; ++i)
                sigmoid_poly_tile_noinit<2>(i);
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
#if FC12G_M_CHUNKS > 1
            if (mc == 0) cb_wait_front(cb_w2, (half + 1) * 72);
            const uint32_t w2_base = half * 72;
#else
            cb_wait_front(cb_w2, 72);
            const uint32_t w2_base = 0;
#endif
            for (uint32_t step = 0; step < 4; ++step) {
                cb_wait_front(cb_b_mcast, 12);
                const uint32_t w_off = w2_base + step * 18;
                // Row 0: b_mcast tiles {0, 1, 4, 5, 8, 9}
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
                // Row 1: b_mcast tiles {2, 3, 6, 7, 10, 11}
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
#if FC12G_M_CHUNKS == 1
            cb_pop_front(cb_w2, 72);
#endif
        }
        cb_push_back(cb_f32, 6);
        PACK((llk_pack_reconfig_l1_acc(0)));

        // Epilogue: out = resid + gate2 * f32 (two batches of 3 tiles)
        cb_wait_front(cb_f32, 6);
        cb_wait_front(g2_cb, 6);
        cb_wait_front(cb_resid, 6);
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
#if FC12G_M_CHUNKS > 1
    cb_pop_front(cb_w1, 288);
    cb_pop_front(cb_w2, 144);
#endif
}
