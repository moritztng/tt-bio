// SPDX-License-Identifier: Apache-2.0
// TRISC: Zero-RTA 8x12 (96-core) fused fc12g -> b_to_a L1-resident compute kernel.
// Stage 1: silu(a @ w_gt) * (a @ w_sw) * (a @ w_ab) -> cb_b_local (8 tiles = [r0c0,r0c1,r1c0,r1c1, r0c2,r0c3,r1c2,r1c3])
//          PACK-thread silu_f32 + fp32 SFPU mul_binary_tile (exact match to fc12g!).
//          Define FC12G_EXACT_PARTIALS=1 to match fc12g bw=8 partial pack/reload bit-for-bit.
// Stage 2: resid + gate * (b @ w_ba) across 12 peer-multicast steps -> cb_out (4 tiles).
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"

#ifdef TRISC_PACK
#include "llk_math_eltwise_unary_sfpu_silu.h"
#endif

void kernel_main() {
    constexpr uint32_t KB1 = get_compile_time_arg_val(0); // 8
    constexpr uint32_t NB1 = get_compile_time_arg_val(1); // 3

    constexpr uint32_t cb_a       = tt::CBIndex::c_0; // 48 tiles bf16 (3x[2,8])
    constexpr uint32_t cb_w1      = tt::CBIndex::c_1; // 2*48 tiles bfp8_b
    constexpr uint32_t cb_gate1   = tt::CBIndex::c_2; // 8 tiles bf16
    constexpr uint32_t cb_b_local = tt::CBIndex::c_3; // 8 tiles bf16
    constexpr uint32_t cb_b_mcast = tt::CBIndex::c_4; // 16 tiles bf16 (db=2 x 8)
    constexpr uint32_t cb_w2      = tt::CBIndex::c_5; // 16 tiles bfp8_b (db=2 x 8)
    constexpr uint32_t cb_gate2   = tt::CBIndex::c_6; // 4 tiles bf16
    constexpr uint32_t cb_resid   = tt::CBIndex::c_7; // 4 tiles bf16
    constexpr uint32_t cb_out     = tt::CBIndex::c_8; // 4 tiles bf16
    constexpr uint32_t cb_f32     = tt::CBIndex::c_9; // 4 tiles fp32 (partials + srcA f32 fmt)

    mm_block_init(cb_a, cb_w1, cb_gate1, false, 2, 2, KB1);
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));

    // ================= STAGE 1: fc12g (2 sub-cols x 3 products) =================
    for (uint32_t sc = 0; sc < 2; ++sc) {
        // --- p = 0: w_gt (2x2 subblock, PACK-thread silu_f32 -> cb_gate1[4]) ---
        if (sc > 0) {
            mm_block_init_short_with_dt(cb_a, cb_w1, cb_gate1, false, 2, 2, KB1);
        }
#ifdef FC12G_EXACT_PARTIALS
        for (uint32_t kb = 0; kb < NB1; ++kb) {
            if (sc == 0) cb_wait_front(cb_a, (kb + 1) * 16);
            cb_wait_front(cb_w1, (kb + 1) * 16);
            tile_regs_acquire();
            if (kb > 0) {
                copy_tile_to_dst_init_short_with_dt(cb_w1, cb_f32);
                cb_wait_front(cb_f32, 4);
                copy_block_matmul_partials(cb_f32, 0, 0, 4);
                cb_pop_front(cb_f32, 4);
                mm_block_init_short_with_dt(cb_a, cb_w1, cb_f32, false, 2, 2, KB1);
            }
            const uint32_t a_off = kb * 16;
            const uint32_t w_off = kb * 16;
            for (uint32_t k = 0; k < KB1; ++k) {
                matmul_block(cb_a, cb_w1, a_off + k, w_off + k * 2, 0, false, 2, 2, KB1);
            }
            tile_regs_commit();
            if (kb + 1 < NB1) {
                PACK((pack_reconfig_data_format(cb_f32)));
                cb_reserve_back(cb_f32, 4);
                tile_regs_wait();
                pack_tile_block(0, cb_f32, 4);
                tile_regs_release();
                cb_push_back(cb_f32, 4);
                PACK((pack_reconfig_data_format(cb_gate1)));
            } else {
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
            if (sc == 0) cb_wait_front(cb_a, (kb + 1) * 16);
            cb_wait_front(cb_w1, (kb + 1) * 16);
            const uint32_t a_off = kb * 16;
            const uint32_t w_off = kb * 16;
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
        cb_pop_front(cb_w1, 48);

        // --- p = 1 (w_sw -> cb_gate1) and p = 2 (w_ab -> cb_b_local): 1x2 subblocks + fp32 SFPU mul ---
        for (uint32_t p = 1; p < 3; ++p) {
            const uint32_t dst_cb = (p == 1) ? cb_gate1 : cb_b_local;
            for (uint32_t h = 0; h < 2; ++h) {
                mm_block_init_short_with_dt(cb_a, cb_w1, (p == 1 && h == 0) ? cb_w1 : cb_gate1, false, 2, 1, KB1);
#ifdef FC12G_EXACT_PARTIALS
                for (uint32_t kb = 0; kb < NB1; ++kb) {
                    if (h == 0) cb_wait_front(cb_w1, (kb + 1) * 16);
                    tile_regs_acquire();
                    if (kb > 0) {
                        copy_tile_to_dst_init_short_with_dt(cb_w1, cb_f32);
                        cb_wait_front(cb_f32, 2);
                        copy_block_matmul_partials(cb_f32, 0, 0, 2);
                        cb_pop_front(cb_f32, 2);
                        mm_block_init_short_with_dt(cb_a, cb_w1, cb_f32, false, 2, 1, KB1);
                    }
                    const uint32_t a_off = kb * 16 + h * 8;
                    const uint32_t w_off = kb * 16;
                    for (uint32_t k = 0; k < KB1; ++k) {
                        matmul_block(cb_a, cb_w1, a_off + k, w_off + k * 2, 0, false, 2, 1, KB1);
                    }
                    if (kb + 1 < NB1) {
                        tile_regs_commit();
                        PACK((pack_reconfig_data_format(cb_f32)));
                        cb_reserve_back(cb_f32, 2);
                        tile_regs_wait();
                        pack_tile_block(0, cb_f32, 2);
                        tile_regs_release();
                        cb_push_back(cb_f32, 2);
                        PACK((pack_reconfig_data_format(dst_cb)));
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
                    if (h == 0) cb_wait_front(cb_w1, (kb + 1) * 16);
                    const uint32_t a_off = kb * 16 + h * 8;
                    const uint32_t w_off = kb * 16;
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
            cb_pop_front(cb_w1, 48);
        }
    }
    cb_pop_front(cb_a, 48);

    // ================= STAGE 2: b_to_a (12 peer-mcast steps x 2 sub-steps of kt=2) =================
    mm_block_init_short_with_dt(cb_b_mcast, cb_w2, cb_gate1, false, 2, 2, 2);
    tile_regs_acquire();
    for (uint32_t step = 0; step < 12; ++step) {
        cb_wait_front(cb_b_mcast, 8);
        cb_wait_front(cb_w2, 8);
        // Sub-block 0: tiles 0..3 of cb_b_mcast = [r0c0, r0c1, r1c0, r1c1], tiles 0..3 of cb_w2
        matmul_block(cb_b_mcast, cb_w2, 0, 0, 0, false, 2, 2, 2);
        matmul_block(cb_b_mcast, cb_w2, 1, 2, 0, false, 2, 2, 2);
        // Sub-block 1: tiles 4..7 of cb_b_mcast = [r0c2, r0c3, r1c2, r1c3], tiles 4..7 of cb_w2
        matmul_block(cb_b_mcast, cb_w2, 4, 4, 0, false, 2, 2, 2);
        matmul_block(cb_b_mcast, cb_w2, 5, 6, 0, false, 2, 2, 2);
        cb_pop_front(cb_b_mcast, 8);
        cb_pop_front(cb_w2, 8);
    }

    // Fused gated residual epilogue (exact cb_f32 srcA match to mm_gres)
    cb_wait_front(cb_gate2, 4);
    reconfig_data_format(cb_f32, cb_gate2);
    binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gate2);
    for (uint32_t i = 0; i < 4; ++i) {
        binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gate2, i, i);
    }
    cb_pop_front(cb_gate2, 4);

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
