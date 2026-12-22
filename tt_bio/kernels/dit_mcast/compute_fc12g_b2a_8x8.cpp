// SPDX-License-Identifier: Apache-2.0
// TRISC: Zero-RTA 8x8 (64-core) Wormhole/Blackhole fused fc12g -> b_to_a L1-resident compute kernel.
// Stage 1: 2 sub-cols x 3 products (w_gt, w_sw, w_ab) with cb_a (48t) resident, 2x3 computed as two 1x3
//          subblocks (fits half-sync fp32 Dest <= 4 regs). PACK-thread silu_f32 + fp32 SFPU mul_binary_tile.
//          Define MM_GRES_SIG=1 for exact dit_ew_f32 fp32-DST sigmoid on gate2.
// Stage 2: 8 ring steps x 6 K-tiles (KB2=2 x 3 inner steps) over 96t cb_b_mcast + 144t cb_w2 + gated residual.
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

static inline void _fc12g_mm_2x3_pack_gate(
    uint32_t cb_a, uint32_t cb_w1, uint32_t cb_f32, uint32_t cb_out,
    uint32_t KB1, uint32_t NB1, bool first_block, bool do_silu) {
    PACK((pack_reconfig_data_format(cb_f32)));
    for (uint32_t kb = 0; kb < NB1; ++kb) {
        if (first_block) {
            cb_wait_front(cb_a, (kb + 1) * 16);
            cb_wait_front(cb_w1, (kb + 1) * 24);
        }
        const uint32_t a_off = kb * 16;
        const uint32_t w_off = kb * 24;
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t o_off = h * 3;
            tile_regs_acquire();
            if (kb > 0) {
                copy_tile_to_dst_init_short_with_dt(cb_w1, cb_f32);
                cb_wait_front(cb_f32, 6);
                copy_block_matmul_partials(cb_f32, o_off, 0, 3);
                if (h == 1) cb_pop_front(cb_f32, 6);
                mm_block_init_short_with_dt(cb_a, cb_w1, cb_f32, false, 3, 1, KB1);
            }
            for (uint32_t k = 0; k < KB1; ++k) {
                matmul_block(cb_a, cb_w1, a_off + h * KB1 + k, w_off + k * 3, 0, false, 3, 1, KB1);
            }
            tile_regs_commit();
            if (kb + 1 < NB1) {
                if (h == 0) cb_reserve_back(cb_f32, 6);
                tile_regs_wait();
                for (uint32_t c = 0; c < 3; ++c) pack_tile<true>(c, cb_f32, o_off + c);
                tile_regs_release();
                if (h == 1) cb_push_back(cb_f32, 6);
            } else {
                if (h == 0) {
                    PACK((pack_reconfig_data_format(cb_out)));
                    cb_reserve_back(cb_out, 6);
                }
                if (do_silu) {
                    PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK),
                                     p_stall::STALL_ON_ZERO));
                    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
#ifdef FC12G_SILU_POLY
                    for (uint32_t c = 0; c < 3; ++c) {
                        silu_lut2_tile_pack_nostall(c);
                    }
#else
                    for (uint32_t c = 0; c < 3; ++c) {
                        PACK((llk_math_eltwise_unary_sfpu_silu<true, DST_ACCUM_MODE>(c)));
                    }
#endif
                    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                }
                tile_regs_wait();
                for (uint32_t c = 0; c < 3; ++c) pack_tile<true>(c, cb_out, o_off + c);
                tile_regs_release();
                if (h == 1) cb_push_back(cb_out, 6);
            }
        }
    }
}

#ifdef FC12G_MUL_FPU
static inline void _fc12g_mm_2x3_fpu(
    uint32_t cb_a, uint32_t cb_w1, uint32_t cb_f32, uint32_t cb_out, uint32_t cb_mul,
    uint32_t KB1, uint32_t NB1, bool first_block, bool do_silu, bool do_mul) {
    if (do_mul) cb_wait_front(cb_mul, 6);
    cb_reserve_back(cb_out, 6);
    PACK((pack_reconfig_data_format(cb_out)));
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t o_off = h * 3;
        if (do_mul || h > 0) {
            reconfig_data_format(cb_w1, cb_a);
            mm_block_init_short(cb_a, cb_w1, false, 3, 1, KB1);
        }
        tile_regs_acquire();
        for (uint32_t kb = 0; kb < NB1; ++kb) {
            if (first_block && h == 0) {
                cb_wait_front(cb_a, (kb + 1) * 16);
                cb_wait_front(cb_w1, (kb + 1) * 24);
            }
            const uint32_t a_off = kb * 16 + h * KB1;
            const uint32_t w_off = kb * 24;
            for (uint32_t k = 0; k < KB1; ++k) {
                matmul_block(cb_a, cb_w1, a_off + k, w_off + k * 3, 0, false, 3, 1, KB1);
            }
        }
        if (do_mul) {
            reconfig_data_format(cb_f32, cb_mul);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_mul);
            for (uint32_t c = 0; c < 3; ++c) {
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_mul, o_off + c, c);
            }
        }
        tile_regs_commit();
        if (do_silu) {
            PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK),
                             p_stall::STALL_ON_ZERO));
            PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
#ifdef FC12G_SILU_POLY
            for (uint32_t c = 0; c < 3; ++c) {
                silu_lut2_tile_pack_nostall(c);
            }
#else
            for (uint32_t c = 0; c < 3; ++c) {
                PACK((llk_math_eltwise_unary_sfpu_silu<true, DST_ACCUM_MODE>(c)));
            }
#endif
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        }
        tile_regs_wait();
        for (uint32_t c = 0; c < 3; ++c) pack_tile<true>(c, cb_out, o_off + c);
        tile_regs_release();
    }
    if (do_mul) cb_pop_front(cb_mul, 6);
    cb_push_back(cb_out, 6);
}
#endif

void kernel_main() {
    constexpr uint32_t KB1 = get_compile_time_arg_val(0); // 8
    constexpr uint32_t NB1 = get_compile_time_arg_val(1); // 3

    constexpr uint32_t cb_a       = tt::CBIndex::c_0;  // 48t bf16
    constexpr uint32_t cb_w1      = tt::CBIndex::c_1;  // 2*72t bfp8_b
    constexpr uint32_t cb_gate1   = tt::CBIndex::c_2;  // 6t bf16
    constexpr uint32_t cb_b_local = tt::CBIndex::c_3;  // 12t bf16
    constexpr uint32_t cb_b_mcast = tt::CBIndex::c_4;  // 96t bf16 (8 x 12t)
    constexpr uint32_t cb_w2      = tt::CBIndex::c_5;  // 144t bfp8_b (2 x 72t)
    constexpr uint32_t cb_gate2   = tt::CBIndex::c_6;  // 6t bf16
    constexpr uint32_t cb_resid   = tt::CBIndex::c_7;  // 6t bf16
    constexpr uint32_t cb_out     = tt::CBIndex::c_8;  // 6t bf16
    constexpr uint32_t cb_f32     = tt::CBIndex::c_9;  // 6t fp32
    constexpr uint32_t cb_sig2    = tt::CBIndex::c_11; // 6t bf16
    constexpr uint32_t cb_tmp     = tt::CBIndex::c_12; // 6t bf16 (p=1/p=2 scratch so cb_b_local only gets final p=2!)

    mm_block_init(cb_a, cb_w1, cb_gate1, false, 3, 1, KB1);
#ifdef FC12G_SILU_POLY
    silu_lut2_init_pack();
#else
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));
#endif

    // ================= STAGE 1: fc12g (2 sub-cols x 3 products) =================
    for (uint32_t sc = 0; sc < 2; ++sc) {
        if (sc > 0) {
            reconfig_data_format(cb_w1, cb_a);
            mm_block_init_short(cb_a, cb_w1, false, 3, 1, KB1);
            cb_wait_front(cb_w1, 72);
        }
#ifdef FC12G_MUL_FPU
        // p = 0: silu(a @ w_gt) -> cb_gate1[6] (in-DEST K=24 accum, zero cb_f32 spill)
        _fc12g_mm_2x3_fpu(cb_a, cb_w1, cb_f32, cb_gate1, cb_gate1, KB1, NB1, sc == 0, true, false);
        cb_pop_front(cb_w1, 72);

        // p = 1: (a @ w_sw) * cb_gate1 -> cb_tmp[6] (in-DEST ELWMUL, zero extra mul_tiles pass)
        cb_wait_front(cb_w1, 72);
        _fc12g_mm_2x3_fpu(cb_a, cb_w1, cb_f32, cb_tmp, cb_gate1, KB1, NB1, false, false, true);
        cb_pop_front(cb_w1, 72);

        // p = 2: (a @ w_ab) * cb_tmp -> cb_b_local[6] (triggers ring all-gather!)
        cb_wait_front(cb_w1, 72);
        _fc12g_mm_2x3_fpu(cb_a, cb_w1, cb_f32, cb_b_local, cb_tmp, KB1, NB1, false, false, true);
        cb_pop_front(cb_w1, 72);
#else
        // p = 0: silu(a @ w_gt) -> cb_gate1[6]
        _fc12g_mm_2x3_pack_gate(cb_a, cb_w1, cb_f32, cb_gate1, KB1, NB1, sc == 0, true);
        cb_pop_front(cb_w1, 72);

        // p = 1: (a @ w_sw) -> cb_tmp[6], then cb_gate1 * cb_tmp -> cb_gate1[6]
        cb_wait_front(cb_w1, 72);
        reconfig_data_format(cb_w1, cb_a);
        mm_block_init_short_with_dt(cb_a, cb_w1, cb_f32, false, 3, 1, KB1);
        _fc12g_mm_2x3_pack_gate(cb_a, cb_w1, cb_f32, cb_tmp, KB1, NB1, false, false);
        cb_pop_front(cb_w1, 72);

        cb_wait_front(cb_gate1, 6);
        cb_wait_front(cb_tmp, 6);
        pack_reconfig_data_format(cb_gate1);
        reconfig_data_format(cb_gate1, cb_tmp);
        mul_tiles_init(cb_gate1, cb_tmp);
        cb_reserve_back(cb_gate1, 6);
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t o_off = h * 3;
            tile_regs_acquire();
            for (uint32_t c = 0; c < 3; ++c) mul_tiles(cb_gate1, cb_tmp, o_off + c, o_off + c, c);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < 3; ++c) pack_tile<true>(c, cb_gate1, o_off + c);
            tile_regs_release();
        }
        cb_pop_front(cb_gate1, 6);
        cb_pop_front(cb_tmp, 6);
        cb_push_back(cb_gate1, 6);

        // p = 2: (a @ w_ab) -> cb_tmp[6], then cb_tmp * cb_gate1 -> cb_b_local[6] (triggers ring all-gather!)
        cb_wait_front(cb_w1, 72);
        reconfig_data_format(cb_w1, cb_a);
        mm_block_init_short_with_dt(cb_a, cb_w1, cb_f32, false, 3, 1, KB1);
        _fc12g_mm_2x3_pack_gate(cb_a, cb_w1, cb_f32, cb_tmp, KB1, NB1, false, false);
        cb_pop_front(cb_w1, 72);

        cb_wait_front(cb_gate1, 6);
        cb_wait_front(cb_tmp, 6);
        pack_reconfig_data_format(cb_b_local);
        reconfig_data_format(cb_tmp, cb_gate1);
        mul_tiles_init(cb_tmp, cb_gate1);
        cb_reserve_back(cb_b_local, 6);
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t o_off = h * 3;
            tile_regs_acquire();
            for (uint32_t c = 0; c < 3; ++c) mul_tiles(cb_tmp, cb_gate1, o_off + c, o_off + c, c);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < 3; ++c) pack_tile<true>(c, cb_b_local, o_off + c);
            tile_regs_release();
        }
        cb_pop_front(cb_gate1, 6);
        cb_pop_front(cb_tmp, 6);
        cb_push_back(cb_b_local, 6);
#endif
    }
    cb_pop_front(cb_a, 48);

#ifdef MM_GRES_SIG
    cb_wait_front(cb_gate2, 6);
    cb_reserve_back(cb_sig2, 6);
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
        const uint32_t o_off = h * 3;
        tile_regs_acquire();
        for (uint32_t c = 0; c < 3; ++c) copy_tile(cb_gate2, o_off + c, c);
#ifdef MM_GRES_SIG_BF16
#ifdef MM_GRES_SIG_POLY
        sigmoid_poly_init<2>();
        for (uint32_t c = 0; c < 3; ++c)
            sigmoid_poly_tile_noinit<2>(c);
#else
        for (uint32_t c = 0; c < 3; ++c)
            MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(c, VectorMode::RC)));
#endif
#else
        for (uint32_t c = 0; c < 3; ++c) dit_ew_f32_tile<0, 0, 2>(c);
#endif
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 3; ++c) pack_tile<true>(c, cb_sig2, o_off + c);
        tile_regs_release();
    }
    cb_pop_front(cb_gate2, 6);
    cb_push_back(cb_sig2, 6);
    constexpr uint32_t g2_cb = cb_sig2;
#else
    constexpr uint32_t g2_cb = cb_gate2;
#endif

    // ================= STAGE 2: b_to_a (8 ring slots x 6 K-tiles, KB2=2 x 3 inner steps) =================
    cb_wait_front(cb_w2, 144);
    reconfig_data_format(cb_w2, cb_b_mcast);
    pack_reconfig_data_format(cb_f32);
    mm_block_init_short(cb_b_mcast, cb_w2, false, 3, 1, 2);
    cb_reserve_back(cb_f32, 6);
    for (uint32_t slot = 0; slot < 8; ++slot) {
        cb_wait_front(cb_b_mcast, 12);
        const uint32_t w_slot_base = slot * 18;
        for (uint32_t st = 0; st < 3; ++st) {
            const uint32_t k0 = st * 2;
            const uint32_t w_off = w_slot_base + st * 6;
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t a_off = h * 6 + k0;
                const uint32_t o_off = h * 3;
                tile_regs_acquire();
                matmul_block(cb_b_mcast, cb_w2, a_off,     w_off,     0, false, 3, 1, 2);
                matmul_block(cb_b_mcast, cb_w2, a_off + 1, w_off + 3, 0, false, 3, 1, 2);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < 3; ++c) pack_tile<true>(c, cb_f32, o_off + c);
                tile_regs_release();
            }
            if (slot == 0 && st == 0) {
                PACK((llk_pack_reconfig_l1_acc(1)));
            }
        }
        cb_pop_front(cb_b_mcast, 12);
    }
    cb_pop_front(cb_w2, 144);
    cb_push_back(cb_f32, 6);
    PACK((llk_pack_reconfig_l1_acc(0)));

    cb_wait_front(cb_f32, 6);
    cb_wait_front(g2_cb, 6);
    cb_wait_front(cb_resid, 6);
    cb_reserve_back(cb_out, 6);
    pack_reconfig_data_format(cb_out);
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t o_off = h * 3;
        reconfig_data_format(cb_f32, g2_cb);
        mul_tiles_init(cb_f32, g2_cb);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 3; ++c) mul_tiles(cb_f32, g2_cb, o_off + c, o_off + c, c);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid);
        reconfig_data_format_srcb(cb_resid);
        for (uint32_t c = 0; c < 3; ++c)
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid, o_off + c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 3; ++c) pack_tile<true>(c, cb_out, o_off + c);
        tile_regs_release();
    }
    cb_pop_front(cb_f32, 6);
    cb_pop_front(g2_cb, 6);
    cb_pop_front(cb_resid, 6);
    cb_push_back(cb_out, 6);
}
