// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_init compute: single-pass fused pair init with exact IEEE fp32 RMSNorm + AdaLN and direct pack to
// bfloat8_b / bfloat16 / float32. No TF32 reduction: sum(x^2) and sum(x^2 * w^2) accumulate in 32-bit DEST tiles
// and reduce horizontally via SFPU SFPADD + SFPSHFT2 (no replay slots, identical math on Wormhole B0 and Blackhole).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

static_assert(DST_ACCUM_MODE == 1, "rfd4_pair_init needs a 32-bit DEST (fp32_dest_acc_en)");

// On Wormhole B0, llk_math_eltwise_unary_sfpu_start_ calls set_addr_mod_base() (0..3 -> 4..7) and TT_OP_SFPLOAD /
// TT_OP_SFPSTORE have a 2-bit sfpu_addr_mode at bit 14; passing ADDR_MOD_7 overflows into instr_mod0 (FP16A -> NaN).
#ifdef ARCH_WORMHOLE
#define PAIR_INIT_SFPU_AMOD ADDR_MOD_3
#else
#define PAIR_INIT_SFPU_AMOD ADDR_MOD_7
#endif

namespace {
#ifdef TRISC_MATH
inline void row_sum_fp32_tile(uint32_t idst) {
    llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>();
    _llk_math_eltwise_unary_sfpu_start_<DST_SYNC_MODE>(idst);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    for (uint32_t face_pair = 0; face_pair < 2; ++face_pair) {
        const uint32_t base = face_pair * 32;
        for (uint32_t rg = 0; rg < 2; ++rg) {
            const uint32_t r0 = base + rg * 8;
            const uint32_t r1 = r0 + 4;
            TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r0);
            TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r0 + 2);
            TT_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r0 + 16);
            TT_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r0 + 18);
            TT_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r1);
            TT_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r1 + 2);
            TT_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r1 + 16);
            TT_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r1 + 18);

            TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG2, 0);
            TTI_SFPADD(p_sfpu::LREG6, p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG6, 0);
            TTI_SFPNOP;
            TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG1, 0);
            TTI_SFPADD(p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG5, 0);
            TTI_SFPNOP;
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
            TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG4, 0);
            TTI_SFPNOP;

            // Phase 1: shift right by 4 and add (cols 0..7 -> cols 4..7)
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
            TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG5, 0);
            for (uint32_t s = 0; s < 4; ++s) {
                TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, 4);
                TTI_SFPSHFT2(0, p_sfpu::LREG5, p_sfpu::LREG5, 4);
            }
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
            TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG4, 0);
            TTI_SFPNOP;

            // Phase 2: shift right by 2 and add (cols 4..7 -> cols 6..7)
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
            TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG5, 0);
            for (uint32_t s = 0; s < 2; ++s) {
                TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, 4);
                TTI_SFPSHFT2(0, p_sfpu::LREG5, p_sfpu::LREG5, 4);
            }
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
            TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG4, 0);
            TTI_SFPNOP;

            // Phase 3: shift right by 1 and add (cols 6..7 -> col 7)
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
            TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG5, 0);
            TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, 4);
            TTI_SFPSHFT2(0, p_sfpu::LREG5, p_sfpu::LREG5, 4);
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
            TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG4, 0);
            TTI_SFPNOP;

            // Phase 4: rotate right by 1 -> col 7 moves to col 0
            TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG0, 3);
            TTI_SFPSHFT2(0, p_sfpu::LREG4, p_sfpu::LREG4, 3);
            TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r0);
            TT_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r1);
        }
    }
    _llk_math_eltwise_unary_sfpu_done_();
}

inline void bcast_col0_fp32_tile(uint32_t idst) {
    llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>();
    _llk_math_eltwise_unary_sfpu_start_<DST_SYNC_MODE>(idst);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    for (uint32_t face_pair = 0; face_pair < 2; ++face_pair) {
        const uint32_t base = face_pair * 32;
        for (uint32_t rg = 0; rg < 2; ++rg) {
            const uint32_t r0 = base + rg * 8;
            const uint32_t r1 = r0 + 4;
            TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r0);
            TT_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r1);
            // Right-shift 7 (zero-fill) isolates col 0 into col 7; rotate right 1 moves it back to col 0.
            for (uint32_t s = 0; s < 7; ++s) {
                TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG0, 4);
                TTI_SFPSHFT2(0, p_sfpu::LREG4, p_sfpu::LREG4, 4);
            }
            TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG0, 3);
            TTI_SFPSHFT2(0, p_sfpu::LREG4, p_sfpu::LREG4, 3);
            // Double by 4, 2, 1 across all 8 columns (col 0 -> cols 0..7).
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
            TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG5, 0);
            for (uint32_t s = 0; s < 4; ++s) {
                TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, 4);
                TTI_SFPSHFT2(0, p_sfpu::LREG5, p_sfpu::LREG5, 4);
            }
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
            TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG4, 0);
            TTI_SFPNOP;
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
            TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG5, 0);
            for (uint32_t s = 0; s < 2; ++s) {
                TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, 4);
                TTI_SFPSHFT2(0, p_sfpu::LREG5, p_sfpu::LREG5, 4);
            }
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
            TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG4, 0);
            TTI_SFPNOP;
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
            TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG5, 0);
            TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, 4);
            TTI_SFPSHFT2(0, p_sfpu::LREG5, p_sfpu::LREG5, 4);
            TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
            TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG4, 0);
            TTI_SFPNOP;
            // Write all 4 column-slices (even/odd, left/right face).
            TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r0);
            TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r0 + 2);
            TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r0 + 16);
            TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r0 + 18);
            TT_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r1);
            TT_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r1 + 2);
            TT_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r1 + 16);
            TT_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, PAIR_INIT_SFPU_AMOD, r1 + 18);
        }
    }
    _llk_math_eltwise_unary_sfpu_done_();
}
#endif
}  // namespace

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    constexpr uint32_t HAS_MASK = get_compile_time_arg_val(3);
    constexpr uint32_t INV_C = get_compile_time_arg_val(4);
    constexpr uint32_t EPS1_BITS = get_compile_time_arg_val(5);
    constexpr uint32_t EPS2_BITS = get_compile_time_arg_val(6);
    constexpr uint32_t cb_d = 0, cb_p = 1, cb_x = 2, cb_wg = 3, cb_beta = 4, cb_w2 = 5, cb_scale = 6, cb_keep = 7;
    constexpr uint32_t cb_out = 16;

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    init_sfpu(cb_d, cb_out);
    cb_wait_front(cb_w2, KT);

    uint32_t design = 0xFFFFFFFFu;
    for (uint32_t u = u0; u < u0 + nu; ++u) {
        const uint32_t b = u / NT / N;
        if (b != design) {
            if (design != 0xFFFFFFFFu) {
                cb_pop_front(cb_wg, KT);
                cb_pop_front(cb_beta, KT);
            }
            cb_wait_front(cb_wg, KT);
            cb_wait_front(cb_beta, KT);
            design = b;
        }

        cb_wait_front(cb_d, KT);
        cb_wait_front(cb_p, KT);
        if constexpr (HAS_MASK) {
            cb_wait_front(cb_keep, 1);
        }

        // Pass 1: x = d + p cached in cb_x (fp32), 2 tiles per regs_acquire (4 fp32 DST regs).
        pack_reconfig_data_format(cb_out, cb_x);
        cb_reserve_back(cb_x, KT);
        uint32_t ct = 0;
        for (; ct + 1 < KT; ct += 2) {
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_d);
            copy_tile(cb_d, ct, 0);
            copy_tile(cb_d, ct + 1, 1);
            copy_tile(cb_p, ct, 2);
            copy_tile(cb_p, ct + 1, 3);
            add_binary_tile_init();
            add_binary_tile(0, 2, 0);
            add_binary_tile(1, 3, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_x);
            pack_tile(1, cb_x);
            tile_regs_release();
        }
        if (ct < KT) {
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_d);
            copy_tile(cb_d, ct, 0);
            copy_tile(cb_p, ct, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_x);
            tile_regs_release();
        }
        cb_pop_front(cb_d, KT);
        cb_pop_front(cb_p, KT);
        cb_push_back(cb_x, KT);

        // Pass 2: exact fp32 sum(x^2) in dst 2, sum(x^2 * w^2) in dst 3, row reduce, r1 * r2, broadcast.
        cb_wait_front(cb_x, KT);
        cb_reserve_back(cb_scale, 1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_x);
        copy_tile(cb_x, 0, 2);
        copy_tile(cb_w2, 0, 3);
        mul_binary_tile_init();
        mul_binary_tile(2, 2, 2);
        mul_binary_tile(2, 3, 3);
        for (uint32_t k = 1; k < KT; ++k) {
            copy_tile_to_dst_init_short(cb_x);
            copy_tile(cb_x, k, 0);
            copy_tile(cb_w2, k, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 0, 0);
            mul_binary_tile(0, 1, 1);
            add_binary_tile_init();
            add_binary_tile(2, 0, 2);
            add_binary_tile(3, 1, 3);
        }
        MATH(row_sum_fp32_tile(2));
        MATH(row_sum_fp32_tile(3));
        binop_with_scalar_tile_init();
        mul_unary_tile(2, INV_C);
        add_unary_tile(2, EPS1_BITS);
        rsqrt_tile_init();
        rsqrt_tile(2);
        mul_binary_tile_init();
        mul_binary_tile(2, 2, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(3, INV_C);
        mul_binary_tile_init();
        mul_binary_tile(3, 0, 3);
        binop_with_scalar_tile_init();
        add_unary_tile(3, EPS2_BITS);
        rsqrt_tile_init();
        rsqrt_tile(3);
        mul_binary_tile_init();
        mul_binary_tile(2, 3, 2);
        MATH(bcast_col0_fp32_tile(2));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(2, cb_scale);
        tile_regs_release();
        cb_push_back(cb_scale, 1);

        // Pass 3: z = ((x * scale) * wg + beta) * keep, packed straight to cb_out (2 tiles/acquire).
        cb_wait_front(cb_scale, 1);
        pack_reconfig_data_format(cb_scale, cb_out);
        cb_reserve_back(cb_out, KT);
        ct = 0;
        for (; ct + 1 < KT; ct += 2) {
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_x);
            copy_tile(cb_x, ct, 0);
            copy_tile(cb_x, ct + 1, 1);
            copy_tile(cb_scale, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 2, 1);
            copy_tile_to_dst_init_short(cb_wg);
            copy_tile(cb_wg, ct, 2);
            copy_tile(cb_wg, ct + 1, 3);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 3, 1);
            copy_tile_to_dst_init_short(cb_beta);
            copy_tile(cb_beta, ct, 2);
            copy_tile(cb_beta, ct + 1, 3);
            add_binary_tile_init();
            add_binary_tile(0, 2, 0);
            add_binary_tile(1, 3, 1);
            if constexpr (HAS_MASK) {
                copy_tile_to_dst_init_short(cb_keep);
                copy_tile(cb_keep, 0, 2);
                mul_binary_tile_init();
                mul_binary_tile(0, 2, 0);
                mul_binary_tile(1, 2, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            pack_tile(1, cb_out);
            tile_regs_release();
        }
        if (ct < KT) {
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_x);
            copy_tile(cb_x, ct, 0);
            copy_tile(cb_scale, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            copy_tile_to_dst_init_short(cb_wg);
            copy_tile(cb_wg, ct, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            copy_tile_to_dst_init_short(cb_beta);
            copy_tile(cb_beta, ct, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if constexpr (HAS_MASK) {
                copy_tile_to_dst_init_short(cb_keep);
                copy_tile(cb_keep, 0, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        }
        cb_pop_front(cb_scale, 1);
        cb_pop_front(cb_x, KT);
        if constexpr (HAS_MASK) {
            cb_pop_front(cb_keep, 1);
        }
        cb_push_back(cb_out, KT);
    }
    cb_pop_front(cb_w2, KT);
    if (design != 0xFFFFFFFFu) {
        cb_pop_front(cb_wg, KT);
        cb_pop_front(cb_beta, KT);
    }
}
