// SPDX-License-Identifier: Apache-2.0
// TRISC: Zero-RTA 8x12 (96-core) fused LN + SwiGLU (fc12 -> silu*mul -> 1-hop ring -> fc3 + resid) for [1, 512, 384].
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#define LN_BLK 4
#define LN_FAST_MEAN 1
#define LN_FAST_VAR 1
#define LN_PACK_BLK 1
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#ifdef TRISC_PACK
#include "llk_math_eltwise_unary_sfpu_silu.h"
#endif
#include "../common/ln_prologue.hpp"

struct LnCbs {
    static constexpr uint32_t Kt = 12,
        x = tt::CBIndex::c_9, gamma = tt::CBIndex::c_10, beta = tt::CBIndex::c_11,
        scaler = tt::CBIndex::c_12, eps = tt::CBIndex::c_13, mean = tt::CBIndex::c_14,
        var = tt::CBIndex::c_15, rstd = tt::CBIndex::c_16, xc = tt::CBIndex::c_17,
        tmp = tt::CBIndex::c_18;
};

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);    // 12
    constexpr uint32_t IS_LN = get_compile_time_arg_val(1); // 1 on c=0,1 else 0

    constexpr uint32_t cb_a       = tt::CBIndex::c_0;  // 24t bf16
    constexpr uint32_t cb_w1      = tt::CBIndex::c_1;  // 96t bfp8/bf16
    constexpr uint32_t cb_gate1   = tt::CBIndex::c_2;  // 4t bf16
    constexpr uint32_t cb_b_local = tt::CBIndex::c_3;  // 8t bf16
    constexpr uint32_t cb_b_mcast = tt::CBIndex::c_4;  // 96t bf16
    constexpr uint32_t cb_w2      = tt::CBIndex::c_5;  // 48t bfp8/bf16
    constexpr uint32_t cb_resid   = tt::CBIndex::c_6;  // 2t bf16
    constexpr uint32_t cb_out     = tt::CBIndex::c_7;  // 2t bf16
    constexpr uint32_t cb_x       = tt::CBIndex::c_9;  // 12t bf16
    constexpr uint32_t cb_gamma   = tt::CBIndex::c_10; // 12t bf16
    constexpr uint32_t cb_beta    = tt::CBIndex::c_11; // 12t bf16
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_12; // 1t fp32
    constexpr uint32_t cb_eps     = tt::CBIndex::c_13; // 1t fp32
    constexpr uint32_t cb_mean    = tt::CBIndex::c_14; // 1t fp32
    constexpr uint32_t cb_var     = tt::CBIndex::c_15; // 1t fp32
    constexpr uint32_t cb_rstd    = tt::CBIndex::c_16; // 1t fp32
    constexpr uint32_t cb_xc      = tt::CBIndex::c_17; // 12t fp32
    constexpr uint32_t cb_tmp     = tt::CBIndex::c_18; // 12t fp32
    constexpr uint32_t cb_a_loc   = tt::CBIndex::c_19; // 12t bf16

    if constexpr (IS_LN) {
        binary_op_init_common(cb_x, cb_scaler, cb_mean);
        cb_wait_front(cb_scaler, 1);
        cb_wait_front(cb_eps, 1);
        cb_wait_front(cb_gamma, KT);
        cb_wait_front(cb_beta, KT);
        cb_reserve_back(cb_a_loc, KT);
        ln_prologue::layer_norm_row<LnCbs>(cb_a_loc, [](uint32_t){});
        cb_push_back(cb_a_loc, KT);
        cb_pop_front(cb_gamma, KT);
        cb_pop_front(cb_beta, KT);
        cb_pop_front(cb_scaler, 1);
        cb_pop_front(cb_eps, 1);
        reconfig_data_format(cb_w1, cb_a);
        pack_reconfig_data_format(cb_gate1);
        mm_block_init_short(cb_a, cb_w1, false, 2, 2, KT);
    } else {
        mm_block_init(cb_a, cb_w1, cb_gate1, false, 2, 2, KT);
    }
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));

    cb_wait_front(cb_a, 2 * KT);
    cb_wait_front(cb_w1, 96);

    // ================= STAGE 1: 2 sub-cols x (fc1 -> silu, fc2 * gate1) =================
    for (uint32_t sc = 0; sc < 2; ++sc) {
        if (sc > 0) {
            reconfig_data_format(cb_w1, cb_a);
            pack_reconfig_data_format(cb_gate1);
            mm_block_init_short(cb_a, cb_w1, false, 2, 2, KT);
        }
        // p = 0: fc1 -> PACK-thread silu_f32 -> cb_gate1[4]
        const uint32_t w_fc1 = sc * 48;
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; ++k)
            matmul_block(cb_a, cb_w1, k, w_fc1 + k * 2, 0, false, 2, 2, KT);
        tile_regs_commit();
        cb_reserve_back(cb_gate1, 4);
        PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK),
                         p_stall::STALL_ON_ZERO));
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
        for (uint32_t i = 0; i < 4; ++i)
            PACK((llk_math_eltwise_unary_sfpu_silu<true, DST_ACCUM_MODE>(i)));
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        pack_tile_block(0, cb_gate1, 4);
        tile_regs_release();
        cb_push_back(cb_gate1, 4);

        // p = 1: fc2 * cb_gate1 -> cb_b_local[4]
        const uint32_t w_fc2 = sc * 48 + 24;
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; ++k)
            matmul_block(cb_a, cb_w1, k, w_fc2 + k * 2, 0, false, 2, 2, KT);
        cb_wait_front(cb_gate1, 4);
        reconfig_data_format_srcb(cb_gate1);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gate1);
        for (uint32_t i = 0; i < 4; ++i)
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gate1, i, i);
        cb_pop_front(cb_gate1, 4);
        tile_regs_commit();
        cb_reserve_back(cb_b_local, 4);
        pack_reconfig_data_format(cb_b_local);
        tile_regs_wait();
        pack_tile_block(0, cb_b_local, 4);
        tile_regs_release();
        cb_push_back(cb_b_local, 4);
    }
    cb_pop_front(cb_a, 2 * KT);
    cb_pop_front(cb_w1, 96);

    // ================= STAGE 2: fc3 (12 steps x 4 H-tiles -> 2x1 output + optional resid) =================
    cb_wait_front(cb_w2, 48);
    reconfig_data_format(cb_w2, cb_b_mcast);
    pack_reconfig_data_format(cb_out);
    mm_block_init_short(cb_b_mcast, cb_w2, false, 1, 2, 2);

    tile_regs_acquire();
    for (uint32_t step = 0; step < 12; ++step) {
        cb_wait_front(cb_b_mcast, 8);
        const uint32_t w_off = step * 4;
        matmul_block(cb_b_mcast, cb_w2, 0, w_off + 0, 0, false, 1, 2, 2);
        matmul_block(cb_b_mcast, cb_w2, 1, w_off + 1, 0, false, 1, 2, 2);
        matmul_block(cb_b_mcast, cb_w2, 4, w_off + 2, 0, false, 1, 2, 2);
        matmul_block(cb_b_mcast, cb_w2, 5, w_off + 3, 0, false, 1, 2, 2);
        cb_pop_front(cb_b_mcast, 8);
    }
    cb_pop_front(cb_w2, 48);
#ifdef HAS_RESID
    cb_wait_front(cb_resid, 2);
    binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid);
    reconfig_data_format_srcb(cb_resid);
    binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid, 0, 0);
    binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid, 1, 1);
    cb_pop_front(cb_resid, 2);
#endif
    tile_regs_commit();
    cb_reserve_back(cb_out, 2);
    tile_regs_wait();
    pack_tile_block(0, cb_out, 2);
    tile_regs_release();
    cb_push_back(cb_out, 2);
}
