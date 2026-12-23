// SPDX-License-Identifier: Apache-2.0
//
// pair_swiglu_chain compute: 4 sequential RMSNorm + SwiGLU + fp32-dest residual stages
// per 32-row tile (bit-exact to 4 separate pair_swiglu_ws calls with WS_RMS + WS_RES_X):
//   Stage 0 (tr2[0]):       c_20 -> c_5
//   Stage 1 (tr2[1]):       c_5  -> c_19
//   Stage 2 (pf[0].z_tr):   c_19 -> c_5 AND c_16 (Z3 written to DRAM)
//   Stage 3 (pf[1].z_tr):   c_5  -> c_16 (Z4 written to DRAM)
//
// Compile-time args:
//   0: KT (4)
//   1: CT (4)
//   2..5: NH0, NH1, NH2, NH3
//   6: SILU_POLY (2 or 3)
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW

#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#if defined(TRISC_PACK)
#include "llk_math_eltwise_unary_sfpu_silu.h"
#endif

#include "../trimul_gin_moved/sigmoid_poly.hpp"
#ifndef GATE_FID
#define GATE_FID MathFidelity::HiFi4
#endif
#include "../common/ln_prologue.hpp"

struct ChainLnCbs {
    static constexpr uint32_t Kt = get_compile_time_arg_val(0);
    static constexpr uint32_t x = 5, gamma = 8, beta = 9, scaler = 10, eps = 11,
                              mean = 12, var = 13, rstd = 14, xc = 17, tmp = 18;
};

constexpr uint32_t CB_X = 0, CB_W12 = 1, CB_W3 = 2, CB_GATE = 3, CB_HID = 4, CB_OUT = 16;
constexpr uint32_t CB_ZA = 5, CB_ZB = 19, CB_IN = 20;
constexpr uint32_t SW = 4;

// Bit-exact match to ln_prologue::rms_norm_row with explicit input CB and gamma tile offset,
// processing up to 4 tiles per dest acquire (same ops on same values, bit-identical).
template <class C>
ALWI void rms_norm_row_off(uint32_t cb_in, uint32_t out, uint32_t g_off) {
    constexpr uint32_t BLK = (C::Kt >= 4) ? 4 : C::Kt;
    cb_wait_front(cb_in, C::Kt);
    ln_prologue::stage<C, ln_prologue::MUL, BLK>(cb_in, cb_in, C::tmp);
#if defined(CHAIN_FAST_VAR)
    cb_wait_front(C::tmp, C::Kt);
    reconfig_data_format(C::tmp, C::scaler);
    pack_reconfig_data_format(C::var);
    cb_reserve_back(C::var, 1);
    tile_regs_acquire();
    // Collapse x^2 tiles in dest via FPU add before 1-tile row reduction.
    add_tiles_init(C::tmp, C::tmp, false);
    add_tiles(C::tmp, C::tmp, 0, 1, 0);
    if constexpr (C::Kt >= 4) {
        add_tiles_init(C::tmp, C::tmp, true);
        for (uint32_t i = 2; i < C::Kt; i += 2) {
            add_tiles(C::tmp, C::tmp, i, i + 1, 0);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, C::var);
    tile_regs_release();
    cb_push_back(C::var, 1);
    cb_pop_front(C::tmp, C::Kt);
    ln_prologue::row_mean_1<C>(C::var, C::var);
#else
    ln_prologue::row_mean<C>(C::tmp, C::var, true);
#endif
    ln_prologue::rstd<C>();
    ln_prologue::stage<C, ln_prologue::MUL_COL, BLK>(cb_in, C::rstd, C::tmp);
    cb_pop_front(C::rstd, 1);
    cb_wait_front(C::tmp, C::Kt);
    reconfig_data_format(C::tmp, C::gamma);
    pack_reconfig_data_format(out);
    mul_bcast_rows_init_short(C::tmp, C::gamma);
    ln_prologue::mul_math_init<BroadcastType::ROW, LN_GFID>(C::tmp, C::gamma);
    cb_reserve_back(out, C::Kt);
    for (uint32_t i0 = 0; i0 < C::Kt; i0 += BLK) {
        const uint32_t n = (C::Kt - i0 < BLK) ? (C::Kt - i0) : BLK;
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            ln_prologue::mul<BroadcastType::ROW, LN_GFID>(C::tmp, C::gamma, i0 + j, g_off + i0 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile<true>(j, out, i0 + j);
        }
        tile_regs_release();
    }
    cb_push_back(out, C::Kt);
    cb_pop_front(C::tmp, C::Kt);
}

template <uint32_t KT, uint32_t SILU_POLY>
ALWI void fc1_gate(uint32_t nh, uint32_t w12_off, uint32_t j) {
    mm_block_init_short(CB_X, CB_W12, false, SW, 1, KT);
    reconfig_data_format(CB_W12, CB_X);
    tile_regs_acquire();
    for (uint32_t k = 0; k < KT; ++k) {
        matmul_block(CB_X, CB_W12, k, w12_off + k * 2 * nh + j, 0, false, SW, 1, KT);
    }
    tile_regs_commit();
    cb_reserve_back(CB_GATE, SW);
#ifdef WS_PSILU_NOSTALL
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
        semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
#else
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
#endif
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    for (uint32_t i = 0; i < SW; ++i) {
#ifdef WS_SILU_LUT2
#ifdef WS_PSILU_NOSTALL
        silu_lut2_tile_pack_nostall(i);
#else
        silu_lut2_tile_pack(i);
#endif
#elif defined(WS_PSILU_NOSTALL)
        silu_poly_v_tile_pack_nostall<SILU_POLY>(i);
#else
        silu_poly_v_tile_pack<SILU_POLY>(i);
#endif
    }
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    pack_tile_block(0, CB_GATE, SW);
    tile_regs_release();
    cb_push_back(CB_GATE, SW);
}

template <uint32_t KT, uint32_t CT, uint32_t SILU_POLY>
__attribute__((noinline)) void run_stage(uint32_t nh, uint32_t w12_off, uint32_t w3_off, uint32_t g_off,
                                         uint32_t cb_z_in, uint32_t cb_z_out, uint32_t cb_z_out2,
                                         bool double_pack) {
    static_assert(CT <= 4, "single fc3 pass requires CT <= 4");
    constexpr uint32_t OG = CT;

    rms_norm_row_off<ChainLnCbs>(cb_z_in, CB_X, g_off);
#ifdef WS_PSILU_NOSTALL
#ifdef WS_SILU_LUT2
    silu_lut2_init_pack();
#else
    silu_poly_v_init_pack<SILU_POLY>();
#endif
#endif

    cb_wait_front(CB_X, KT);
    fc1_gate<KT, SILU_POLY>(nh, w12_off, 0);
    for (uint32_t j = 0; j < nh; j += SW) {
        if (j + SW < nh) {
            fc1_gate<KT, SILU_POLY>(nh, w12_off, j + SW);
        } else {
            mm_block_init_short(CB_X, CB_W12, false, SW, 1, KT);
            reconfig_data_format(CB_W12, CB_X);
        }
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; ++k) {
            matmul_block(CB_X, CB_W12, k, w12_off + k * 2 * nh + nh + j, 0, false, SW, 1, KT);
        }
        cb_wait_front(CB_GATE, SW);
        reconfig_data_format_srca(CB_W12, CB_GATE);
        UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
            false, false, CB_GATE)));
        MATH((llk_math_eltwise_binary_init<ELWMUL, NONE, GATE_FID,
                                           EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
        for (uint32_t i = 0; i < SW; ++i) {
            UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_GATE, i)));
            MATH((llk_math_eltwise_binary<ELWMUL, NONE, DST_ACCUM_MODE, GATE_FID,
                                          EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_GATE, CB_GATE, i, true)));
        }
        cb_pop_front(CB_GATE, SW);
        tile_regs_commit();
        cb_reserve_back(CB_HID, SW);
        tile_regs_wait();
        pack_tile_block(0, CB_HID, SW);
        tile_regs_release();
        cb_push_back(CB_HID, SW);
    }
    cb_pop_front(CB_X, KT);

    cb_wait_front(CB_HID, nh);
    reconfig_data_format(CB_W3, CB_HID);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_z_in);
    reconfig_data_format_srca(cb_z_in);
    for (uint32_t i = 0; i < OG; ++i) {
        copy_tile(cb_z_in, i, i);
    }
    mm_block_init_short(CB_HID, CB_W3, false, OG, 1, nh);
    reconfig_data_format_srca(CB_W3);
    for (uint32_t k = 0; k < nh; ++k) {
        matmul_block(CB_HID, CB_W3, k, w3_off + k * CT, 0, false, OG, 1, nh);
    }
    tile_regs_commit();
    cb_reserve_back(cb_z_out, OG);
    if (double_pack) {
        cb_reserve_back(cb_z_out2, OG);
    }
    tile_regs_wait();
    for (uint32_t i = 0; i < OG; ++i) {
        pack_tile<true>(i, cb_z_out, i);
    }
    if (double_pack) {
        for (uint32_t i = 0; i < OG; ++i) {
            pack_tile<true>(i, cb_z_out2, i);
        }
    }
    tile_regs_release();
    cb_push_back(cb_z_out, OG);
    if (double_pack) {
        cb_push_back(cb_z_out2, OG);
    }
    cb_pop_front(CB_HID, nh);
    cb_pop_front(cb_z_in, KT);
}

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0);
    uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }
#ifdef WS_ROWLIST
    const uint32_t n = get_common_arg_val<uint32_t>(0);
    const uint32_t nc = get_common_arg_val<uint32_t>(1);
    count = n / nc + (first < n % nc ? 1 : 0);
    if (count == 0) {
        return;
    }
#endif

    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t CT = get_compile_time_arg_val(1);
    constexpr uint32_t NH0 = get_compile_time_arg_val(2);
    constexpr uint32_t NH1 = get_compile_time_arg_val(3);
    constexpr uint32_t NH2 = get_compile_time_arg_val(4);
    constexpr uint32_t NH3 = get_compile_time_arg_val(5);
    constexpr uint32_t SILU_POLY = get_compile_time_arg_val(6);

    constexpr uint32_t W12_0 = 0;
    constexpr uint32_t W12_1 = W12_0 + KT * 2 * NH0;
    constexpr uint32_t W12_2 = W12_1 + KT * 2 * NH1;
    constexpr uint32_t W12_3 = W12_2 + KT * 2 * NH2;
    constexpr uint32_t TOT_W12 = W12_3 + KT * 2 * NH3;

    constexpr uint32_t W3_0 = 0;
    constexpr uint32_t W3_1 = W3_0 + NH0 * CT;
    constexpr uint32_t W3_2 = W3_1 + NH1 * CT;
    constexpr uint32_t W3_3 = W3_2 + NH2 * CT;
    constexpr uint32_t TOT_W3 = W3_3 + NH3 * CT;

    mm_block_init(CB_X, CB_W12, CB_GATE, false, SW, 1, KT);
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));

    cb_wait_front(CB_W12, TOT_W12);
    cb_wait_front(CB_W3, TOT_W3);
    cb_wait_front(ChainLnCbs::gamma, 4 * KT);
    cb_wait_front(ChainLnCbs::scaler, 1);
    cb_wait_front(ChainLnCbs::eps, 1);

    for (uint32_t r = 0; r < count; ++r) {
        run_stage<KT, CT, SILU_POLY>(NH0, W12_0, W3_0, 0 * KT, CB_IN, CB_ZA, 0, false);
        run_stage<KT, CT, SILU_POLY>(NH1, W12_1, W3_1, 1 * KT, CB_ZA, CB_ZB, 0, false);
        run_stage<KT, CT, SILU_POLY>(NH2, W12_2, W3_2, 2 * KT, CB_ZB, CB_ZA, CB_OUT, true);
        run_stage<KT, CT, SILU_POLY>(NH3, W12_3, W3_3, 3 * KT, CB_ZA, CB_OUT, 0, false);
    }
}
