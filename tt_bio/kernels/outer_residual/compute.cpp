// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// outer_residual compute: RFD4's Hadamard pair write and its residual add as one pass,
//   z'[b, i, j, :] = z[b, i, j, :] + pj[b, i, :] * pi[b, j, :],
// written as float32 (c_16) and as its bfloat16 copy rounded to even (c_17), the copy the next sublayer reads.
// Work items run in (b, jt, i, ct) order (reader.cpp): c_1 holds the current (b, jt) run's KT pi tiles, c_2 one pj4
// row per item. Per tile: z (float32, unpacked straight to DEST) into slot 0; pi's tile times pj4's row 0 broadcast down the rows on
// the FPU into slot 1 (a bf16 x bf16 product is exact at HiFi4 into a 32-bit DEST); the SFPU sum into slot 2, and the
// same sum into slot 0 rounded to even in place (rne_add's DUAL arm, kernels/rne_add/compute_rne_add.cpp). The
// update is never rounded to bfloat16 before the add.
// OR_BF16 (RFD4's bfloat16 pair stream, `pair_bf16z`): z is bfloat16, the rounded sum alone goes to c_16 (bfloat16)
// and there is no c_17.
// OR_BFP8 (with OR_BF16, `pair_bfp8z`): z and c_16 are bfloat8_b and the packer rounds the float32 sum into its 16-value
// blocks directly; no bfloat16 rounding first.
// OR_STATS (outer_residual `stats_eps`): the output tile as the next LayerNorm reads it (slot 0, in the copy's format)
// also goes to c_4; when a row tile's KT channel tiles are in, ln_prologue::row_stats forms its mean and
// rsqrt(var + eps), the same two-pass code trimul T1 runs on that z, and both go to c_29 for the writer.
#ifndef OR_STATS
#define OR_STATS 0
#endif
// OR_STATS_FAST: 0 = original two-pass ln_prologue::row_stats; 1 = two-pass with LN_FAST_MEAN + LN_FAST_VAR + LN_BLK=4
// (defines set by host); 2 = one-pass fp32 E[x^2] - E[x]^2 with relu clamp; 3 = same as 2 with LoFi for x*x;
// 4 = two-pass fused mean->cb_st and var+eps->rsqrt->cb_st (HiFi4 xc^2); 5 = same as 4 with LoFi for xc^2;
// 6 = one-pass exact fp32 1/C + hi/lo TF32-split reduce (HiFi4 x*x); 7 = same as 6 with LoFi for x*x.
#ifndef OR_STATS_FAST
#define OR_STATS_FAST 0
#endif
// Bench knob outer_residual.DM (0 in every model path): 32 skips the arithmetic, z goes to the output as read.
#ifndef OR_DM
#define OR_DM 0
#endif
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#if OR_STATS
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "../common/ln_prologue.hpp"
#if OR_STATS_FAST >= 2 && OR_STATS_FAST <= 3
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_unary/relu.h"
#elif OR_STATS_FAST >= 4 && OR_STATS_FAST <= 5
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#elif OR_STATS_FAST >= 6
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#endif
#endif

#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// float32 DEST tile -> bfloat16 precision, ties to even, in place (rne_add's rne_bf16_in_place).
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void orz_rne_bf16_in_place() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt v = sfpi::dst_reg[0];
        sfpi::vInt lsb = (v >> 16) & 1;
        v = v + 0x7fff + lsb;
        sfpi::dst_reg[0] = v & static_cast<int>(0xFFFF0000);
        sfpi::dst_reg++;
    }
}

// Truncate float32 DEST tile to TF32 (top 10 mantissa bits exact in srcA unpack).
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void orz_trunc_tf32_in_place() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt v = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = v & static_cast<int>(0xFFFFE000);
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
#endif

#if defined(OR_ACC4) || OR_STATS_FAST >= 6
// Program the ELWMUL ROW-broadcast MOP with dest_accum_en=1 so pi*pj accumulates directly into z in fp32 DEST
// (tt_llk's eltwise_binary_configure_mop_standard hardcodes dest_accum_en=0 for ELWMUL).
template <MathFidelity F>
ALWI void or_elwmul_bcast_row_acc_init() {
#ifdef TRISC_MATH
    constexpr auto bcast = p_elwise::SRCB_BCAST_ROW;
    constexpr auto clr_src = p_setrwc::CLR_AB;
    constexpr uint32_t innerloop = 2;  // 16 rows per face / 8 rows per FPU op
    if constexpr (to_underlying(F) > 0) {
        ckernel_template tmp(to_underlying(F), innerloop,
                             TT_OP_ELWMUL(0, 1, bcast, ADDR_MOD_0, 0));
        tmp.set_last_inner_loop_instr(TT_OP_ELWMUL(0, 1, bcast, ADDR_MOD_2, 0));
        tmp.set_last_outer_loop_instr(TT_OP_ELWMUL(clr_src, 1, bcast, ADDR_MOD_3, 0));
        tmp.program();
    } else {
        ckernel_template tmp(4, innerloop,
                             TT_OP_ELWMUL(0, 1, bcast, ADDR_MOD_0, 0));
        tmp.set_end_op(TT_OP_SETRWC(clr_src, p_setrwc::CR_AB, 0, 0, 0, p_setrwc::SET_AB));
        tmp.program();
    }
#endif
}
#endif

static_assert(DST_ACCUM_MODE == 1, "outer_residual needs a 32-bit DEST (fp32_dest_acc_en)");

#if OR_STATS
struct StCbs {
    static constexpr uint32_t Kt = get_compile_time_arg_val(2), x = 4, scaler = 5, eps = 6, mean = 24, var = 25,
        rstd = 26, xc = 27, tmp = 28;
};

// The row tile just completed in c_4: its statistics into c_29 (mean tile, then rstd tile, column 0 of each), then
// the unpacker and packer back in the main loop's formats. The copy goes through the 19-bit srcA, the same
// truncation trimul T1 applies when it reads them as srcB.
ALWI void forward_stats(uint32_t cb_i, uint32_t cb_j, uint32_t cb_out) {
    constexpr uint32_t cb_st = 29;
#if OR_STATS_FAST >= 6
    if constexpr (StCbs::Kt >= 2 && (StCbs::Kt % 2 == 0)) {
        constexpr uint32_t EPS_BITS = get_compile_time_arg_val(3);
        constexpr uint32_t INV_C_BITS = get_compile_time_arg_val(4);
#if OR_STATS_FAST == 7
        constexpr MathFidelity OR_QFID = MathFidelity::LoFi;
#else
        constexpr MathFidelity OR_QFID = MathFidelity::HiFi4;
#endif
        // 1. One-pass sum(x) -> DEST 0 (via x * row0(scaler=1.0) acc_to_dest so pairs never lose bits in FPU add),
        //    sum(x^2) -> DEST 1, then hi/lo split into TF32-exact halves.
        cb_wait_front(StCbs::x, StCbs::Kt);
        reconfig_data_format(StCbs::x, StCbs::scaler);
        pack_reconfig_data_format(StCbs::xc);
        cb_reserve_back(StCbs::xc, 2);
        cb_reserve_back(StCbs::tmp, 2);
        tile_regs_acquire();
        mul_bcast_rows_init_short(StCbs::x, StCbs::scaler);
        MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, BroadcastType::ROW, MathFidelity::LoFi>(
            StCbs::x, StCbs::scaler, true)));
        or_elwmul_bcast_row_acc_init<MathFidelity::LoFi>();
        for (uint32_t i = 0; i < StCbs::Kt; ++i) {
            ln_prologue::mul<BroadcastType::ROW, MathFidelity::LoFi>(StCbs::x, StCbs::scaler, i, 0, 0);
        }
        reconfig_data_format(StCbs::x, StCbs::x);
        mul_tiles_init(StCbs::x, StCbs::x);
        MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, OR_QFID>(StCbs::x, StCbs::x, false)));
        ln_prologue::mul<BroadcastType::NONE, OR_QFID>(StCbs::x, StCbs::x, 0, 0, 1);
        if constexpr (StCbs::Kt > 1) {
            MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, OR_QFID>(StCbs::x, StCbs::x, true)));
            for (uint32_t i = 1; i < StCbs::Kt; ++i) {
                ln_prologue::mul<BroadcastType::NONE, OR_QFID>(StCbs::x, StCbs::x, i, i, 1);
            }
        }
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(0, 2);
        copy_dest_values<DataFormat::Float32>(1, 3);
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_<false>(ckernel::sfpu::orz_trunc_tf32_in_place<false>, 0,
                                                         static_cast<int>(VectorMode::RC))));
        MATH((_llk_math_eltwise_unary_sfpu_params_<false>(ckernel::sfpu::orz_trunc_tf32_in_place<false>, 1,
                                                         static_cast<int>(VectorMode::RC))));
        sub_binary_tile_init();
        sub_binary_tile(2, 0, 2);
        sub_binary_tile(3, 1, 3);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, StCbs::xc);
        pack_tile(2, StCbs::xc);
        pack_tile(1, StCbs::tmp);
        pack_tile(3, StCbs::tmp);
        tile_regs_release();
        cb_push_back(StCbs::xc, 2);
        cb_push_back(StCbs::tmp, 2);
        cb_pop_front(StCbs::x, StCbs::Kt);

        // 2. Accumulate hi + lo row sums with scaler=1.0, scale by exact fp32 1/C, compute rstd -> cb_st.
        cb_wait_front(StCbs::xc, 2);
        cb_wait_front(StCbs::tmp, 2);
        reconfig_data_format(StCbs::xc, StCbs::scaler);
        pack_reconfig_data_format(cb_st);
        cb_reserve_back(cb_st, 2);
        tile_regs_acquire();
        reduce_init<REDUCE_OP, REDUCE_DIM, true>(StCbs::xc, StCbs::scaler, cb_st);
        MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
        MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(
            StCbs::xc, StCbs::scaler, 0)));
        UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(StCbs::xc, StCbs::scaler, 0, 0)));
        MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(
            StCbs::xc, StCbs::scaler, 0)));
        UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(StCbs::xc, StCbs::scaler, 1, 0)));
        MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(
            StCbs::tmp, StCbs::scaler, 1)));
        UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(StCbs::tmp, StCbs::scaler, 0, 0)));
        MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(
            StCbs::tmp, StCbs::scaler, 1)));
        UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(StCbs::tmp, StCbs::scaler, 1, 0)));
        reduce_uninit<true>();
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_C_BITS);
        mul_unary_tile(1, INV_C_BITS);
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(0, 2);
        mul_binary_tile_init();
        mul_binary_tile(2, 2, 2);
        sub_binary_tile_init();
        sub_binary_tile(1, 2, 1);
        relu_tile_init();
        relu_tile(1);
        binop_with_scalar_tile_init();
        add_unary_tile(1, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_st);
        pack_tile(1, cb_st);
        tile_regs_release();
        cb_push_back(cb_st, 2);
        cb_pop_front(StCbs::xc, 2);
        cb_pop_front(StCbs::tmp, 2);
        reconfig_data_format(cb_i, cb_j);
        pack_reconfig_data_format(cb_out);
        return;
    }
#elif OR_STATS_FAST >= 4
    if constexpr (StCbs::Kt >= 2 && (StCbs::Kt % 2 == 0)) {
        constexpr uint32_t EPS_BITS = get_compile_time_arg_val(3);
        constexpr uint32_t INV_C_BITS = get_compile_time_arg_val(4);
#if OR_STATS_FAST == 5
        constexpr MathFidelity OR_QFID = MathFidelity::LoFi;
#else
        constexpr MathFidelity OR_QFID = MathFidelity::HiFi4;
#endif
        // 1. sum(x) -> tmp (1 fp32 tile)
        cb_wait_front(StCbs::x, StCbs::Kt);
        reconfig_data_format(StCbs::x, StCbs::x);
        pack_reconfig_data_format(StCbs::tmp);
        cb_reserve_back(StCbs::tmp, 1);
        tile_regs_acquire();
        add_tiles_init(StCbs::x, StCbs::x, false);
        add_tiles(StCbs::x, StCbs::x, 0, 1, 0);
        if constexpr (StCbs::Kt >= 4) {
            add_tiles_init(StCbs::x, StCbs::x, true);
            for (uint32_t i = 2; i < StCbs::Kt; i += 2) {
                add_tiles(StCbs::x, StCbs::x, i, i + 1, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, StCbs::tmp);
        tile_regs_release();
        cb_push_back(StCbs::tmp, 1);

        // 2. mean = row_sum(tmp) * (1/C) -> mean CB and cb_st slot 0 (exact fp32 1/C, packer already fp32)
        cb_wait_front(StCbs::tmp, 1);
        reconfig_data_format(StCbs::tmp, StCbs::scaler);
        cb_reserve_back(StCbs::mean, 1);
        cb_reserve_back(cb_st, 2);
        tile_regs_acquire();
        reduce_init<REDUCE_OP, REDUCE_DIM, true>(StCbs::tmp, StCbs::scaler, StCbs::mean);
        MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
        MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(
            StCbs::tmp, StCbs::scaler, 0)));
        UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(StCbs::tmp, StCbs::scaler, 0, 0)));
        reduce_uninit<true>();
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_C_BITS);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, StCbs::mean);
        pack_tile<true>(0, cb_st, 0);
        tile_regs_release();
        cb_push_back(StCbs::mean, 1);
        cb_pop_front(StCbs::tmp, 1);

        // 3. xc = x - mean (BLK=4)
        cb_wait_front(StCbs::mean, 1);
        ln_prologue::stage<StCbs, ln_prologue::SUB_COL, 4>(StCbs::x, StCbs::mean, StCbs::xc);
        cb_pop_front(StCbs::x, StCbs::Kt);
        cb_pop_front(StCbs::mean, 1);

        // 4. sum(xc^2) -> tmp (1 fp32 tile, packer already fp32)
        cb_wait_front(StCbs::xc, StCbs::Kt);
        reconfig_data_format(StCbs::xc, StCbs::xc);
        cb_reserve_back(StCbs::tmp, 1);
        tile_regs_acquire();
        mul_tiles_init(StCbs::xc, StCbs::xc);
        MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, OR_QFID>(StCbs::xc, StCbs::xc, false)));
        ln_prologue::mul<BroadcastType::NONE, OR_QFID>(StCbs::xc, StCbs::xc, 0, 0, 0);
        if constexpr (StCbs::Kt > 1) {
            MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, OR_QFID>(StCbs::xc, StCbs::xc, true)));
            for (uint32_t i = 1; i < StCbs::Kt; ++i) {
                ln_prologue::mul<BroadcastType::NONE, OR_QFID>(StCbs::xc, StCbs::xc, i, i, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, StCbs::tmp);
        tile_regs_release();
        cb_push_back(StCbs::tmp, 1);
        cb_pop_front(StCbs::xc, StCbs::Kt);

        // 5. rstd = rsqrt(row_sum(tmp) * (1/C) + eps) -> cb_st slot 1 (exact fp32 1/C, no VAR/RSTD/copy round-trips)
        cb_wait_front(StCbs::tmp, 1);
        reconfig_data_format(StCbs::tmp, StCbs::scaler);
        tile_regs_acquire();
        reduce_init<REDUCE_OP, REDUCE_DIM, true>(StCbs::tmp, StCbs::scaler, cb_st);
        MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
        MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(
            StCbs::tmp, StCbs::scaler, 0)));
        UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(StCbs::tmp, StCbs::scaler, 0, 0)));
        reduce_uninit<true>();
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_C_BITS);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_st, 1);
        tile_regs_release();
        cb_push_back(cb_st, 2);
        cb_pop_front(StCbs::tmp, 1);

        reconfig_data_format(cb_i, cb_j);
        pack_reconfig_data_format(cb_out);
        return;
    }
#elif OR_STATS_FAST >= 2
    if constexpr (StCbs::Kt >= 2 && (StCbs::Kt % 2 == 0)) {
#if OR_STATS_FAST == 3
        constexpr MathFidelity OR_QFID = MathFidelity::LoFi;
#else
        constexpr MathFidelity OR_QFID = MathFidelity::HiFi4;
#endif
        cb_wait_front(StCbs::x, StCbs::Kt);
        reconfig_data_format(StCbs::x, StCbs::x);
        pack_reconfig_data_format(StCbs::xc);
        cb_reserve_back(StCbs::xc, 1);
        cb_reserve_back(StCbs::tmp, 1);
        tile_regs_acquire();
        add_tiles_init(StCbs::x, StCbs::x, false);
        add_tiles(StCbs::x, StCbs::x, 0, 1, 0);
        if constexpr (StCbs::Kt >= 4) {
            add_tiles_init(StCbs::x, StCbs::x, true);
            for (uint32_t i = 2; i < StCbs::Kt; i += 2) {
                add_tiles(StCbs::x, StCbs::x, i, i + 1, 0);
            }
        }
        mul_tiles_init(StCbs::x, StCbs::x);
        MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, OR_QFID>(StCbs::x, StCbs::x, false)));
        ln_prologue::mul<BroadcastType::NONE, OR_QFID>(StCbs::x, StCbs::x, 0, 0, 1);
        if constexpr (StCbs::Kt > 1) {
            MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, OR_QFID>(StCbs::x, StCbs::x, true)));
            for (uint32_t i = 1; i < StCbs::Kt; ++i) {
                ln_prologue::mul<BroadcastType::NONE, OR_QFID>(StCbs::x, StCbs::x, i, i, 1);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, StCbs::xc);
        pack_tile(1, StCbs::tmp);
        tile_regs_release();
        cb_push_back(StCbs::xc, 1);
        cb_push_back(StCbs::tmp, 1);
        cb_pop_front(StCbs::x, StCbs::Kt);

        cb_wait_front(StCbs::xc, 1);
        cb_wait_front(StCbs::tmp, 1);
        reconfig_data_format(StCbs::xc, StCbs::scaler);
        pack_reconfig_data_format(cb_st);
        cb_reserve_back(cb_st, 2);
        tile_regs_acquire();
        reduce_init<REDUCE_OP, REDUCE_DIM, true>(StCbs::xc, StCbs::scaler, cb_st);
        MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
        MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(
            StCbs::xc, StCbs::scaler, 0)));
        UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(StCbs::xc, StCbs::scaler, 0, 0)));
        MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(
            StCbs::tmp, StCbs::scaler, 1)));
        UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(StCbs::tmp, StCbs::scaler, 0, 0)));
        reduce_uninit<true>();
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(0, 2);
        mul_binary_tile_init();
        mul_binary_tile(2, 2, 2);
        sub_binary_tile_init();
        sub_binary_tile(1, 2, 1);
        relu_tile_init();
        relu_tile(1);
        reconfig_data_format_srca(StCbs::eps);
        copy_tile_to_dst_init_short(StCbs::eps);
        copy_tile(StCbs::eps, 0, 2);
        add_binary_tile_init();
        add_binary_tile(1, 2, 1);
        rsqrt_tile_init();
        rsqrt_tile(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_st);
        pack_tile(1, cb_st);
        tile_regs_release();
        cb_push_back(cb_st, 2);
        cb_pop_front(StCbs::xc, 1);
        cb_pop_front(StCbs::tmp, 1);
        reconfig_data_format(cb_i, cb_j);
        pack_reconfig_data_format(cb_out);
        return;
    }
#endif
    ln_prologue::row_stats<StCbs, false>();
    cb_pop_front(StCbs::xc, StCbs::Kt);
    cb_pop_front(StCbs::x, StCbs::Kt);
    reconfig_data_format_srca(StCbs::mean);
    pack_reconfig_data_format(cb_st);
    copy_tile_to_dst_init_short(StCbs::mean);
    cb_reserve_back(cb_st, 2);
    tile_regs_acquire();
    copy_tile(StCbs::mean, 0, 0);
    copy_tile(StCbs::rstd, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_st);
    pack_tile(1, cb_st);
    tile_regs_release();
    cb_push_back(cb_st, 2);
    cb_pop_front(StCbs::mean, 1);
    cb_pop_front(StCbs::rstd, 1);
    reconfig_data_format(cb_i, cb_j);
    pack_reconfig_data_format(cb_out);
}
#endif

void kernel_main() {
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t RUN = get_compile_time_arg_val(1);   // work items of one (b, jt): N * KT
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    constexpr uint32_t cb_z = 0, cb_i = 1, cb_j = 2, cb_out = 16, cb_lo = 17;
    const uint32_t p0 = get_arg_val<uint32_t>(0);
    const uint32_t np = get_arg_val<uint32_t>(1);
    binary_op_init_common(cb_i, cb_j, cb_out);
    uint32_t have = 0xFFFFFFFF;
    for (uint32_t p = p0; p < p0 + np; p += GRAN) {
        const uint32_t n = p0 + np - p < GRAN ? p0 + np - p : GRAN;
        cb_wait_front(cb_z, GRAN);
        cb_wait_front(cb_j, GRAN);
        cb_reserve_back(cb_out, GRAN);
#ifndef OR_BF16
        cb_reserve_back(cb_lo, GRAN);
#endif
        uint32_t k = 0;
#if defined(OR_ACC4) && defined(OR_BF16)
        for (; k + 3 < n; k += 4) {
            const uint32_t bj0 = (p + k) / RUN, bj3 = (p + k + 3) / RUN;
            if (bj0 != bj3) break;
#if OR_STATS
            if ((p + k) % KT + 3 >= KT) break;
#endif
            if (bj0 != have) {
                if (have != 0xFFFFFFFF) {
                    cb_pop_front(cb_i, KT);
                }
                cb_wait_front(cb_i, KT);
                have = bj0;
            }
            tile_regs_acquire();
            copy_tile_to_dst_init_short_with_dt(cb_i, cb_z);
            copy_tile(cb_z, k, 0);
            copy_tile(cb_z, k + 1, 1);
            copy_tile(cb_z, k + 2, 2);
            copy_tile(cb_z, k + 3, 3);
            reconfig_data_format(cb_i, cb_j);
#if !(OR_DM & 32)
            mul_bcast_rows_init_short(cb_i, cb_j);
            or_elwmul_bcast_row_acc_init<MathFidelity::HiFi4>();
            mul_tiles_bcast_rows(cb_i, cb_j, (p + k) % KT, k, 0);
            mul_tiles_bcast_rows(cb_i, cb_j, (p + k + 1) % KT, k + 1, 1);
            mul_tiles_bcast_rows(cb_i, cb_j, (p + k + 2) % KT, k + 2, 2);
            mul_tiles_bcast_rows(cb_i, cb_j, (p + k + 3) % KT, k + 3, 3);
#ifndef OR_BFP8
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
            for (uint32_t t = 0; t < 4; ++t) {
                MATH((_llk_math_eltwise_unary_sfpu_params_<false>(ckernel::sfpu::orz_rne_bf16_in_place<false>, t,
                                                                 static_cast<int>(VectorMode::RC))));
            }
#endif
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            pack_tile(1, cb_out);
            pack_tile(2, cb_out);
            pack_tile(3, cb_out);
#if OR_STATS
            cb_reserve_back(4, 4);
            pack_tile(0, 4);
            pack_tile(1, 4);
            pack_tile(2, 4);
            pack_tile(3, 4);
            cb_push_back(4, 4);
#endif
            tile_regs_release();
#if OR_STATS
            if ((p + k + 3) % KT == KT - 1) forward_stats(cb_i, cb_j, cb_out);
#endif
        }
#endif
#if defined(OR_DST2) && defined(OR_BF16)
        for (; k + 1 < n; k += 2) {
            const uint32_t bj0 = (p + k) / RUN, bj1 = (p + k + 1) / RUN;
            if (bj0 != bj1) break;
#if OR_STATS
            if ((p + k) % KT == KT - 1) break;
#endif
            if (bj0 != have) {
                if (have != 0xFFFFFFFF) {
                    cb_pop_front(cb_i, KT);
                }
                cb_wait_front(cb_i, KT);
                have = bj0;
            }
            tile_regs_acquire();
            copy_tile_to_dst_init_short_with_dt(cb_i, cb_z);
            copy_tile(cb_z, k, 0);
            copy_tile(cb_z, k + 1, 1);
            reconfig_data_format(cb_i, cb_j);
#if !(OR_DM & 32)
            mul_bcast_rows_init_short(cb_i, cb_j);
            mul_tiles_bcast_rows(cb_i, cb_j, (p + k) % KT, k, 2);
            mul_tiles_bcast_rows(cb_i, cb_j, (p + k + 1) % KT, k + 1, 3);
            add_binary_tile_init();
            add_binary_tile(0, 2, 0);
            add_binary_tile(1, 3, 1);
#ifndef OR_BFP8
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_<false>(ckernel::sfpu::orz_rne_bf16_in_place<false>, 0,
                                                             static_cast<int>(VectorMode::RC))));
            MATH((_llk_math_eltwise_unary_sfpu_params_<false>(ckernel::sfpu::orz_rne_bf16_in_place<false>, 1,
                                                             static_cast<int>(VectorMode::RC))));
#endif
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            pack_tile(1, cb_out);
#if OR_STATS
            cb_reserve_back(4, 2);
            pack_tile(0, 4);
            pack_tile(1, 4);
            cb_push_back(4, 2);
#endif
            tile_regs_release();
#if OR_STATS
            if ((p + k + 1) % KT == KT - 1) forward_stats(cb_i, cb_j, cb_out);
#endif
        }
#endif
        for (; k < n; ++k) {
            const uint32_t bj = (p + k) / RUN;
            if (bj != have) {
                if (have != 0xFFFFFFFF) {
                    cb_pop_front(cb_i, KT);
                }
                cb_wait_front(cb_i, KT);
                have = bj;
            }
            tile_regs_acquire();
            copy_tile_to_dst_init_short_with_dt(cb_i, cb_z);
            copy_tile(cb_z, k, 0);
            reconfig_data_format(cb_i, cb_j);
#if !(OR_DM & 32)
            mul_bcast_rows_init_short(cb_i, cb_j);
            mul_tiles_bcast_rows(cb_i, cb_j, (p + k) % KT, k, 1);
            add_binary_tile_init();
#ifndef OR_BF16
            add_binary_tile(0, 1, 2);
#endif
            add_binary_tile(0, 1, 0);
#ifndef OR_BFP8
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_<false>(ckernel::sfpu::orz_rne_bf16_in_place<false>, 0,
                                                             static_cast<int>(VectorMode::RC))));
#endif
#endif
            tile_regs_commit();
            tile_regs_wait();
#ifdef OR_BF16
            pack_tile(0, cb_out);
#if OR_STATS
            cb_reserve_back(4, 1);
            pack_tile(0, 4);
            cb_push_back(4, 1);
#endif
#else
            pack_reconfig_data_format(cb_out);
            pack_tile(2, cb_out);
            pack_reconfig_data_format(cb_lo);
            pack_tile(0, cb_lo);
#if OR_STATS
            cb_reserve_back(4, 1);
            pack_tile(0, 4);
            cb_push_back(4, 1);
#endif
#endif
            tile_regs_release();
#if OR_STATS
            if ((p + k) % KT == KT - 1) forward_stats(cb_i, cb_j, cb_out);
#endif
        }
        cb_pop_front(cb_z, GRAN);
        cb_pop_front(cb_j, GRAN);
        cb_push_back(cb_out, GRAN);
#ifndef OR_BF16
        cb_push_back(cb_lo, GRAN);
#endif
    }
    if (have != 0xFFFFFFFF) {
        cb_pop_front(cb_i, KT);
    }
}
