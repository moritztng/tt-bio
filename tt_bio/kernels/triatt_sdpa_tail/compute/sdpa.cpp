// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Triangle-attention SDPA with fused gated out-projection + residual (`sdpa_tail`).
//
// Each core owns one (batch_range, head h, q_chunk) as in triatt_sdpa, with GATE_EPILOGUE enabled so
// NORM multiplies by sigmoid(g) in the same DST acquire and writes y_local = o * sigmoid(g) into cb_out (c_16).
// On Blackhole under bf16 DST (`TAIL_STREAMING == 4`), sdpa_tail_v4_step runs a zero-reconfig,
// 100%-overlapped pipeline:
//   1. QK(nb) with SrcB mask seed + mm_no_mop + blocked pack.
//   2. run_wo_resid(nb - 2) (zero dataflow wait: AG(nb - 2) + z_in(nb - 2) landed two rows earlier).
//   3. GATE(nb - 1, 0..G-1) on TRISC_PACK SFPU overlapped with MAX(nb) on TRISC_MATH FPU.
//   4. SUBEXP(nb) with M + (sbw - M) MATH/PACK SFPU split + overlapped blocked QKT pack and L1-acc sumpack.
//   5. GATE(nb - 1, G..2G-1) on TRISC_PACK SFPU overlapped with PV(nb) on TRISC_MATH FPU.
//   6. Single-acquire RSUM(nb) on TRISC_MATH + RECIP(nb) on TRISC_PACK overlapped with QK(nb + 1).
// All other configurations (Wormhole, fp32 DST, small S where Sq_chunk_t != 2*G) fall back to sdpa_standard.

#include <cstdint>

#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "../../trimul_gin_moved/sigmoid_poly.hpp"
#if defined(GATE_PACK_THREAD) && defined(TRISC_PACK)
#include "llk_math_eltwise_unary_sfpu_silu.h"
#include "sfpu/ckernel_sfpu_rsqrt_compat.h"
#endif
#include "../../triatt_sdpa/compute/compute_common.hpp"
#if defined(TAIL_STREAMING) && (TAIL_STREAMING >= 4)
#include "../../triatt_sdpa/compute/compute_streaming.hpp"
#endif

#ifndef TAIL_ABL
#define TAIL_ABL 0
#endif
#ifndef TAIL_STREAMING
#define TAIL_STREAMING 0
#endif
#ifndef SUBEXP_MATH_TILES
#define SUBEXP_MATH_TILES 6
#endif
#ifndef TAIL_MATH_APPROX
#define TAIL_MATH_APPROX 1
#endif
#ifndef V5_NO_L1ACC_SUM
#define V5_NO_L1ACC_SUM 0
#endif

#if defined(ARCH_BLACKHOLE) && defined(PERSISTENT_MASK) && defined(QK_MASK_PRELOAD) && defined(QK_SEED_SRCB) && \
    defined(TRIATT_STREAMING) && (TAIL_STREAMING >= 4)
#ifdef TRISC_PACK
template <uint32_t Sq_chunk_t>
inline void st_v4_pack_recip_block() {
    using namespace ckernel;
    const uint32_t base = get_dest_buffer_base();
    for (uint32_t j = 0; j < Sq_chunk_t; ++j) {
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, (j << 6) + base);
        TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::CFGEXU);
#pragma GCC unroll 0
        for (int face = 0; face < 2; ++face) {
            constexpr bool recip_approx = (TAIL_MATH_APPROX != 0);
            for (int d = 0; d < 4; ++d) {
                sfpi::vFloat in = sfpi::dst_reg[0];
                sfpi::vFloat out = ckernel::sfpu::_reciprocal_compat_<recip_approx ? 2 : 3>(in);
                if constexpr (DST_ACCUM_MODE || recip_approx) {
                    sfpi::dst_reg[0] = out;
                } else {
                    sfpi::dst_reg[0] = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(out, 0));
                }
                sfpi::dst_reg += 2;
            }
            math::inc_dst_addr<8>();
            math::inc_dst_addr<8>();
            math::inc_dst_addr<8>();
            math::inc_dst_addr<8>();
        }
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
        math::clear_dst_reg_addr();
    }
}
#endif
#ifdef TRISC_MATH
inline void st_v4_math_exp_replay_init() {
    using namespace ckernel;
    // 32-inst fast_and_approx exp replay in TRISC_MATH slots 0..31 (Stage 4 PV calls mm_no_mop_init_short after).
    load_replay_buf(0, 32, [] {
        TTI_SFPLOADMACRO(0, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPLOADMACRO(1, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPLOADMACRO(2, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG0, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPLOADMACRO(3, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPLOADMACRO(0, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPLOADMACRO(1, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPLOADMACRO(2, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG0, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPLOADMACRO(3, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPLOADMACRO(0, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPLOADMACRO(1, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPLOADMACRO(2, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG0, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPLOADMACRO(3, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPLOADMACRO(0, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPLOADMACRO(1, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPLOADMACRO(2, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG0, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPLOADMACRO(3, 0, ADDR_MOD_7, 0);
        TTI_SFPSHFT2(p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LREG4, 5);
    });
}
inline void st_v4_math_exp_addrmod_init() {
    using namespace ckernel;
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }.set(ADDR_MOD_7);
}
inline void st_v4_math_exp_run_range(uint32_t j_start, uint32_t j_end) {
    using namespace ckernel;
    TTI_STALLWAIT(p_stall::STALL_SFPU | p_stall::STALL_CFG, p_stall::MATH);
    // sub_tiles_bcast_cols_custom overwrites ADDR_MOD_7 (.dest.incr = 8) on every call;
    // restore .dest.incr = 2 before running SFPLOADMACRO replay.
    st_v4_math_exp_addrmod_init();
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    for (uint32_t j = j_start; j < j_end; ++j) {
        if (j > j_start) {
            TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
        }
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(j);
        TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::CFGEXU);
        lltt::replay(0, 32);
        lltt::replay(0, 32);
        TTI_SFPNOP;
        TTI_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPNOP;
        TTI_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, 5);
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    }
    // Stall SYNC (as well as CFG) on WAIT_SFPU so tile_regs_commit()'s SEMPOST(MATH_PACK)
    // cannot fire before TRISC_MATH's final EXP tile finishes in SFPU.
    TTI_STALLWAIT(p_stall::STALL_CFG | p_stall::STALL_SYNC, p_stall::WAIT_SFPU);
    math::clear_dst_reg_addr();
}
#endif

template <
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t DHt,
    uint32_t vDHt,
    uint32_t scale_fp32,
    uint32_t qkt_subblock_w,
    bool uniform_dataformat,
    uint32_t cb_q_in,
    uint32_t cb_kt_in,
    uint32_t cb_v_in,
    uint32_t cb_qkt_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_col_identity,
    uint32_t cb_gate_in,
    uint32_t cb_normalized_out,
    uint32_t cb_mask_in,
    typename WoFn>
void sdpa_tail_v4_step(
    const uint32_t cb_out_im_B,
    const uint32_t cb_max_B,
    const uint32_t cb_sum_prev,
    const uint32_t cb_sum_cur,
    const bool has_prev_gate,
    const bool has_wo_prev2,
    WoFn&& run_wo_resid) {
    constexpr uint32_t sbw = qkt_subblock_w;
    constexpr uint32_t kt_blocks = Sk_chunk_t / sbw;
    constexpr uint32_t G = GATE_GRANULARITY;
    static_assert(vDHt == 1 && Sq_chunk_t == 2 * G, "sdpa_tail_v4 requires vDHt == 1 and Sq_chunk_t == 2*G");
    constexpr uint32_t M = (SUBEXP_MATH_TILES > 0 && SUBEXP_MATH_TILES <= sbw) ? SUBEXP_MATH_TILES : (sbw >> 1);
    constexpr uint32_t P = sbw - M;

    // ===== Stage 1: QK^T + SrcB mask seed =====
    cb_reserve_back(cb_qkt_im, Sq_chunk_t * Sk_chunk_t);
    cb_wait_front(cb_kt_in, DHt * Sk_chunk_t);
    if constexpr (!uniform_dataformat) {
        reconfig_data_format(cb_kt_in, cb_q_in);
    }
    mm_no_mop_init_short(cb_q_in, cb_kt_in, true, sbw, 1, DHt);
    MATH((seed_addrmod_init()));
#if SEED_REPLAY_MOVES
    MATH((seed_replay_init()));
#endif
    PACK((llk_pack_mop_config<false, false, false>(cb_qkt_im, sbw)));
    for (uint32_t q = 0; q < Sq_chunk_t; ++q) {
        cb_wait_front(cb_q_in, (q + 1) * DHt);
        for (uint32_t kt = 0; kt < kt_blocks; ++kt) {
            const uint32_t mask_off = q * Sk_chunk_t + kt * sbw;
            tile_regs_acquire();
#if SEED_STEP_TILES
            UNPACK((seed_unpack_srcb_row(cb_mask_in, mask_off, sbw)));
            for (uint32_t c = 0; c < sbw; ++c) {
                MATH((seed_srcb_to_dst(c)));
            }
#else
            for (uint32_t c = 0; c < sbw; ++c) {
                UNPACK((seed_unpack_srcb(cb_mask_in, mask_off + c)));
                MATH((seed_srcb_to_dst(c)));
            }
#endif
            for (uint32_t inner = 0; inner < DHt; ++inner) {
                matmul_block_no_mop(
                    cb_q_in, cb_kt_in, q * DHt + inner, kt * sbw + inner * Sk_chunk_t, 0, true, sbw, 1, DHt);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_qkt_im, mask_off);
            tile_regs_release();
        }
    }
    PACK((llk_pack_mop_config<false, false, false>(cb_qkt_im, 1)));
    cb_push_back(cb_qkt_im, Sq_chunk_t * Sk_chunk_t);
    cb_pop_front(cb_kt_in, DHt * Sk_chunk_t);
    cb_pop_front(cb_q_in, Sq_chunk_t * DHt);

    // ===== Stage 1b: Wo + residual for row (nb - 2) =====
    if (has_wo_prev2) {
        run_wo_resid();
    }

    // ===== Stage 2: GATE(nb - 1, 0..G-1) on PACK || MAX(nb) on MATH =====
    if (has_prev_gate) {
        cb_wait_front(cb_out_im_B, Sq_chunk_t);
        cb_wait_front(cb_sum_prev, Sq_chunk_t);
        cb_wait_front(cb_gate_in, Sq_chunk_t);
        cb_reserve_back(cb_normalized_out, Sq_chunk_t);
        if constexpr (!uniform_dataformat) {
            reconfig_data_format(cb_out_im_B, cb_sum_prev);
        }
        tile_regs_acquire();
        mul_bcast_cols_init_short(cb_out_im_B, cb_sum_prev);
        for (uint32_t j = 0; j < G; ++j) {
            mul_tiles_bcast_cols(cb_out_im_B, cb_sum_prev, j, j, j);
        }
        reconfig_data_format_srca(cb_out_im_B, cb_gate_in);
        copy_tile_to_dst_init_short(cb_gate_in);
        for (uint32_t j = 0; j < G; ++j) {
            copy_tile(cb_gate_in, j, G + j);
        }
        reconfig_data_format_srca(cb_gate_in, cb_out_im_B);
        tile_regs_commit();

        PACK(TTI_SEMWAIT(
            p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
            semaphore::t6_sem(semaphore::MATH_PACK),
            p_stall::STALL_ON_ZERO));
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
        gate_poly_tile_pack_nostall<GATE_POLY, G, true>(0);
        for (uint32_t j = 1; j < G; ++j) {
            gate_poly_tile_pack_nostall<GATE_POLY, G, false>(j);
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        for (uint32_t j = 0; j < G; ++j) {
            pack_tile<true>(j, cb_normalized_out, j);
        }
        tile_regs_release();
    }

    cb_wait_front(cb_qkt_im, Sq_chunk_t * Sk_chunk_t);
    cb_reserve_back(cb_max_B, Sq_chunk_t);
    if constexpr (!uniform_dataformat) {
        if (!has_prev_gate) {
            reconfig_data_format(cb_qkt_im, cb_identity_scale_in);
        }
    }
    tile_regs_acquire();
    reduce_block_max_row_init<Sk_chunk_t>();
    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
        reduce_block_max_row<Sk_chunk_t>(cb_qkt_im, cb_identity_scale_in, r * Sk_chunk_t, r);
    }
    reduce_block_max_row_uninit(cb_qkt_im);
    // Reset SFPU handoff semaphore BEFORE MAX commits so PACK's post below is strictly after SEMINIT.
    MATH(TTI_SEMINIT(1, 0, semaphore::t6_sem(semaphore::UNPACK_OPERAND_SYNC)));
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
        pack_tile<true>(r, cb_max_B, r);
    }
    tile_regs_release();
    cb_push_back(cb_max_B, Sq_chunk_t);

    // ===== Stage 3: SUBEXP with M + (sbw - M) MATH/PACK SFPU split + overlapped PACK_QKT / SUMPACK =====
    cb_wait_front(cb_max_B, Sq_chunk_t);
#if V5_NO_L1ACC_SUM == 0
    cb_reserve_back(cb_sum_cur, Sq_chunk_t);
#endif
    // PACK initializes shared SFPU constants + PACK replay/addrmod, then hands SFPU to MATH.
    exp_packthread_tile_init<true, true, scale_fp32, InputClamping::None>();
    PACK((st_pack_exp_addrmod_init()));
    PACK(TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D));
    PACK((llk_pack_relu_config(ReluType::ZERO_RELU)));
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK | p_stall::STALL_SYNC, p_stall::WAIT_SFPU));
    PACK((t6_semaphore_post<p_stall::NONE>(semaphore::UNPACK_OPERAND_SYNC)));

    if constexpr (!uniform_dataformat) {
        reconfig_data_format(cb_qkt_im, cb_max_B);
    }
    sub_bcast_cols_init_short_custom(cb_qkt_im, cb_max_B, sbw);
    MATH((st_v4_math_exp_replay_init()));

    if constexpr (P == 0) {
        MATH(TTI_SEMWAIT(
            p_stall::STALL_SFPU | p_stall::STALL_SYNC,
            semaphore::t6_sem(semaphore::UNPACK_OPERAND_SYNC),
            p_stall::STALL_ON_ZERO));
        MATH(TTI_SEMGET(semaphore::t6_sem(semaphore::UNPACK_OPERAND_SYNC)));
        for (uint32_t q = 0; q < Sq_chunk_t; ++q) {
            for (uint32_t kt = 0; kt < kt_blocks; ++kt) {
                const uint32_t out_base = q * Sk_chunk_t + kt * sbw;
                tile_regs_acquire();
                sub_tiles_bcast_cols_custom(cb_qkt_im, cb_max_B, out_base, q, 0, sbw);
                MATH((st_v4_math_exp_run_range(0, sbw)));
                tile_regs_commit();

                tile_regs_wait();
                PACK((llk_pack_mop_config<false, false, false>(cb_qkt_im, sbw)));
                pack_tile<true>(0, cb_qkt_im, out_base);
#if V5_NO_L1ACC_SUM == 0
                PACK((llk_pack_mop_config<false, false, false>(cb_sum_cur, 1)));
                PACK((llk_pack_reconfig_l1_acc(kt > 0 ? 1 : 0)));
#pragma GCC unroll 1
                for (uint32_t j = 0; j < sbw; ++j) {
                    pack_tile<true>(j, cb_sum_cur, q);
                    if (kt == 0 && j == 0) {
                        PACK((llk_pack_reconfig_l1_acc(1)));
                    }
                }
                PACK((llk_pack_reconfig_l1_acc(0)));
#endif
                tile_regs_release();
            }
        }
    } else {
        for (uint32_t q = 0; q < Sq_chunk_t; ++q) {
            for (uint32_t kt = 0; kt < kt_blocks; ++kt) {
                const uint32_t out_base = q * Sk_chunk_t + kt * sbw;
                tile_regs_acquire();
                // FPU SUB(0..sbw-1) overlaps with PACK's EXP_{prev}(M..sbw-1).
                sub_tiles_bcast_cols_custom(cb_qkt_im, cb_max_B, out_base, q, 0, sbw);
                // Take SFPU from PACK and run EXP(0..M-1) while PACK drains blocked QKT + SUMPACK.
                MATH(TTI_SEMWAIT(
                    p_stall::STALL_SFPU | p_stall::STALL_SYNC,
                    semaphore::t6_sem(semaphore::UNPACK_OPERAND_SYNC),
                    p_stall::STALL_ON_ZERO));
                MATH(TTI_SEMGET(semaphore::t6_sem(semaphore::UNPACK_OPERAND_SYNC)));
                MATH((st_v4_math_exp_run_range(0, M)));
                tile_regs_commit();

                // PACK: wait for MATH SUB+EXP(0..M-1), run EXP(M..sbw-1) (overlapped with MATH's next SUB),
                // release SFPU immediately back to MATH, then 1x blocked QKT pack (+ optional sbw sumpacks).
                PACK((st_pack_wait_for_math_sfpu()));
                PACK((st_pack_exp_run_range(M, sbw)));
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK | p_stall::STALL_SYNC, p_stall::WAIT_SFPU));
                PACK((t6_semaphore_post<p_stall::NONE>(semaphore::UNPACK_OPERAND_SYNC)));
                PACK((llk_pack_mop_config<false, false, false>(cb_qkt_im, sbw)));
                pack_tile<true>(0, cb_qkt_im, out_base);
#if V5_NO_L1ACC_SUM == 0
                PACK((llk_pack_mop_config<false, false, false>(cb_sum_cur, 1)));
                PACK((llk_pack_reconfig_l1_acc(kt > 0 ? 1 : 0)));
#pragma GCC unroll 1
                for (uint32_t j = 0; j < sbw; ++j) {
                    pack_tile<true>(j, cb_sum_cur, q);
                    if (kt == 0 && j == 0) {
                        PACK((llk_pack_reconfig_l1_acc(1)));
                    }
                }
                PACK((llk_pack_reconfig_l1_acc(0)));
#endif
                tile_regs_release();
            }
        }
        // Drain final SFPU token from PACK so UNPACK_OPERAND_SYNC returns to 0 before RECIP/GATE.
        MATH(TTI_SEMWAIT(
            p_stall::STALL_SFPU | p_stall::STALL_SYNC,
            semaphore::t6_sem(semaphore::UNPACK_OPERAND_SYNC),
            p_stall::STALL_ON_ZERO));
        MATH(TTI_SEMGET(semaphore::t6_sem(semaphore::UNPACK_OPERAND_SYNC)));
    }
    PACK((llk_pack_relu_config(ReluType::NO_RELU)));
    PACK((llk_pack_mop_config<false, false, false>(cb_qkt_im, 1)));
    // Restore TRISC_PACK ADDR_MOD_7 (.dest.incr = 0) for GATE_PACK_THREAD.
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));
#if V5_NO_L1ACC_SUM == 0
    cb_push_back(cb_sum_cur, Sq_chunk_t);
#else
    cb_reserve_back(cb_sum_cur, Sq_chunk_t);
    cb_push_back(cb_sum_cur, Sq_chunk_t);
#endif
    cb_pop_front(cb_max_B, Sq_chunk_t);

    // ===== Stage 4: GATE(nb - 1, G..2G-1) on PACK || PV(nb) on MATH =====
    if (has_prev_gate) {
        if constexpr (!uniform_dataformat) {
            reconfig_data_format(cb_out_im_B, cb_sum_prev);
        }
        tile_regs_acquire();
        mul_bcast_cols_init_short(cb_out_im_B, cb_sum_prev);
        for (uint32_t j = 0; j < G; ++j) {
            mul_tiles_bcast_cols(cb_out_im_B, cb_sum_prev, G + j, G + j, j);
        }
        reconfig_data_format_srca(cb_out_im_B, cb_gate_in);
        copy_tile_to_dst_init_short(cb_gate_in);
        for (uint32_t j = 0; j < G; ++j) {
            copy_tile(cb_gate_in, G + j, G + j);
        }
        reconfig_data_format_srca(cb_gate_in, cb_out_im_B);
        cb_pop_front(cb_out_im_B, Sq_chunk_t);
        cb_pop_front(cb_sum_prev, Sq_chunk_t);
        cb_pop_front(cb_gate_in, Sq_chunk_t);
        tile_regs_commit();

        PACK(TTI_SEMWAIT(
            p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
            semaphore::t6_sem(semaphore::MATH_PACK),
            p_stall::STALL_ON_ZERO));
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
        gate_poly_tile_pack_nostall<GATE_POLY, G, true>(0);
        for (uint32_t j = 1; j < G; ++j) {
            gate_poly_tile_pack_nostall<GATE_POLY, G, false>(j);
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        for (uint32_t j = 0; j < G; ++j) {
            pack_tile<true>(j, cb_normalized_out, G + j);
        }
        tile_regs_release();
        cb_push_back(cb_normalized_out, Sq_chunk_t);
    }

    cb_wait_front(cb_v_in, Sk_chunk_t * vDHt);
    cb_wait_front(cb_sum_cur, Sq_chunk_t);  // fences Stage 3's final cb_qkt_im packs in L1
#if V5_NO_L1ACC_SUM > 0
    cb_pop_front(cb_sum_cur, Sq_chunk_t);
#endif
    if constexpr (!uniform_dataformat) {
        reconfig_data_format(cb_v_in, cb_qkt_im);
    }
    mm_no_mop_init_short(cb_qkt_im, cb_v_in, false, vDHt, Sq_chunk_t, Sk_chunk_t);
    tile_regs_acquire();
    for (uint32_t k = 0; k < Sk_chunk_t; ++k) {
        matmul_block_no_mop(cb_qkt_im, cb_v_in, k, k * vDHt, 0, false, vDHt, Sq_chunk_t, Sk_chunk_t);
    }
    tile_regs_commit();
    // Reserve cb_out_im_B on PACK strictly AFTER GATE(4..7) finished and UNPACK popped cb_out_im_B(nb - 1).
    cb_reserve_back(cb_out_im_B, Sq_chunk_t * vDHt);
    tile_regs_wait();
    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
        pack_tile<true>(r, cb_out_im_B, r);
    }
    tile_regs_release();
    cb_push_back(cb_out_im_B, Sq_chunk_t * vDHt);
    cb_pop_front(cb_v_in, Sk_chunk_t * vDHt);
#if V5_NO_L1ACC_SUM == 0
    cb_pop_front(cb_qkt_im, Sq_chunk_t * Sk_chunk_t);
#endif

    // ===== Stage 5: Fused single-acquire RSUM (MATH) + RECIP (PACK, overlapped with QK(nb+1)) =====
#if V5_NO_L1ACC_SUM == 1
    if constexpr (!uniform_dataformat) {
        reconfig_data_format(cb_col_identity, cb_qkt_im);
    }
    mm_no_mop_init_short(cb_qkt_im, cb_col_identity, false, 1, Sq_chunk_t, Sk_chunk_t);
    tile_regs_acquire();
    for (uint32_t k = 0; k < Sk_chunk_t; ++k) {
        matmul_block_no_mop(cb_qkt_im, cb_col_identity, k, 0, 0, false, 1, Sq_chunk_t, Sk_chunk_t);
    }
    tile_regs_commit();
    cb_pop_front(cb_qkt_im, Sq_chunk_t * Sk_chunk_t);
    cb_reserve_back(cb_sum_cur, Sq_chunk_t);
#elif V5_NO_L1ACC_SUM == 2
    if constexpr (!uniform_dataformat) {
        reconfig_data_format(cb_qkt_im, cb_qkt_im);
    }
    add_tiles_init(cb_qkt_im, cb_qkt_im, true);
    tile_regs_acquire();
    for (uint32_t k = 0; k < Sk_chunk_t; k += 2) {
        uint32_t idx = k;
        for (uint32_t j = 0; j < Sq_chunk_t; ++j, idx += Sk_chunk_t) {
            add_tiles(cb_qkt_im, cb_qkt_im, idx, idx + 1, j);
        }
    }
    tile_regs_commit();
    cb_pop_front(cb_qkt_im, Sq_chunk_t * Sk_chunk_t);
    cb_reserve_back(cb_sum_cur, Sq_chunk_t);
    tile_regs_wait();
    for (uint32_t j = 0; j < Sq_chunk_t; ++j) {
        pack_tile<true>(j, cb_sum_cur, j);
    }
    tile_regs_release();
    cb_push_back(cb_sum_cur, Sq_chunk_t);
    cb_wait_front(cb_sum_cur, Sq_chunk_t);
    if constexpr (!uniform_dataformat) {
        reconfig_data_format(cb_col_identity, cb_sum_cur);
    }
    mm_no_mop_init_short(cb_sum_cur, cb_col_identity, false, 1, Sq_chunk_t, 1);
    tile_regs_acquire();
    matmul_block_no_mop(cb_sum_cur, cb_col_identity, 0, 0, 0, false, 1, Sq_chunk_t, 1);
    tile_regs_commit();
    cb_pop_front(cb_sum_cur, Sq_chunk_t);
    cb_reserve_back(cb_sum_cur, Sq_chunk_t);
#else
    if constexpr (!uniform_dataformat) {
        reconfig_data_format(cb_col_identity, cb_sum_cur);
    }
    mm_no_mop_init_short(cb_sum_cur, cb_col_identity, false, 1, Sq_chunk_t, 1);
    tile_regs_acquire();
    matmul_block_no_mop(cb_sum_cur, cb_col_identity, 0, 0, 0, false, 1, Sq_chunk_t, 1);
    tile_regs_commit();
    cb_pop_front(cb_sum_cur, Sq_chunk_t);
    cb_reserve_back(cb_sum_cur, Sq_chunk_t);
#endif
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
        semaphore::t6_sem(semaphore::MATH_PACK),
        p_stall::STALL_ON_ZERO));
    PACK((st_v4_pack_recip_block<Sq_chunk_t>()));
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    for (uint32_t j = 0; j < Sq_chunk_t; ++j) {
        pack_tile<true>(j, cb_sum_cur, j);
    }
    tile_regs_release();
    cb_push_back(cb_sum_cur, Sq_chunk_t);
}

template <
    uint32_t Sq_chunk_t,
    bool uniform_dataformat,
    uint32_t cb_gate_in,
    uint32_t cb_normalized_out>
void sdpa_tail_v4_gate_epilogue(const uint32_t cb_out_im_B, const uint32_t cb_sum_prev) {
    constexpr uint32_t G = GATE_GRANULARITY;
    cb_wait_front(cb_out_im_B, Sq_chunk_t);
    cb_wait_front(cb_sum_prev, Sq_chunk_t);
    cb_wait_front(cb_gate_in, Sq_chunk_t);
    cb_reserve_back(cb_normalized_out, Sq_chunk_t);
    for (uint32_t i = 0; i < Sq_chunk_t; i += G) {
        if constexpr (!uniform_dataformat) {
            reconfig_data_format(cb_out_im_B, cb_sum_prev);
        }
        tile_regs_acquire();
        mul_bcast_cols_init_short(cb_out_im_B, cb_sum_prev);
        for (uint32_t j = 0; j < G; ++j) {
            mul_tiles_bcast_cols(cb_out_im_B, cb_sum_prev, i + j, i + j, j);
        }
        reconfig_data_format_srca(cb_out_im_B, cb_gate_in);
        copy_tile_to_dst_init_short(cb_gate_in);
        for (uint32_t j = 0; j < G; ++j) {
            copy_tile(cb_gate_in, i + j, G + j);
        }
        reconfig_data_format_srca(cb_gate_in, cb_out_im_B);
        tile_regs_commit();
        PACK(TTI_SEMWAIT(
            p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
            semaphore::t6_sem(semaphore::MATH_PACK),
            p_stall::STALL_ON_ZERO));
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
        gate_poly_tile_pack_nostall<GATE_POLY, G, true>(0);
        for (uint32_t j = 1; j < G; ++j) {
            gate_poly_tile_pack_nostall<GATE_POLY, G, false>(j);
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        for (uint32_t j = 0; j < G; ++j) {
            pack_tile<true>(j, cb_normalized_out, i + j);
        }
        tile_regs_release();
    }
    cb_pop_front(cb_out_im_B, Sq_chunk_t);
    cb_pop_front(cb_sum_prev, Sq_chunk_t);
    cb_pop_front(cb_gate_in, Sq_chunk_t);
    cb_push_back(cb_normalized_out, Sq_chunk_t);
}

#if TAIL_STREAMING == 5
// v5: row-pipelined QK(q, kt) on TRISC_MATH overlapped 100% with EXP(q-1, kt) + pack(P) + sumpack on TRISC_PACK.
// Zero SFPU handoff semaphores when M == 0 (TRISC_PACK owns SFPU continuously; TRISC_MATH runs FPU only).
template <
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t DHt,
    uint32_t vDHt,
    uint32_t scale_fp32,
    uint32_t qkt_subblock_w,
    bool uniform_dataformat,
    uint32_t cb_q_in,
    uint32_t cb_kt_in,
    uint32_t cb_v_in,
    uint32_t cb_qkt_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_col_identity,
    uint32_t cb_gate_in,
    uint32_t cb_normalized_out,
    uint32_t cb_mask_in,
    uint32_t cb_fence,
    typename WoFn>
void sdpa_tail_v5_step(
    const uint32_t cb_out_im_B,
    const uint32_t cb_max_B,
    const uint32_t cb_sum_prev,
    const uint32_t cb_sum_cur,
    const bool has_prev_gate,
    const bool has_wo_prev2,
    WoFn&& run_wo_resid) {
    constexpr uint32_t sbw = qkt_subblock_w;
    constexpr uint32_t kt_blocks = Sk_chunk_t / sbw;
    constexpr uint32_t G = GATE_GRANULARITY;
    static_assert(vDHt == 1 && Sq_chunk_t == 2 * G, "sdpa_tail_v5 requires vDHt == 1 and Sq_chunk_t == 2*G");

    auto run_qk_block = [&](const uint32_t q, const uint32_t kt, const bool fence_row) {
        const uint32_t mask_off = q * Sk_chunk_t + kt * sbw;
        tile_regs_acquire();
#if SEED_STEP_TILES
        UNPACK((seed_unpack_srcb_row(cb_mask_in, mask_off, sbw)));
        for (uint32_t c = 0; c < sbw; ++c) {
            MATH((seed_srcb_to_dst(c)));
        }
#else
        for (uint32_t c = 0; c < sbw; ++c) {
            UNPACK((seed_unpack_srcb(cb_mask_in, mask_off + c)));
            MATH((seed_srcb_to_dst(c)));
        }
#endif
        for (uint32_t inner = 0; inner < DHt; ++inner) {
            matmul_block_no_mop(
                cb_q_in, cb_kt_in, q * DHt + inner, kt * sbw + inner * Sk_chunk_t, 0, true, sbw, 1, DHt);
        }
        tile_regs_commit();
        tile_regs_wait();
        PACK((llk_pack_mop_config<false, false, false>(cb_qkt_im, sbw)));
        pack_tile<true>(0, cb_qkt_im, mask_off);
        if (fence_row) {
            PACK(TTI_STALLWAIT(p_stall::STALL_TDMA, p_stall::PACK));
            cb_reserve_back(cb_fence, 1);
            cb_push_back(cb_fence, 1);
        }
        tile_regs_release();
    };

    auto run_max_row = [&](const uint32_t q) {
        cb_wait_front(cb_fence, 1);
        cb_pop_front(cb_fence, 1);
        cb_reserve_back(cb_max_B, 1);
        if constexpr (!uniform_dataformat) {
            reconfig_data_format(cb_qkt_im, cb_identity_scale_in);
        }
        tile_regs_acquire();
        reduce_block_max_row_init<Sk_chunk_t>();
        reduce_block_max_row<Sk_chunk_t>(cb_qkt_im, cb_identity_scale_in, q * Sk_chunk_t, 0);
        reduce_block_max_row_uninit(cb_qkt_im);
        tile_regs_commit();
        tile_regs_wait();
        PACK((llk_pack_mop_config<false, false, false>(cb_max_B, 1)));
        pack_tile(0, cb_max_B);
        tile_regs_release();
        cb_push_back(cb_max_B, 1);
    };

    auto pack_exp_sum = [&](const uint32_t q, const uint32_t kt) {
        const uint32_t out_base = q * Sk_chunk_t + kt * sbw;
        PACK((st_pack_wait_for_math_sfpu()));
        PACK((st_pack_exp_run_range(0, sbw)));
        PACK((llk_pack_relu_config(ReluType::ZERO_RELU)));
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        PACK((llk_pack_mop_config<false, false, false>(cb_qkt_im, sbw)));
        pack_tile<true>(0, cb_qkt_im, out_base);
#if V5_NO_L1ACC_SUM == 0
        PACK((llk_pack_mop_config<false, false, false>(cb_sum_cur, 1)));
        PACK((llk_pack_reconfig_l1_acc(kt > 0 ? 1 : 0)));
#pragma GCC unroll 1
        for (uint32_t j = 0; j < sbw; ++j) {
            pack_tile<true>(j, cb_sum_cur, q);
            if (kt == 0 && j == 0) {
                PACK((llk_pack_reconfig_l1_acc(1)));
            }
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
#endif
        PACK((llk_pack_relu_config(ReluType::NO_RELU)));
        tile_regs_release();
    };

    // ===== Prologue: QK(q=0), Wo(nb-2), GATE0(nb-1) || MAX(q=0) =====
    cb_reserve_back(cb_qkt_im, Sq_chunk_t * Sk_chunk_t);
#if V5_NO_L1ACC_SUM == 0
    cb_reserve_back(cb_sum_cur, Sq_chunk_t);
#endif
    cb_wait_front(cb_kt_in, DHt * Sk_chunk_t);
    cb_wait_front(cb_q_in, DHt);
    if constexpr (!uniform_dataformat) {
        reconfig_data_format(cb_kt_in, cb_q_in);
    }
    mm_no_mop_init_short(cb_q_in, cb_kt_in, true, sbw, 1, DHt);
    MATH((seed_addrmod_init()));
#if SEED_REPLAY_MOVES
    MATH((seed_replay_init()));
#endif
    for (uint32_t kt = 0; kt < kt_blocks; ++kt) {
        run_qk_block(0, kt, kt + 1 == kt_blocks);
    }
    PACK((llk_pack_mop_config<false, false, false>(cb_qkt_im, 1)));

    if (has_wo_prev2) {
        run_wo_resid();
    }

    if (has_prev_gate) {
        cb_wait_front(cb_out_im_B, Sq_chunk_t);
        cb_wait_front(cb_sum_prev, Sq_chunk_t);
        cb_wait_front(cb_gate_in, Sq_chunk_t);
        cb_reserve_back(cb_normalized_out, Sq_chunk_t);
        if constexpr (!uniform_dataformat) {
            reconfig_data_format(cb_out_im_B, cb_sum_prev);
        }
        tile_regs_acquire();
        mul_bcast_cols_init_short(cb_out_im_B, cb_sum_prev);
        for (uint32_t j = 0; j < G; ++j) {
            mul_tiles_bcast_cols(cb_out_im_B, cb_sum_prev, j, j, j);
        }
        reconfig_data_format_srca(cb_out_im_B, cb_gate_in);
        copy_tile_to_dst_init_short(cb_gate_in);
        for (uint32_t j = 0; j < G; ++j) {
            copy_tile(cb_gate_in, j, G + j);
        }
        reconfig_data_format_srca(cb_gate_in, cb_out_im_B);
        tile_regs_commit();

        PACK(TTI_SEMWAIT(
            p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
            semaphore::t6_sem(semaphore::MATH_PACK),
            p_stall::STALL_ON_ZERO));
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
        gate_poly_tile_pack_nostall<GATE_POLY, G, true>(0);
        for (uint32_t j = 1; j < G; ++j) {
            gate_poly_tile_pack_nostall<GATE_POLY, G, false>(j);
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        for (uint32_t j = 0; j < G; ++j) {
            pack_tile<true>(j, cb_normalized_out, j);
        }
        tile_regs_release();
    }

    run_max_row(0);

    // Program EXP SFPU once on TRISC_PACK for all q = 0..Sq_chunk_t-1.
    exp_packthread_tile_init<true, true, scale_fp32, InputClamping::None>();
    PACK((st_pack_exp_addrmod_init()));
    PACK(TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D));

    // ===== Steady-state: SUB(q-1, kt) -> PACK EXP(q-1, kt) || MATH QK(q, kt), then MAX(q) =====
    for (uint32_t q = 1; q < Sq_chunk_t; ++q) {
        cb_wait_front(cb_max_B, q);
        cb_wait_front(cb_q_in, (q + 1) * DHt);
        for (uint32_t kt = 0; kt < kt_blocks; ++kt) {
            const uint32_t sub_base = (q - 1) * Sk_chunk_t + kt * sbw;
            if constexpr (!uniform_dataformat) {
                reconfig_data_format(cb_qkt_im, cb_max_B);
            }
            sub_bcast_cols_init_short_custom(cb_qkt_im, cb_max_B, sbw);
            tile_regs_acquire();
            sub_tiles_bcast_cols_custom(cb_qkt_im, cb_max_B, sub_base, q - 1, 0, sbw);
            tile_regs_commit();
            // PACK immediately takes DST_half_0 for EXP(q-1, kt) + pack(P) (+ optional sumpack)
            // while MATH immediately acquires DST_half_1 for QK(q, kt) (100% FPU || SFPU overlap).
            pack_exp_sum(q - 1, kt);

            if constexpr (!uniform_dataformat) {
                reconfig_data_format(cb_kt_in, cb_q_in);
            }
            if (kt == 0) {
                // run_max_row(q-1) overwrote TRISC_MATH replay slots 0..14 and matmul config; restore once per row.
                mm_no_mop_init_short(cb_q_in, cb_kt_in, true, sbw, 1, DHt);
#if SEED_REPLAY_MOVES
                MATH((seed_replay_init()));
#endif
            } else {
                mm_no_mop_reinit_after_sub(cb_q_in, cb_kt_in, true, sbw, 1, DHt);
            }
            MATH((seed_addrmod_init()));
            run_qk_block(q, kt, kt + 1 == kt_blocks);
        }
        run_max_row(q);
    }
    cb_pop_front(cb_kt_in, DHt * Sk_chunk_t);
    cb_pop_front(cb_q_in, Sq_chunk_t * DHt);

    // ===== Epilogue: drain last row q = Sq_chunk_t - 1 =====
    cb_wait_front(cb_max_B, Sq_chunk_t);
    if constexpr (!uniform_dataformat) {
        reconfig_data_format(cb_qkt_im, cb_max_B);
    }
    sub_bcast_cols_init_short_custom(cb_qkt_im, cb_max_B, sbw);
    for (uint32_t kt = 0; kt < kt_blocks; ++kt) {
        const uint32_t sub_base = (Sq_chunk_t - 1) * Sk_chunk_t + kt * sbw;
        tile_regs_acquire();
        sub_tiles_bcast_cols_custom(cb_qkt_im, cb_max_B, sub_base, Sq_chunk_t - 1, 0, sbw);
        tile_regs_commit();
        pack_exp_sum(Sq_chunk_t - 1, kt);
    }
    PACK((llk_pack_mop_config<false, false, false>(cb_qkt_im, 1)));
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));
    cb_push_back(cb_qkt_im, Sq_chunk_t * Sk_chunk_t);
#if V5_NO_L1ACC_SUM == 0
    cb_push_back(cb_sum_cur, Sq_chunk_t);
#endif
    cb_pop_front(cb_max_B, Sq_chunk_t);

    // ===== Stage 4: GATE(nb - 1, G..2G-1) on PACK || PV(nb) on MATH =====
    if (has_prev_gate) {
        if constexpr (!uniform_dataformat) {
            reconfig_data_format(cb_out_im_B, cb_sum_prev);
        }
        tile_regs_acquire();
        mul_bcast_cols_init_short(cb_out_im_B, cb_sum_prev);
        for (uint32_t j = 0; j < G; ++j) {
            mul_tiles_bcast_cols(cb_out_im_B, cb_sum_prev, G + j, G + j, j);
        }
        reconfig_data_format_srca(cb_out_im_B, cb_gate_in);
        copy_tile_to_dst_init_short(cb_gate_in);
        for (uint32_t j = 0; j < G; ++j) {
            copy_tile(cb_gate_in, G + j, G + j);
        }
        reconfig_data_format_srca(cb_gate_in, cb_out_im_B);
        cb_pop_front(cb_out_im_B, Sq_chunk_t);
        cb_pop_front(cb_sum_prev, Sq_chunk_t);
        cb_pop_front(cb_gate_in, Sq_chunk_t);
        tile_regs_commit();

        PACK(TTI_SEMWAIT(
            p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
            semaphore::t6_sem(semaphore::MATH_PACK),
            p_stall::STALL_ON_ZERO));
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
        gate_poly_tile_pack_nostall<GATE_POLY, G, true>(0);
        for (uint32_t j = 1; j < G; ++j) {
            gate_poly_tile_pack_nostall<GATE_POLY, G, false>(j);
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        for (uint32_t j = 0; j < G; ++j) {
            pack_tile<true>(j, cb_normalized_out, G + j);
        }
        tile_regs_release();
        cb_push_back(cb_normalized_out, Sq_chunk_t);
    }

    cb_wait_front(cb_v_in, Sk_chunk_t * vDHt);
    cb_wait_front(cb_qkt_im, Sq_chunk_t * Sk_chunk_t);
#if V5_NO_L1ACC_SUM == 0
    cb_wait_front(cb_sum_cur, Sq_chunk_t);
#endif
    if constexpr (!uniform_dataformat) {
        reconfig_data_format(cb_v_in, cb_qkt_im);
    }
    mm_no_mop_init_short(cb_qkt_im, cb_v_in, false, vDHt, Sq_chunk_t, Sk_chunk_t);
    tile_regs_acquire();
    for (uint32_t k = 0; k < Sk_chunk_t; ++k) {
        matmul_block_no_mop(cb_qkt_im, cb_v_in, k, k * vDHt, 0, false, vDHt, Sq_chunk_t, Sk_chunk_t);
    }
    tile_regs_commit();
    cb_reserve_back(cb_out_im_B, Sq_chunk_t * vDHt);
    tile_regs_wait();
    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
        pack_tile<true>(r, cb_out_im_B, r);
    }
    tile_regs_release();
    cb_push_back(cb_out_im_B, Sq_chunk_t * vDHt);
    cb_pop_front(cb_v_in, Sk_chunk_t * vDHt);
#if V5_NO_L1ACC_SUM == 0
    cb_pop_front(cb_qkt_im, Sq_chunk_t * Sk_chunk_t);
#endif

    // ===== Stage 5: RSUM (MATH) + RECIP (PACK, overlapped with QK(nb+1, q=0)) =====
#if V5_NO_L1ACC_SUM == 1
    if constexpr (!uniform_dataformat) {
        reconfig_data_format(cb_col_identity, cb_qkt_im);
    }
    mm_no_mop_init_short(cb_qkt_im, cb_col_identity, false, 1, Sq_chunk_t, Sk_chunk_t);
    tile_regs_acquire();
    for (uint32_t k = 0; k < Sk_chunk_t; ++k) {
        matmul_block_no_mop(cb_qkt_im, cb_col_identity, k, 0, 0, false, 1, Sq_chunk_t, Sk_chunk_t);
    }
    tile_regs_commit();
    cb_pop_front(cb_qkt_im, Sq_chunk_t * Sk_chunk_t);
    cb_reserve_back(cb_sum_cur, Sq_chunk_t);
#elif V5_NO_L1ACC_SUM == 2
    if constexpr (!uniform_dataformat) {
        reconfig_data_format(cb_qkt_im, cb_qkt_im);
    }
    add_tiles_init(cb_qkt_im, cb_qkt_im, true);
    tile_regs_acquire();
    for (uint32_t k = 0; k < Sk_chunk_t; k += 2) {
        uint32_t idx = k;
        for (uint32_t j = 0; j < Sq_chunk_t; ++j, idx += Sk_chunk_t) {
            add_tiles(cb_qkt_im, cb_qkt_im, idx, idx + 1, j);
        }
    }
    tile_regs_commit();
    cb_pop_front(cb_qkt_im, Sq_chunk_t * Sk_chunk_t);
    cb_reserve_back(cb_sum_cur, Sq_chunk_t);
    tile_regs_wait();
    for (uint32_t j = 0; j < Sq_chunk_t; ++j) {
        pack_tile<true>(j, cb_sum_cur, j);
    }
    tile_regs_release();
    cb_push_back(cb_sum_cur, Sq_chunk_t);
    cb_wait_front(cb_sum_cur, Sq_chunk_t);
    if constexpr (!uniform_dataformat) {
        reconfig_data_format(cb_col_identity, cb_sum_cur);
    }
    mm_no_mop_init_short(cb_sum_cur, cb_col_identity, false, 1, Sq_chunk_t, 1);
    tile_regs_acquire();
    matmul_block_no_mop(cb_sum_cur, cb_col_identity, 0, 0, 0, false, 1, Sq_chunk_t, 1);
    tile_regs_commit();
    cb_pop_front(cb_sum_cur, Sq_chunk_t);
    cb_reserve_back(cb_sum_cur, Sq_chunk_t);
#else
    if constexpr (!uniform_dataformat) {
        reconfig_data_format(cb_col_identity, cb_sum_cur);
    }
    mm_no_mop_init_short(cb_sum_cur, cb_col_identity, false, 1, Sq_chunk_t, 1);
    tile_regs_acquire();
    matmul_block_no_mop(cb_sum_cur, cb_col_identity, 0, 0, 0, false, 1, Sq_chunk_t, 1);
    tile_regs_commit();
    cb_pop_front(cb_sum_cur, Sq_chunk_t);
    cb_reserve_back(cb_sum_cur, Sq_chunk_t);
#endif
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
        semaphore::t6_sem(semaphore::MATH_PACK),
        p_stall::STALL_ON_ZERO));
    PACK((st_v4_pack_recip_block<Sq_chunk_t>()));
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    for (uint32_t j = 0; j < Sq_chunk_t; ++j) {
        pack_tile<true>(j, cb_sum_cur, j);
    }
    tile_regs_release();
    cb_push_back(cb_sum_cur, Sq_chunk_t);
}
#endif
#endif

void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t NQH = get_compile_time_arg_val(1);
    constexpr uint32_t NKH = get_compile_time_arg_val(2);
    constexpr uint32_t Skt = get_compile_time_arg_val(3);
    constexpr uint32_t DHt = get_compile_time_arg_val(4);
    constexpr uint32_t vDHt = get_compile_time_arg_val(5);
    constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(6);
    constexpr uint32_t q_num_chunks = get_compile_time_arg_val(7);
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(8);
    constexpr uint32_t k_num_chunks = get_compile_time_arg_val(9);

    constexpr uint32_t qk_in0_block_w = get_compile_time_arg_val(10);
    constexpr uint32_t qk_subblock_w = get_compile_time_arg_val(11);
    constexpr uint32_t qk_subblock_h = get_compile_time_arg_val(12);
    constexpr uint32_t qk_in0_num_subblocks = get_compile_time_arg_val(13);
    constexpr uint32_t qk_in1_num_subblocks = get_compile_time_arg_val(14);
    constexpr uint32_t qk_num_blocks = get_compile_time_arg_val(15);
    constexpr uint32_t out_in0_block_w = get_compile_time_arg_val(16);
    constexpr uint32_t out_subblock_w = get_compile_time_arg_val(17);
    constexpr uint32_t out_subblock_h = get_compile_time_arg_val(18);
    constexpr uint32_t out_in0_num_subblocks = get_compile_time_arg_val(19);
    constexpr uint32_t out_in1_num_subblocks = get_compile_time_arg_val(20);
    constexpr uint32_t out_num_blocks = get_compile_time_arg_val(21);

    constexpr uint32_t num_cores = get_compile_time_arg_val(22);

    constexpr bool is_causal = get_compile_time_arg_val(23) == 1;
    constexpr bool use_provided_mask = get_compile_time_arg_val(24) == 1;
    constexpr bool use_padded_mask = get_compile_time_arg_val(25) == 1;
    constexpr bool is_chunked = get_compile_time_arg_val(26) == 1;
    constexpr uint32_t scale_fp32 = get_compile_time_arg_val(27);
    constexpr uint32_t sliding_window_size = get_compile_time_arg_val(28);
    constexpr bool use_attention_sink = get_compile_time_arg_val(29) == 1;
    constexpr bool use_streaming_compute = get_compile_time_arg_val(30) == 1;
    constexpr uint32_t valid_Skt = get_compile_time_arg_val(31);
    constexpr bool uniform_dataformat = get_compile_time_arg_val(32) == 1;

    const uint32_t core_id = get_arg_val<uint32_t>(0);
    const uint32_t local_batch_start = get_arg_val<uint32_t>(1);
    const uint32_t local_batch_end = get_arg_val<uint32_t>(2);
    const uint32_t local_nh_start = get_arg_val<uint32_t>(3);
    const uint32_t local_nh_end = get_arg_val<uint32_t>(4);
    const uint32_t local_q_start = get_arg_val<uint32_t>(5);
    const uint32_t local_q_end = get_arg_val<uint32_t>(6);
    const uint32_t num_phases = get_arg_val<uint32_t>(7);
    const uint32_t use_chunk_start_idx_tensor = get_arg_val<uint32_t>(8);
    const uint32_t chunked_q_chunk_offset_phase_1 = get_arg_val<uint32_t>(9);
    const uint32_t valid_q_tiles = get_arg_val<uint32_t>(10);

    const uint32_t q_chunks_per_core = local_q_end - local_q_start;
    if (local_batch_start >= local_batch_end || local_nh_start >= local_nh_end || q_chunks_per_core == 0) {
        return;
    }

    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t k_chunk_tiles = Sk_chunk_t * DHt;
    constexpr uint32_t v_chunk_tiles = Sk_chunk_t * vDHt;
    constexpr uint32_t qk_chunk_tiles = Sq_chunk_t * Sk_chunk_t;
    constexpr uint32_t out_chunk_tiles = Sq_chunk_t * vDHt;

    constexpr uint32_t cb_q_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_k_in = tt::CBIndex::c_1;
    constexpr uint32_t cb_v_in = tt::CBIndex::c_2;
    constexpr uint32_t cb_mask_in = tt::CBIndex::c_3;
    constexpr uint32_t cb_attention_sink = tt::CBIndex::c_4;
    constexpr uint32_t cb_identity_scale_in = tt::CBIndex::c_5;
    constexpr uint32_t cb_col_identity = tt::CBIndex::c_7;

    constexpr uint32_t cb_wo = tt::CBIndex::c_11;
    constexpr uint32_t cb_gate_in = tt::CBIndex::c_12;
    constexpr uint32_t cb_z_in = tt::CBIndex::c_13;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_z_out = tt::CBIndex::c_17;

    constexpr uint32_t cb_qk_im = tt::CBIndex::c_24;
    constexpr uint32_t cb_out_im_A = tt::CBIndex::c_25;
    constexpr uint32_t cb_out_im_B = tt::CBIndex::c_26;
    constexpr uint32_t cb_max_A = tt::CBIndex::c_27;
    constexpr uint32_t cb_max_B = tt::CBIndex::c_28;
    constexpr uint32_t cb_sum_A = tt::CBIndex::c_29;
    constexpr uint32_t cb_sum_B = tt::CBIndex::c_30;
    constexpr uint32_t cb_exp_max_diff = tt::CBIndex::c_31;

    constexpr uint32_t cb_y_all = tt::CBIndex::c_18;
    constexpr uint32_t cb_t_scratch = tt::CBIndex::c_19;
    constexpr uint32_t cb_zero = tt::CBIndex::c_20;
    constexpr uint32_t y_all_cb_tiles = NQH * Sq_chunk_t;

    mm_init(cb_q_in, cb_k_in, cb_out);
#ifdef GATE_PACK_THREAD
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));
#endif
    cb_wait_front(cb_wo, NQH);
#ifdef BF16_DST_WO
    cb_wait_front(cb_zero, 1);
#endif
#if defined(ARCH_BLACKHOLE) && defined(PERSISTENT_MASK) && defined(QK_MASK_PRELOAD) && defined(QK_SEED_SRCB) && \
    defined(TRIATT_STREAMING) && (TAIL_STREAMING >= 4)
    cb_wait_front(cb_identity_scale_in, 1);
    cb_wait_front(cb_col_identity, 1);
    if constexpr (use_provided_mask) {
        cb_wait_front(cb_mask_in, qk_chunk_tiles);
    }
#endif

#ifdef BF16_DST_WO
    // bf16 DST holds 8 tiles: single acquire covers all valid_q_tiles (up to 6 at 1024, 8 at 512).
    // Accumulate u = y_all @ Wo from 0.0 (8x smaller than z_in, so bf16 RNE noise stays below z_in's ULP),
    // then add z_in once at the end via add_tiles_init(cb_zero, cb_z_in, acc_to_dest=true): matches fp32 f64 parity.
    const uint32_t sb = (valid_q_tiles <= 8) ? valid_q_tiles : 4;
#else
    // fp32 DST holds 4 tiles: preload z_in into DST[0..sb-1] and accumulate y_all @ Wo directly onto it.
    const uint32_t sb = (valid_q_tiles == 6) ? 3 : (valid_q_tiles >= 4 ? 4 : valid_q_tiles);
#endif

    auto run_wo_resid = [&]() {
        // Writer pushes cb_z_in ONLY AFTER all heads' y_local have landed in cb_y_all.
        // Compute owns cb_y_all's CB pointers exclusively so c_18's fifo pointers never desync.
        cb_wait_front(cb_z_in, Sq_chunk_t);
        cb_reserve_back(cb_y_all, y_all_cb_tiles);
        cb_push_back(cb_y_all, y_all_cb_tiles);
        cb_wait_front(cb_y_all, y_all_cb_tiles);
        cb_reserve_back(cb_z_out, Sq_chunk_t);

#if !(TAIL_ABL & 1)
        if constexpr (!uniform_dataformat) {
            pack_reconfig_data_format(cb_z_out);
        }
        for (uint32_t m0 = 0; m0 < valid_q_tiles; m0 += sb) {
            tile_regs_acquire();
#ifdef BF16_DST_WO
            if constexpr (!uniform_dataformat) {
                reconfig_data_format(cb_wo, cb_y_all);
            }
#if defined(ARCH_BLACKHOLE) && defined(TAIL_STREAMING) && (TAIL_STREAMING >= 4)
            mm_no_mop_init_short(cb_y_all, cb_wo, false, 1, sb, 1);
            for (uint32_t k = 0; k < NQH; ++k) {
                matmul_block_no_mop(cb_y_all, cb_wo, k * Sq_chunk_t + m0, k, 0, false, 1, sb, 1);
            }
#else
            mm_block_init_short(cb_y_all, cb_wo, 0, 1, sb, 1);
            for (uint32_t k = 0; k < NQH; ++k) {
                matmul_block(cb_y_all, cb_wo, k * Sq_chunk_t + m0, k, 0, 0, 1, sb, 1);
            }
#endif
#if !(TAIL_ABL & 32)
            if constexpr (!uniform_dataformat) {
                reconfig_data_format(cb_z_in, cb_zero);
            }
            add_tiles_init(cb_zero, cb_z_in, true);
            for (uint32_t i = 0; i < sb; ++i) {
                add_tiles(cb_zero, cb_z_in, 0, m0 + i, i);
            }
#endif
#else
#if !(TAIL_ABL & 32)
            if constexpr (!uniform_dataformat) {
                reconfig_data_format_srca(cb_z_in);
            }
            copy_tile_to_dst_init_short(cb_z_in);
            for (uint32_t i = 0; i < sb; ++i) {
                copy_tile(cb_z_in, m0 + i, i);
            }
#endif
            if constexpr (!uniform_dataformat) {
                reconfig_data_format(cb_wo, cb_y_all);
            }
            mm_block_init_short(cb_y_all, cb_wo, 0, 1, sb, 1);
            for (uint32_t k = 0; k < NQH; ++k) {
                matmul_block(cb_y_all, cb_wo, k * Sq_chunk_t + m0, k, 0, 0, 1, sb, 1);
            }
#if !(TAIL_ABL & 32)
            for (uint32_t i = 0; i < sb; ++i) {
                round_bf16_rne_tile(i);
            }
#endif
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < sb; ++i) {
                pack_tile(i, cb_z_out);
            }
            tile_regs_release();
        }
#endif

        cb_pop_front(cb_y_all, y_all_cb_tiles);
        cb_pop_front(cb_z_in, Sq_chunk_t);
        cb_push_back(cb_z_out, Sq_chunk_t);
    };

#if defined(ARCH_BLACKHOLE) && defined(PERSISTENT_MASK) && defined(QK_MASK_PRELOAD) && defined(QK_SEED_SRCB) && \
    defined(TRIATT_STREAMING) && (TAIL_STREAMING >= 4)
    {
        uint32_t sum_prev = cb_sum_A;
        uint32_t sum_cur = cb_sum_B;
        const uint32_t num_rows = local_batch_end - local_batch_start;
        for (uint32_t i = 0; i < num_rows; ++i) {
#if TAIL_STREAMING == 5
            sdpa_tail_v5_step<
                Sq_chunk_t,
                Sk_chunk_t,
                DHt,
                vDHt,
                scale_fp32,
                qk_subblock_w,
                uniform_dataformat,
                cb_q_in,
                cb_k_in,
                cb_v_in,
                cb_qk_im,
                cb_identity_scale_in,
                cb_col_identity,
                cb_gate_in,
                cb_out,
                cb_mask_in,
                cb_exp_max_diff>(
                cb_out_im_B,
                cb_max_B,
                sum_prev,
                sum_cur,
                i > 0 /*has_prev_gate*/,
                i >= 2 /*has_wo_prev2*/,
                run_wo_resid);
#else
            sdpa_tail_v4_step<
                Sq_chunk_t,
                Sk_chunk_t,
                DHt,
                vDHt,
                scale_fp32,
                qk_subblock_w,
                uniform_dataformat,
                cb_q_in,
                cb_k_in,
                cb_v_in,
                cb_qk_im,
                cb_identity_scale_in,
                cb_col_identity,
                cb_gate_in,
                cb_out,
                cb_mask_in>(
                cb_out_im_B,
                cb_max_B,
                sum_prev,
                sum_cur,
                i > 0 /*has_prev_gate*/,
                i >= 2 /*has_wo_prev2*/,
                run_wo_resid);
#endif
            uint32_t tmp = sum_prev;
            sum_prev = sum_cur;
            sum_cur = tmp;
        }
        if (num_rows >= 2) {
            run_wo_resid();
        }
        sdpa_tail_v4_gate_epilogue<Sq_chunk_t, uniform_dataformat, cb_gate_in, cb_out>(cb_out_im_B, sum_prev);
        run_wo_resid();
        return;
    }
#endif

    // 1-row-lagged fallback pipeline (Wormhole, fp32 DST, or shapes outside v4).
    for (uint32_t nb = local_batch_start; nb < local_batch_end; ++nb) {
        sdpa_standard<
            cb_qk_im,
            cb_identity_scale_in,
            cb_attention_sink,
            Sq_chunk_t,
            Sk_chunk_t,
            DHt,
            vDHt,
            use_attention_sink,
            is_causal,
            use_provided_mask,
            use_padded_mask,
            is_chunked,
            scale_fp32,
            sliding_window_size>(
            Skt,
            qk_in0_block_w,
            qk_subblock_w,
            qk_subblock_h,
            qk_in0_num_subblocks,
            qk_in1_num_subblocks,
            qk_num_blocks,
            out_in0_block_w,
            out_subblock_w,
            out_subblock_h,
            out_in0_num_subblocks,
            out_in1_num_subblocks,
            out_num_blocks,
            0,                  // iter_q_start
            q_chunks_per_core,  // iter_q_end
            q_num_chunks,
            local_q_start,
            chunked_q_chunk_offset_phase_1,
            k_num_chunks,
            q_chunk_tiles,
            k_chunk_tiles,
            v_chunk_tiles,
            qk_chunk_tiles,
            out_chunk_tiles,
            cb_q_in,
            cb_k_in,
            cb_v_in,
            cb_mask_in,
            cb_col_identity,
            cb_out_im_A,
            cb_out_im_B,
            cb_max_A,
            cb_max_B,
            cb_sum_A,
            cb_sum_B,
            cb_exp_max_diff,
            cb_out);
        if (nb > local_batch_start) {
            run_wo_resid();
        }
    }
    run_wo_resid();
}
