// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/debug/assert.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/reduce_custom.h"
#ifdef GATE_EPILOGUE
#include "api/compute/eltwise_binary_sfpu.h"
#endif

// Per-stage device-profiler zones of the standard loop, behind TRIATT_ZONES (TT_BIO_TRIATT_ZONES).
// An instrument: the stage times sum to the unit's, and nothing else changes.
#ifdef TRIATT_ZONES
#include "tools/profiler/kernel_profiler.hpp"
#define TZONE(n) DeviceZoneScopedN(n)
#else
#define TZONE(n)
#endif

ALWI void sdpa_reduce_copy_tile_to_dst_init_short(uint32_t cbid, uint32_t transpose = 0) {
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
        transpose, true /*transpose within 16x16 face*/, cbid)));

    MATH((llk_math_eltwise_unary_datacopy_init<
          A2D,
          DST_ACCUM_MODE,
          BroadcastType::NONE,
          false,  // is_int_fpu_en
          false   // tilize
          >(cbid)));
}

/**
 * in0_cb = max(in0_cb, in1_cb)
 */
template <uint32_t num_tiles>
void max_block_inplace(uint32_t in0, uint32_t in1) {
    // inputs come in full, outputs go out full
    copy_tile_to_dst_init_short(in0);
    copy_tile_to_dst_init_short(in1);
    binary_max_tile_init();
    constexpr uint32_t dst_reg_0 = 0;
    constexpr uint32_t dst_reg_1 = 1;
    cb_wait_front(in0, num_tiles);
    cb_wait_front(in1, num_tiles);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        acquire_dst();
        copy_tile(in0, i, dst_reg_0);
        copy_tile(in1, i, dst_reg_1);
        binary_max_tile(dst_reg_0, dst_reg_1, dst_reg_0, static_cast<int>(VectorMode::C));
        pack_tile(dst_reg_0, in0);
        release_dst();
    }
    cb_pop_front(in0, num_tiles);
    cb_reserve_back(in0, num_tiles);
    cb_push_back(in0, num_tiles);
}

/**
 * out_cb = eltwise_max(in0, in1)
 */
template <int vector_mode = (int)VectorMode::RC>
void max_block(uint32_t in0, uint32_t in1, uint32_t out_cb, uint32_t num_tiles) {
    // inputs come in full, outputs go out full
    copy_tile_to_dst_init_short(in0);
    binary_max_tile_init();

    constexpr uint32_t dst_reg_0 = 0;
    constexpr uint32_t dst_reg_1 = 1;
    cb_wait_front(in0, num_tiles);
    cb_wait_front(in1, num_tiles);
    cb_reserve_back(out_cb, num_tiles);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        acquire_dst();
        copy_tile(in0, i, dst_reg_0);
        copy_tile(in1, i, dst_reg_1);
        binary_max_tile(dst_reg_0, dst_reg_1, dst_reg_0, static_cast<int>(VectorMode::C));
        pack_tile(dst_reg_0, out_cb, i);
        release_dst();
    }
    cb_push_back(out_cb, num_tiles);
}

/**
 * out_cb = reduce[MAX,SUM](in0_cb * scale_cb)
 */
template <
    PoolType pool_type,
    ReduceDim reduce_dim,
    uint32_t in0_cb,
    uint32_t scale_cb,
    uint32_t rows,
    uint32_t cols,
    int vector_mode = static_cast<int>(VectorMode::C)>
void reduce_c(uint32_t out_cb, uint32_t prev_cb, bool do_eltwise_max = false) {
    // Precondition: in0_cb has rows*cols produced. in0_cb has tiles in row-major order
    // Precondition: scale_cb has 1 produced
    // Precondition: out_cb has rows free
    // Postcondition: in0_cb has rows*cols produced
    // Precondition: scale_cb has 1 produced
    // Postcondition: out_cb has rows produced
    // If do_eltwise_max == true, prev_cb has rows produced.

    constexpr uint32_t num_tiles = rows * cols;

#if defined REDUCE_GRANULARITY
    constexpr uint32_t dst_tiles = (rows < REDUCE_GRANULARITY) ? rows : REDUCE_GRANULARITY;
    constexpr uint32_t granularity = (rows >= REDUCE_GRANULARITY) ? (rows / REDUCE_GRANULARITY) : 1;
#else
    constexpr uint32_t dst_tiles = 1;
    constexpr uint32_t granularity = rows;
#endif

    cb_wait_front(scale_cb, 1);
    cb_reserve_back(out_cb, rows);

    const uint32_t num_tiles_to_wait = dst_tiles * cols;
    uint32_t in0_wait_tiles = num_tiles_to_wait;

    uint32_t row_start_idx = 0;
    for (uint32_t g = 0; g < granularity; g++) {
        cb_wait_front(in0_cb, in0_wait_tiles);
        acquire_dst();

        if (do_eltwise_max) {
            cb_wait_front(prev_cb, g * dst_tiles);
            /**
             * Copy previous max values into DST register.
             * Note that this special invocation of copy_tile is necessary to produce
             * tiles in DST with transposed faces, as `reduce_block_max_row` expects.
             */
            // The previous max is bf16 while srcA still holds the score CB's format. With a bfp8
            // score CB, copying it under that format reads garbage into every k chunk after the
            // first, so move srcA for the copy and back (both no-ops in the all-bf16 stock table).
            reconfig_data_format_srca(in0_cb, prev_cb);
            sdpa_reduce_copy_tile_to_dst_init_short(prev_cb);
            for (uint32_t i = 0; i < dst_tiles; i++) {
                const uint32_t cur_max_dst_idx = i;
                copy_tile(prev_cb, (row_start_idx + i), cur_max_dst_idx);
            }
            reconfig_data_format_srca(prev_cb, in0_cb);
        }

        /**
         * For `dst_tiles` number of rows, compute the max into the even indices of the DST register.
         */
        reduce_block_max_row_init<cols>();
        for (uint32_t i = 0; i < dst_tiles; i++) {
            const uint32_t reduce_dst_idx = i;
            reduce_block_max_row<cols>(in0_cb, scale_cb, (row_start_idx + i) * cols, reduce_dst_idx);
        }
        reduce_block_max_row_uninit(in0_cb);

        for (uint32_t i = 0; i < dst_tiles; i++) {
            const uint32_t cur_max_dst_idx = i;
            pack_tile<true>(cur_max_dst_idx, out_cb, (row_start_idx + i));
        }
        release_dst();

        row_start_idx += dst_tiles;
        in0_wait_tiles += num_tiles_to_wait;
    }

    cb_push_back(out_cb, rows);
}

/**
 * out_cb = reduce[MAX,SUM](in0_cb * scale_cb)
 *
 * In this version cols does not have to be a compile-time constant.
 */
template <
    PoolType pool_type,
    ReduceDim reduce_dim,
    uint32_t in0_cb,
    uint32_t scale_cb,
    uint32_t rows,
    int vector_mode = static_cast<int>(VectorMode::C)>
void reduce_c(uint32_t out_cb, uint32_t prev_cb, uint32_t cols, bool do_eltwise_max = false) {
    // Precondition: in0_cb has rows*cols produced. in0_cb has tiles in row-major order
    // Precondition: scale_cb has 1 produced
    // Precondition: out_cb has rows free
    // Postcondition: in0_cb has rows*cols produced
    // Precondition: scale_cb has 1 produced
    // Postcondition: out_cb has rows produced

    uint32_t num_tiles = rows * cols;
    cb_wait_front(scale_cb, 1);
    cb_wait_front(in0_cb, num_tiles);
    cb_reserve_back(out_cb, rows);

    binary_max_tile_init();
    constexpr uint32_t reduce_dst_idx = 0;
    constexpr uint32_t prev_max_dst_idx = 1;

    for (uint32_t i = 0; i < rows; i++) {
        acquire_dst();
        reduce_init<pool_type, reduce_dim>(in0_cb, scale_cb, out_cb);
        for (uint32_t j = 0; j < cols; j++) {
            reduce_tile<pool_type, reduce_dim>(in0_cb, scale_cb, i * cols + j, 0, reduce_dst_idx);
        }
        reduce_uninit();
        if (do_eltwise_max) {
            reconfig_data_format_srca(in0_cb, prev_cb);
            copy_tile_to_dst_init_short(prev_cb);
            copy_tile(prev_cb, i, prev_max_dst_idx);
            reconfig_data_format_srca(prev_cb, in0_cb);
            binary_max_tile(reduce_dst_idx, prev_max_dst_idx, reduce_dst_idx, static_cast<int>(vector_mode));
        }

        pack_tile(reduce_dst_idx, out_cb);
        release_dst();
    }

    cb_push_back(out_cb, rows);
}

#ifdef TRISC_MATH
/**
 * recip_tile on only the columns 0:8 of a face
 */
template <bool legacy_compat = true>
void calculate_recip_first_column() {
    constexpr int ITERATIONS_HALF_FACE = 4;
    if constexpr (legacy_compat) {
        for (int d = 0; d < ITERATIONS_HALF_FACE; d++) {
            sfpi::vFloat in = sfpi::dst_reg[0];
            sfpi::vFloat out = ckernel::sfpu::_reciprocal_compat_<APPROX ? 2 : 3>(in);
            // Note: negate check removed since in always >= 0.0
            // v_if (in < 0.0)
            // {
            //     out = -out;
            // }
            // v_endif;
            if constexpr (DST_ACCUM_MODE || APPROX) {
                sfpi::dst_reg[0] = out;
            } else {
                sfpi::dst_reg[0] = sfpi::reinterpret<sfpi::vFloat>(float_to_fp16b(out, 0));
            }
            sfpi::dst_reg += 2;
        }
    } else {
        for (int d = 0; d < ITERATIONS_HALF_FACE; d++) {
            sfpi::vFloat in = sfpi::dst_reg[0];

            if constexpr (APPROX) {
                sfpi::dst_reg[0] = ckernel::sfpu::_sfpu_reciprocal_<0>(in);
            } else {
                if constexpr (DST_ACCUM_MODE) {
                    sfpi::dst_reg[0] = ckernel::sfpu::_sfpu_reciprocal_<2>(in);
                } else {
                    sfpi::vFloat out = ckernel::sfpu::_sfpu_reciprocal_<1>(in);
                    sfpi::dst_reg[0] = sfpi::reinterpret<sfpi::vFloat>(float_to_fp16b(out, 0));
                }
            }

            sfpi::dst_reg += 2;
        }
    }
}

template <bool legacy_compat = true>
void recip_tile_first_column(uint32_t idst) {
    _llk_math_eltwise_unary_sfpu_params_<APPROX /*APPROXIMATE*/>(
        calculate_recip_first_column<legacy_compat>, idst, (int)VectorMode::C);
}
#endif

/**
 * in_cb = 1 / in_cb
 */
void recip_block_inplace(uint32_t in_cb, uint32_t num_tiles) {
    // Precondition: in_cb has num_tiles produced
    // Postcondition: in_cb has num_tiles produced
    copy_tile_to_dst_init_short(in_cb);
    recip_tile_init();
    reconfig_data_format_srca(in_cb);
    pack_reconfig_data_format(in_cb);

    cb_wait_front(in_cb, num_tiles);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        acquire_dst();
        copy_tile(in_cb, i, 0);
        MATH((recip_tile_first_column(0)));
        pack_tile(0, in_cb);
        release_dst();
    }
    cb_pop_front(in_cb, num_tiles);
    cb_reserve_back(in_cb, num_tiles);
    cb_push_back(in_cb, num_tiles);
}

#if defined(EXP_21F) && defined(TRISC_MATH)
namespace ckernel::sfpu {
// exp as 2^int * poly(2^frac), the LLK's bf16-accurate "21f" split, in float32 lanes. Only the
// accurate path of `sub_exp_block_bcast_cols_inplace` takes it, and only under EXP_21F (the
// triangle-attention backward's `triatt_bw.EXP_21F`): its result is packed to a bfloat16 P, so
// the float32-accurate exp's extra bits are rounded away at the pack.
template <bool APPROXIMATE, int ITERATIONS>
inline void calculate_exp_21f() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = _sfpu_exp_21f_bf16_<true>(v);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

#ifdef SUBEXP_SPLIT
// LEVER XS (tt_bio.triatt_sdpa._SUBEXP_SPLIT, off until measured): the SUBEXP stage is bound by its math thread,
// which subtracts and then runs the SFPU's exponential on all 8 tiles of a group while the pack thread only
// packs the group before (zone run 1: 108 cycles a tile with the exp, 65 without, the exp itself ~85). Here the
// pack thread issues the exponential for the last SUBEXP_SPLIT tiles of each group right after the commit, while
// the math thread is subtracting the next group, so the SFPU never waits for the subtraction. Same exponential
// on the same DST rows (probe SUBEXP_PT read torch.equal at 256/512/1024), same packs: bit-identical.
// The SFPU is one unit with shared LREGs and macro registers, so the two threads must never be in it together:
// the pack thread posts FPU_SFPU (free in this kernel, the LLK never touches it) when its tiles are done, and
// the math thread takes it before its own exponentials of the next group and once more after the last group.
#ifdef TRISC_MATH
inline void xs_sem_init() {
    using namespace ckernel;
    TTI_SEMINIT(1, 0, semaphore::t6_sem(semaphore::FPU_SFPU));
#if defined(ABLATE_XSGATE)
    TTI_SEMINIT(1, 0, semaphore::t6_sem(semaphore::PACK_DONE));
#endif
}
#if defined(ABLATE_XSGATE)
// CANDIDATE FIX under test (TT_BIO_TRIATT_ABLATE=XSGATE): the packer's wait for the commit stalls only packer
// instructions (llk_pack_common.h: SEMWAIT(STALL_TDMA, MATH_PACK)), so nothing holds the pack thread's
// exponentials and their init back until this thread has left the SFPU. PACK_DONE (unused by the LLK) carries
// that as a token: posted here after the group's exponentials, taken by the pack thread before its own.
inline void xs_post_group() {
    using namespace ckernel;
    TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::MATH | p_stall::WAIT_SFPU);
    TTI_SEMPOST(semaphore::t6_sem(semaphore::PACK_DONE));
}
#endif
inline void xs_take_sfpu() {
    using namespace ckernel;
    TTI_SEMWAIT(p_stall::STALL_MATH | p_stall::STALL_SFPU | p_stall::STALL_SYNC,
                semaphore::t6_sem(semaphore::FPU_SFPU), p_stall::STALL_ON_ZERO);
    TTI_SEMGET(semaphore::t6_sem(semaphore::FPU_SFPU));
}
#endif
#ifdef TRISC_PACK
#if defined(ABLATE_XSGATE)
inline void xs_wait_group() {
    using namespace ckernel;
    TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SFPU | p_stall::STALL_SYNC,
                semaphore::t6_sem(semaphore::PACK_DONE), p_stall::STALL_ON_ZERO);
    TTI_SEMGET(semaphore::t6_sem(semaphore::PACK_DONE));
}
#endif
inline void xs_give_sfpu() {
    using namespace ckernel;
    TTI_STALLWAIT(p_stall::STALL_PACK | p_stall::STALL_SYNC, p_stall::WAIT_SFPU);
    TTI_SEMPOST(semaphore::t6_sem(semaphore::FPU_SFPU));
}
#endif
#endif

/**
 * in0_cb = exp((in0_cb - in1_cb) * scale_fp32)
 */
template <
    uint32_t in0_cb,
    uint32_t rows,
    uint32_t scale_fp32,
    bool write_result_inplace = true,
    bool do_reduce = true,
    int vector_mode = (int)VectorMode::RC,
    // The fast approximate exponential, which is what the forward has always used here. The
    // BACKWARD wants the accurate one: graded against a float64 VJP the approximate exp puts the
    // fused triangle-attention backward about 3x further from the reference than the composed
    // chunked-recompute path it replaces, and the campaign grades that ratio against 1.1-1.2x.
    // Defaulted to true so every existing caller, the shipped forward included, is unchanged.
    bool approx_exp = true>
void sub_exp_block_bcast_cols_inplace(uint32_t in1_cb, uint32_t reduce_cb, uint32_t cols) {
    // Precondition: in0_cb has rows*cols produced
    // Precondition: in1_cb has rows produced
    // Postcondition: in0_cb has rows*cols produced
    // Postcondition: in1_cb has rows produced
    sub_bcast_cols_init_short(in0_cb, in1_cb);

    // The exponential function uses InputClamping::None for better performance. This version
    // produces incorrect outputs for inputs <~ -88, but those outputs are guaranteed to be negative.
    // Enable packer ReLU to zero any negative values produced by the exponential approximation.
#ifndef SUBEXP_PT
    exp_tile_init<approx_exp, approx_exp, scale_fp32, InputClamping::None>();
#endif
    PACK((llk_pack_relu_config(ReluType::ZERO_RELU)));

    cb_wait_front(in0_cb, rows * cols);
    cb_wait_front(in1_cb, rows);
    if constexpr (do_reduce) {
        cb_reserve_back(reduce_cb, rows);
    }

#ifdef SUB_EXP_GRANULARITY
    uint32_t dst_tiles = (cols < SUB_EXP_GRANULARITY) ? cols : SUB_EXP_GRANULARITY;
    uint32_t granularity = (cols >= SUB_EXP_GRANULARITY) ? (cols / SUB_EXP_GRANULARITY) : 1;
#else
    uint32_t dst_tiles = cols;
    uint32_t granularity = 1;
#endif

#if defined(SUBEXP_SPLIT) && !defined(SUBEXP_PT) && !defined(ABLATE_EXP)
    // Tiles of a group whose exponential the pack thread issues; 0 keeps the stock loop below.
    const uint32_t xs_pt =
        (approx_exp && vector_mode == (int)VectorMode::RC && dst_tiles > 2 * SUBEXP_SPLIT) ? SUBEXP_SPLIT : 0;
    if (xs_pt) {
        MATH((xs_sem_init()));
    }
#else
    constexpr uint32_t xs_pt = 0;
#endif

    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t u = 0; u < granularity; u++) {
            tile_regs_acquire();
#if defined(SUBEXP_SPLIT) && !defined(SUBEXP_PT) && !defined(ABLATE_EXP)
            if (xs_pt) {
                // All subtractions first (FPU), under the pack thread's exponentials of the group before; then
                // wait for those, then this group's head tiles on the SFPU.
                // INSTRUMENTS for the wrong output XS read on card (qb2 card 2, 12:41Z; TT_BIO_TRIATT_ABLATE):
                // XSSERIAL takes the SFPU before the subtractions, so no FPU work of this thread overlaps the pack
                // thread's exponentials; XSMATHALL keeps the new order (all subtractions, then the exponentials)
                // but leaves every exponential on this thread. Each asks one question, neither is a shipped knob.
#if defined(ABLATE_XSSERIAL)
                if (i != 0 || u != 0) {
                    MATH((xs_take_sfpu()));
                }
#endif
                for (uint32_t j = 0; j < dst_tiles; ++j) {
                    sub_tiles_bcast_cols(in0_cb, in1_cb, j, i, j);
                }
#if !defined(ABLATE_XSSERIAL)
                if (i != 0 || u != 0) {
                    MATH((xs_take_sfpu()));
                }
#endif
#if defined(ABLATE_XSMATHALL)
                for (uint32_t j = 0; j < dst_tiles; ++j) {
#else
                for (uint32_t j = 0; j + xs_pt < dst_tiles; ++j) {
#endif
                    exp_tile<approx_exp, approx_exp, false, false, InputClamping::None, 32>(j, (int)VectorMode::None);
                }
#if defined(ABLATE_XSGATE)
                MATH((xs_post_group()));
#endif
            } else
#endif
            for (uint32_t j = 0; j < dst_tiles; ++j) {
                sub_tiles_bcast_cols(in0_cb, in1_cb, j, i, j);
                constexpr int iterations = (vector_mode == VectorMode::RC) ? 32 : 8;
                [[maybe_unused]] constexpr int vector_mode_exp =
                    (vector_mode == VectorMode::RC) ? VectorMode::None : vector_mode;
#if !defined(ABLATE_EXP) && !defined(SUBEXP_PT)
                // ABLATE_EXP is an INSTRUMENT, not a knob: dropping the exponential leaves the
                // subtraction, the L1-accumulated row sum and both matmuls exactly where they are,
                // so the difference between the two arms is the SFPU's exp and nothing else. The
                // output is wrong by construction and the define is unreachable from any shipped
                // path -- `tt_bio/triatt_sdpa.py` only sets it from TT_BIO_TRIATT_ABLATE.
                // approx_exp drives BOTH this call and the exp_tile_init above, and it has to.
                // Changing only the init leaves the LLK configured for one exponential while the
                // op issues the other, and that does not come back wrong -- it hangs the core.
                // The clamping is only consulted when approx && fast_and_approx, so it stays
                // None: on the accurate path it is ignored, on the approximate path this is the
                // behaviour the forward has always had.
#if defined(EXP_21F)
                if constexpr (!approx_exp && vector_mode == (int)VectorMode::RC) {
                    MATH((SFPU_UNARY_NO_PARAM_KERNEL_FN_ITERATIONS(
                        calculate_exp_21f, None, false, j, iterations)));
                } else
#endif
                {
                exp_tile<
                    approx_exp /* approx */,
                    approx_exp /* fast+approx */,
                    false /* scale_en */,
                    false /* skip +ve check */,
                    InputClamping::None,
                    iterations>(j, vector_mode_exp);
                }
#endif
            }
            tile_regs_commit();

            if constexpr (write_result_inplace) {
                cb_pop_front(in0_cb, dst_tiles);
                cb_reserve_back(in0_cb, dst_tiles);
            }

            tile_regs_wait();

#ifdef SUBEXP_PT
            // PROBE (tt_bio.triatt_sdpa._SUBEXP_PT, never a shipped knob): the same exponential, issued by the
            // pack thread after the commit instead of by the math thread before it. It asks whether the
            // pack-thread exp is the math-thread exp bit for bit, which is what a fused SUBEXP + PV loop
            // (math thread free for the PV matmul while the SFPU runs) would stand on. The init waits for the
            // first commit; its arguments match the call's.
            {
                constexpr int pt_iterations = (vector_mode == VectorMode::RC) ? 32 : 8;
                constexpr int pt_vector_mode = (vector_mode == VectorMode::RC) ? VectorMode::None : vector_mode;
                if (i == 0 && u == 0) {
                    exp_packthread_tile_init<approx_exp, approx_exp, scale_fp32, InputClamping::None>();
                }
                for (uint32_t j = 0; j < dst_tiles; ++j) {
                    exp_packthread_tile<approx_exp, approx_exp, false, false, InputClamping::None, pt_iterations>(
                        j, pt_vector_mode);
                }
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            }
#endif
#if defined(SUBEXP_SPLIT) && !defined(SUBEXP_PT) && !defined(ABLATE_EXP)
            if (xs_pt) {
#if defined(ABLATE_XSGATE)
                PACK((xs_wait_group()));
#endif
#if !defined(ABLATE_XSMATHALL)
                if (i == 0 && u == 0) {
                    exp_packthread_tile_init<approx_exp, approx_exp, scale_fp32, InputClamping::None>();
                }
                for (uint32_t j = dst_tiles - xs_pt; j < dst_tiles; ++j) {
                    exp_packthread_tile<approx_exp, approx_exp, false, false, InputClamping::None, 32>(
                        j, (int)VectorMode::None);
                }
#endif
                // Holds the packer and the post until the SFPU has finished these tiles.
                PACK((xs_give_sfpu()));
            }
#endif

            if constexpr (write_result_inplace) {
                // The scores and the running sum alternate on the packer; reconfigure between them
                // so a score CB narrower than the bf16 statistics is packed in its own format.
                if constexpr (do_reduce) {
                    pack_reconfig_data_format(reduce_cb, in0_cb);
                }
                for (uint32_t j = 0; j < dst_tiles; ++j) {
                    pack_tile(j, in0_cb);
                }
                // Granular write output to enable following matmul unpack to start early.
                cb_push_back(in0_cb, dst_tiles);
            }

#ifndef ABLATE_SUMPACK
            // ABLATE_SUMPACK is an INSTRUMENT like ABLATE_EXP: the L1-accumulated row-sum pack (the second pack of
            // every score tile) is dropped, the sum CB keeps stale tiles and the output is wrong on purpose.
            if constexpr (do_reduce) {
                if constexpr (write_result_inplace) {
                    pack_reconfig_data_format(in0_cb, reduce_cb);
                }
                // While we have results in DST, take advantage of L1 accumulation
                // to reduce row x cols tiles to rows x 1 tiles.
                if (u > 0) {
                    // If on the same row, keep accumulating
                    PACK((llk_pack_reconfig_l1_acc(1)));
                }
                for (uint32_t j = 0; j < dst_tiles; ++j) {
                    pack_tile<true>(j, reduce_cb, i);
                    if (u == 0 && j == 0) {
                        // If this was the first tile of a row, start accumulating
                        PACK((llk_pack_reconfig_l1_acc(1)));
                    }
                }
            }
#endif
            tile_regs_release();
#ifndef ABLATE_SUMPACK
            if constexpr (do_reduce) {
                PACK((llk_pack_reconfig_l1_acc(0)));
            }
#endif
        }
    }
#if defined(SUBEXP_SPLIT) && !defined(SUBEXP_PT) && !defined(ABLATE_EXP)
    if (xs_pt) {
        // The last group's post: taken here so the semaphore is 0 again and no later SFPU user on the math
        // thread (the reciprocal) starts under the pack thread's last exponentials.
        MATH((xs_take_sfpu()));
    }
#endif
    if constexpr (do_reduce) {
        cb_push_back(reduce_cb, rows);
    }

    PACK((llk_pack_relu_config(ReluType::NO_RELU)));
}

/**
 * out_cb = in0_cb * in1_cb
 * @tparam rows - Number of rows of tiles
 * @tparam cols - Number of columns of tiles
 * @tparam immediate_pop - If true, uses tile-by-tile processing with immediate CB pop after each tile.
 *                         If false, uses batched processing with deferred CB pop, processing multiple tiles in
 * parallel.
 * @tparam pack_accumulate - If true, enables L1 accumulation to accumulate results onto existing tiles
 *                           in out_cb. Only supported when immediate_pop=false.
 */
template <uint32_t rows, uint32_t cols, bool immediate_pop, bool pack_accumulate>
void mul_block_bcast_cols(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb) {
    // Precondition: in0_cb has rows*cols produced
    // Precondition: in1_cb has rows produced
    // Precondition: out_cb has rows*cols produced
    // Postcondition: in0_cb empty
    // Postcondition: in1_cb empty
    // Postcondition: out_cb has rows*cols produced

    constexpr uint32_t num_tiles = rows * cols;

    mul_bcast_cols_init_short(in0_cb, in1_cb);
    cb_wait_front(in0_cb, num_tiles);
    cb_wait_front(in1_cb, rows);

    if constexpr (immediate_pop) {
        static_assert(!pack_accumulate, "Unsupported parameter configuration");
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t j = 0; j < cols; ++j) {
                acquire_dst();
                mul_tiles_bcast_cols(in0_cb, in1_cb, 0, i, 0);
                cb_pop_front(in0_cb, 1);
                cb_reserve_back(out_cb, 1);
                pack_tile(0, out_cb);
                cb_push_back(out_cb, 1);
                release_dst();
            }
        }
        cb_pop_front(in1_cb, rows);
    } else {
#ifdef DHT_GRANULARITY
        constexpr uint32_t dst_tiles = (cols < DHT_GRANULARITY) ? cols : DHT_GRANULARITY;
        constexpr uint32_t granularity = (cols >= DHT_GRANULARITY) ? (cols / DHT_GRANULARITY) : 1;
#else
        constexpr uint32_t dst_tiles = 1;
        constexpr uint32_t granularity = cols;
#endif
        PACK((llk_pack_reconfig_l1_acc(pack_accumulate)));
        if (!pack_accumulate) {
            cb_reserve_back(out_cb, num_tiles);
        }
        uint32_t in0_index = 0;
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t u = 0; u < granularity; ++u) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < dst_tiles; ++j) {
                    mul_tiles_bcast_cols(in0_cb, in1_cb, in0_index, i, j);
                    in0_index++;
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < dst_tiles; ++j) {
                    pack_tile(j, out_cb);
                }
                tile_regs_release();
            }
        }
        cb_pop_front(in1_cb, rows);
        cb_pop_front(in0_cb, num_tiles);
        if (pack_accumulate) {
            PACK((llk_pack_reconfig_l1_acc(false)));
            cb_pop_front(out_cb, num_tiles);
            cb_reserve_back(out_cb, num_tiles);
            cb_push_back(out_cb, num_tiles);
        } else {
            cb_push_back(out_cb, num_tiles);
        }
    }
}

#ifdef GATE_EPILOGUE
/**
 * out_cb = (in0_cb * in1_cb broadcast over columns) * sigmoid(gate_cb)
 *
 * The gate multiply triangle attention used to run as its own program, folded into this kernel's
 * pack stage. The gate is head-major [B, H, S, head_dim] and head_dim 32 is one tile, so gate tile
 * i is output tile i: nothing is reordered and the epilogue is elementwise per tile.
 *
 * Both factors stay in DST. The normalisation lands in slots [0, G), the gate is copied into
 * [G, 2G), sigmoid runs on it in place and one SFPU multiply folds it in before the pack, so the
 * fold adds no L1 round trip of its own. G is GATE_GRANULARITY, the host's dst_size / 2, because a
 * binary SFPU op takes half of DST per operand.
 */
template <uint32_t rows, uint32_t cols, uint32_t G>
void mul_block_bcast_cols_gated(uint32_t in0_cb, uint32_t in1_cb, uint32_t gate_cb, uint32_t out_cb) {
    static_assert(cols == 1, "the gate epilogue needs one tile column per q row (head_dim == 32)");
    static_assert(rows % G == 0, "GATE_GRANULARITY must divide Sq_chunk_t");
    constexpr uint32_t num_tiles = rows * cols;

    cb_wait_front(in0_cb, num_tiles);
    cb_wait_front(in1_cb, rows);
    cb_wait_front(gate_cb, num_tiles);
    cb_reserve_back(out_cb, num_tiles);
    reconfig_data_format(in0_cb, in1_cb);

    for (uint32_t i = 0; i < rows; i += G) {
        tile_regs_acquire();
        mul_bcast_cols_init_short(in0_cb, in1_cb);
        for (uint32_t j = 0; j < G; ++j) {
            mul_tiles_bcast_cols(in0_cb, in1_cb, i + j, i + j, j);
        }
        reconfig_data_format_srca(in0_cb, gate_cb);
        copy_tile_to_dst_init_short(gate_cb);
        for (uint32_t j = 0; j < G; ++j) {
            copy_tile(gate_cb, i + j, G + j);
        }
        reconfig_data_format_srca(gate_cb, in0_cb);
#ifdef GATE_PACK_THREAD
        tile_regs_commit();
        PACK(TTI_SEMWAIT(
            p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
            semaphore::t6_sem(semaphore::MATH_PACK),
            p_stall::STALL_ON_ZERO));
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
        for (uint32_t j = 0; j < G; ++j) {
            gate_poly_tile_pack_nostall<GATE_POLY, G>(j);
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        for (uint32_t j = 0; j < G; ++j) {
            pack_tile(j, out_cb);
        }
        tile_regs_release();
#else
#ifdef GATE_POLY
        for (uint32_t j = 0; j < G; ++j) {
            gate_poly_tile<GATE_POLY, G>(j);
        }
#else
        sigmoid_tile_init();
        for (uint32_t j = 0; j < G; ++j) {
            sigmoid_tile(G + j);
        }
        mul_binary_tile_init();
        for (uint32_t j = 0; j < G; ++j) {
            mul_binary_tile(j, G + j, j);
        }
#endif
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < G; ++j) {
            pack_tile(j, out_cb);
        }
        tile_regs_release();
#endif
    }
    cb_pop_front(in1_cb, rows);
    cb_pop_front(in0_cb, num_tiles);
    cb_pop_front(gate_cb, num_tiles);
    cb_push_back(out_cb, num_tiles);
}
#endif

/**
 * in0_cb *= in1_cb
 */
template <uint32_t rows, uint32_t cols>
void mul_block_bcast_cols_inplace(uint32_t in0_cb, uint32_t in1_cb) {
    // Precondition: in0_cb has rows*cols produced
    // Precondition: in1_cb has rows produced
    // Postcondition: in0_cb has rows*cols produced
    // Postcondition: in1_cb has rows consumed

    constexpr uint32_t num_tiles = rows * cols;

#ifdef DHT_GRANULARITY
    constexpr uint32_t dst_tiles = (cols < DHT_GRANULARITY) ? cols : DHT_GRANULARITY;
    constexpr uint32_t granularity = (cols >= DHT_GRANULARITY) ? (cols / DHT_GRANULARITY) : 1;
#else
    constexpr uint32_t dst_tiles = 1;
    constexpr uint32_t granularity = cols;
#endif

    mul_bcast_cols_init_short(in0_cb, in1_cb);
    cb_wait_front(in0_cb, num_tiles);
    cb_wait_front(in1_cb, rows);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t u = 0; u < granularity; ++u) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < dst_tiles; ++j) {
                mul_tiles_bcast_cols(in0_cb, in1_cb, j, i, j);
            }
            tile_regs_commit();
            cb_pop_front(in0_cb, dst_tiles);
            cb_reserve_back(in0_cb, dst_tiles);
            tile_regs_wait();
            for (uint32_t j = 0; j < dst_tiles; ++j) {
                pack_tile(j, in0_cb);
            }
            cb_push_back(in0_cb, dst_tiles);
            tile_regs_release();
        }
    }
    cb_pop_front(in1_cb, rows);
}

template <uint32_t in1_scalar_cb, uint32_t num_tiles>
void mul_block_bcast_scalar_inplace(uint32_t in0_cb) {
    // Precondition: in0_cb has num_tiles produced
    // Precondition: in1_scalar_cb has 1 produced
    // Postcondition: in0_cb has num_tiles produced
    // Postcondition: in1_scalar_cb has 1 produced

#ifdef STATS_GRANULARITY
    constexpr uint32_t dst_tiles = STATS_GRANULARITY;
    constexpr uint32_t granularity = num_tiles / STATS_GRANULARITY;
#else
    constexpr uint32_t dst_tiles = 1;
    constexpr uint32_t granularity = num_tiles;
#endif

    reconfig_data_format(in0_cb, in1_scalar_cb);
    mul_tiles_bcast_scalar_init_short(in0_cb, in1_scalar_cb);
    cb_wait_front(in0_cb, num_tiles);
    cb_wait_front(in1_scalar_cb, 1);
    uint32_t in0_index = 0;
    for (uint32_t g = 0; g < granularity; ++g) {
        acquire_dst();
        for (uint32_t i = 0; i < dst_tiles; ++i) {
            mul_tiles_bcast_scalar(in0_cb, in1_scalar_cb, in0_index, 0, i);
            in0_index++;
        }
        for (uint32_t i = 0; i < dst_tiles; ++i) {
            pack_tile(i, in0_cb);
        }
        release_dst();
    }
    cb_pop_front(in0_cb, num_tiles);
    cb_reserve_back(in0_cb, num_tiles);
    cb_push_back(in0_cb, num_tiles);
}

/**
 * in0_cb += in1_cb
 */
// One DST acquire per tile costs more than the add it guards. MEASURED on whglx card 3 (WH) by
// ablation at the Boltz-2 512 aa triangle-attention shape (`perf/b2z_sdpa_floor/ablate_512.py`):
// removing this one eltwise add took 1.373 ms off a 6.809 ms op -- 20.2 % -- while removing the
// SFPU exponential over the SAME 128 tiles per chunk took 0.276 ms, 4.1 %. An add cannot cost 5x an
// exp; what it costs is 14 592 acquire/release round-trips per core, each one a full math-to-pack
// barrier that leaves the two threads with nothing to overlap. Every other block helper in this
// file already batches (`STATS_GRANULARITY`, `SUB_EXP_GRANULARITY`, `MUL_BCAST_GRANULARITY`); this
// one was the transcription's last per-tile loop.
//
// ADD_BLOCK_GRANULARITY is the number of tiles per acquire, priced by `sdpa_generic.valid_granularity`
// against the same DST budget the other helpers use, so it cannot exceed what DST holds. 1 restores
// the per-tile loop verbatim and is how the A/B reaches the incumbent. Bit-exact either way: the
// same tiles are added in the same order and packed in the same order, only the barrier moves.
#ifndef ADD_BLOCK_GRANULARITY
#define ADD_BLOCK_GRANULARITY 1
#endif

template <bool pop_in1 = true>
void add_block_inplace(uint32_t in0_cb, uint32_t in1_cb, uint32_t num_tiles,
                       uint32_t in1_base = 0) {
    // Precondition: in0_cb and in1_cb have num_tiles produced
    // Postcondition: in0_cb has num_tiles produced
    // Postcondition: in1_cb has num_tiles consumed

    add_tiles_init(in0_cb, in1_cb);
    cb_wait_front(in0_cb, num_tiles);
    cb_wait_front(in1_cb, in1_base + num_tiles);
#if ADD_BLOCK_GRANULARITY == 1
    for (uint32_t i = 0; i < num_tiles; i++) {
        acquire_dst();
        add_tiles(in0_cb, in1_cb, i, in1_base + i, 0);
        pack_tile(0, in0_cb);
        release_dst();
    }
#else
    // in0 is read and written in place, but a group reads tiles [i, i+n) and writes the same
    // [i, i+n): the next group's unpack touches [i+n, i+2n), which this group's pack never wrote.
    // So the pack of group g may overlap the unpack of group g+1 without a hazard, which is the
    // whole point of splitting acquire from wait.
    for (uint32_t i = 0; i < num_tiles; i += ADD_BLOCK_GRANULARITY) {
        const uint32_t n = (num_tiles - i < ADD_BLOCK_GRANULARITY) ? (num_tiles - i)
                                                                   : ADD_BLOCK_GRANULARITY;
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            add_tiles(in0_cb, in1_cb, i + j, in1_base + i + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile(j, in0_cb);
        }
        tile_regs_release();
    }
#endif

    cb_pop_front(in0_cb, num_tiles);
    if (pop_in1) {
        cb_pop_front(in1_cb, num_tiles);
    }
    cb_reserve_back(in0_cb, num_tiles);
    cb_push_back(in0_cb, num_tiles);
}

void mul_tiles_bcast_cols_inplace(uint32_t in0_cb, uint32_t in1_cb, uint32_t num_tiles) {
    /**
     * Given in0_cb and in1_cb, multiply each tile of in0_cb by the corresponding tile of in1_cb
     * and bcast cols of in1_cb.
     */
    // Precondition: in0_cb and in1_cb have num_tiles produced
    // Postcondition: in0_cb has num_tiles produced
    // Postcondition: in1_cb has num_tiles produced

    mul_bcast_cols_init_short(in0_cb, in1_cb);
    cb_wait_front(in0_cb, num_tiles);
    cb_wait_front(in1_cb, num_tiles);
    for (uint32_t i = 0; i < num_tiles; i++) {
        acquire_dst();
        mul_tiles_bcast_cols(in0_cb, in1_cb, 0, i, 0);
        cb_pop_front(in0_cb, 1);
        cb_reserve_back(in0_cb, 1);
        pack_tile(0, in0_cb);
        cb_push_back(in0_cb, 1);
        release_dst();
    }
}

/**
 * in0_cb *= in1_cb
 */
void mul_block_inplace(uint32_t in0_cb, uint32_t in1_cb, uint32_t num_tiles) {
    // Precondition: in0_cb and in1_cb have num_tiles produced
    // Postcondition: in0_cb has num_tiles produced
    // Postcondition: in1_cb has num_tiles produced

    mul_tiles_init(in0_cb, in1_cb);
    cb_wait_front(in0_cb, num_tiles);
    cb_wait_front(in1_cb, num_tiles);
    for (uint32_t i = 0; i < num_tiles; i++) {
        invalidate_l1_cache();
        acquire_dst();
        mul_tiles(in0_cb, in1_cb, 0, i, 0);
        cb_pop_front(in0_cb, 1);
        cb_reserve_back(in0_cb, 1);
        pack_tile(0, in0_cb);
        cb_push_back(in0_cb, 1);
        release_dst();
    }
}

#if defined(TRISC_MATH) || defined(TRISC_PACK)

constexpr auto bits = [](float x) constexpr { return __builtin_bit_cast(std::uint32_t, x); };
constexpr auto lo16 = [](float x) constexpr { return static_cast<std::uint16_t>(bits(x) & 0xFFFFu); };
constexpr auto hi16 = [](float x) constexpr { return static_cast<std::uint16_t>(bits(x) >> 16); };

#ifdef ARCH_WORMHOLE
#define ADDR_MOD_X ADDR_MOD_3
#else
#define ADDR_MOD_X ADDR_MOD_7
#endif

ALWI void INSERT_SFPNOP() {
#ifdef ARCH_WORMHOLE
    TTI_SFPNOP;
#endif
}

template <bool USE_SFPARECIP_INSTR, int POLY_DEGREE>
constexpr bool can_preload_ln2_constants() {
#ifdef ARCH_WORMHOLE
    return false;
#else
    return (USE_SFPARECIP_INSTR || POLY_DEGREE == 1 || POLY_DEGREE == 2);
#endif
}

/**
 * Computes exp(x) using polynomial approximation after range reduction.
 *
 * Scales by configured factor, then reduces to exp(r) * 2^k
 * where r = x - k*ln(2). Uses either SFPARECIP instruction or multi-term polynomial (degree 1-4)
 * to compute exp(r), then reconstructs full result via exponent manipulation,
 * clamping the exponent to handle large positive or negative inputs.
 *
 * @tparam USE_SFPARECIP_INSTR Use hardware SFPARECIP instruction (true) or polynomial evaluation (false). Only
 * supported on Blackhole.
 * @tparam SCALE_EN Apply scaling factor from LREG to input values
 * @tparam ITERATIONS Number of 32-element vectors to process per tile
 * @tparam POLY_DEGREE Polynomial degree (1-4) when USE_SFPARECIP_INSTR=false; higher improves accuracy
 * @tparam IS_FP32_DEST_ACC_EN Float32 accumulation to dest register enabled.
 * @tparam SCALE_BF16 Bfloat16 scale factor represented as uint16_t.
 */
template <
    bool SCALE_EN,
    int ITERATIONS,
    bool USE_SFPARECIP_INSTR,
    int POLY_DEGREE,
    bool IS_FP32_DEST_ACC_EN,
    uint16_t SCALE_BF16>
void calculate_exponential_polynomial() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 0},
    }
        .set(ADDR_MOD_7);

    constexpr float LN2_RECIP = 1.44269504088896340736f;  // 1/ln(2)
    constexpr float M_LN2 = -0.69314718055994530942f;     // -ln(2)

    if constexpr (!USE_SFPARECIP_INSTR) {
        static_assert(POLY_DEGREE >= 1 && POLY_DEGREE <= 4);

        // Evaluate polynomial f(x) = c0 + c1 * x + c2 * x^2 + ... using Horner's method.
        constexpr float c0 = (POLY_DEGREE == 1)   ? 1.03022936050163882354355235184958220293399209290987f
                             : (POLY_DEGREE == 2) ? 0.999848792924395313327307061545061386175496934006f
                             : (POLY_DEGREE == 3) ? 0.99992449655091231753798502608929170703152709521188f
                                                  : 1.0000001510806179002040134468008959160576106495165f;
        constexpr float c1 = (POLY_DEGREE == 1)   ? 1.0201394465967894800285756834161653337107187804001f
                             : (POLY_DEGREE == 2) ? 1.01508760098521056684783640695492761469306929535975f
                             : (POLY_DEGREE == 3) ? 0.99993960415029750534472970577402987498389428593233f
                                                  : 0.99996228117047652035114096488703457970402030983204f;
        constexpr float c2 = (POLY_DEGREE == 2)   ? 0.50628367056745568861842335616023694454759126020461f
                             : (POLY_DEGREE == 3) ? 0.50502329058055065591138054839814880512001604099324f
                                                  : 0.49998365704615426417337683145647067790385638465486f;
        constexpr float c3 = (POLY_DEGREE == 3) ? 0.16817330195731531429790827442800245470170482723302f
                                                : 0.16792157982882225102649214918047336097544632172075f;
        constexpr float c4 = 4.1959439860014343843000081999668024587178974865521e-2;

        // Load polynomial coefficients.
        if constexpr (POLY_DEGREE >= 4) {
            TTI_SFPLOADI(p_sfpu::LREG3, 0xA, lo16(c4));
            TTI_SFPLOADI(p_sfpu::LREG3, 0x8, hi16(c4));
        }
        if constexpr (POLY_DEGREE >= 3) {
            TTI_SFPLOADI(p_sfpu::LREG4, 0xA, lo16(c3));
            TTI_SFPLOADI(p_sfpu::LREG4, 0x8, hi16(c3));
        }
        if constexpr (POLY_DEGREE >= 2) {
            TTI_SFPLOADI(p_sfpu::LREG5, 0xA, lo16(c2));
            TTI_SFPLOADI(p_sfpu::LREG5, 0x8, hi16(c2));
        }
        if constexpr (POLY_DEGREE >= 1) {
            TTI_SFPLOADI(p_sfpu::LREG6, 0xA, lo16(c1));
            TTI_SFPLOADI(p_sfpu::LREG6, 0x8, hi16(c1));
            TTI_SFPLOADI(p_sfpu::LREG7, 0xA, lo16(c0));
            TTI_SFPLOADI(p_sfpu::LREG7, 0x8, hi16(c0));
        }
    }

    if constexpr (can_preload_ln2_constants<USE_SFPARECIP_INSTR, POLY_DEGREE>()) {
        TTI_SFPLOADI(p_sfpu::LREG3, 0xA, lo16(LN2_RECIP));
        TTI_SFPLOADI(p_sfpu::LREG3, 0x8, hi16(LN2_RECIP));
        TTI_SFPLOADI(p_sfpu::LREG4, 0xA, lo16(M_LN2));
        TTI_SFPLOADI(p_sfpu::LREG4, 0x8, hi16(M_LN2));
    }

    for (int d = 0; d < ITERATIONS; d++) {
        // Load the input.
        constexpr uint8_t input_type = IS_FP32_DEST_ACC_EN ? InstrModLoadStore::FP32 : InstrModLoadStore::FP16B;
        TTI_SFPLOAD(p_sfpu::LREG2, input_type, ADDR_MOD_X, 0);

        if constexpr (SCALE_EN) {
            TTI_SFPLOADI(p_sfpu::LREG0, 0, SCALE_BF16);
            TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
            INSERT_SFPNOP();
        }

        // Multiply by 1/ln(2) and round.
        if constexpr (can_preload_ln2_constants<USE_SFPARECIP_INSTR, POLY_DEGREE>()) {
            TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        } else {
            TTI_SFPLOADI(p_sfpu::LREG1, 0xA, lo16(LN2_RECIP));
            TTI_SFPLOADI(p_sfpu::LREG1, 0x8, hi16(LN2_RECIP));
            TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        }
        INSERT_SFPNOP();
        TTI_SFP_STOCH_RND(
            0, 0, 0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSTOCHRND_MOD1_FP32_TO_INT8);  // Clamp to [-127,+127].
        TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, 0);

        if constexpr (USE_SFPARECIP_INSTR) {
#ifdef ARCH_BLACKHOLE
            // Calculate floor(x) by setting v=v-1 if v>u.
            TTI_SFPGT(0, p_sfpu::LREG0, p_sfpu::LREG1, 1);                                    // SFPGT_MOD1_SET_CC
            TTI_SFPMAD(p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG1, 2);  // SFPMAD_MOD1_NEGATE_VC
            TTI_SFPENCC(0, 0, 0, 0);

            // Calculate exp(x - k*ln2).
            TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG2, p_sfpu::LREG0, 0);
            TTI_SFPARECIP(0, p_sfpu::LREG0, p_sfpu::LREG0, 2);
#else
            ASSERT(false);  // TTI_SFPARECIP instruction only supported on Blackhole".
#endif
        } else {
            if constexpr (can_preload_ln2_constants<USE_SFPARECIP_INSTR, POLY_DEGREE>()) {
                TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG2, p_sfpu::LREG0, 0);
            } else {
                TTI_SFPLOADI(p_sfpu::LREG0, 0xA, lo16(M_LN2));
                TTI_SFPLOADI(p_sfpu::LREG0, 0x8, hi16(M_LN2));
                TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
            }
            INSERT_SFPNOP();

            // Calculate polynomial.
            if constexpr (POLY_DEGREE == 1) {
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG6, p_sfpu::LREG7, p_sfpu::LREG0, 0);
            } else if constexpr (POLY_DEGREE == 2) {
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG6, p_sfpu::LREG2, 0);
                INSERT_SFPNOP();
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG7, p_sfpu::LREG0, 0);
            } else if constexpr (POLY_DEGREE == 3) {
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG2, 0);
                INSERT_SFPNOP();
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG6, p_sfpu::LREG2, 0);
                INSERT_SFPNOP();
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG7, p_sfpu::LREG0, 0);
            } else {  // degree 4.
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LREG2, 0);
                INSERT_SFPNOP();
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG5, p_sfpu::LREG2, 0);
                INSERT_SFPNOP();
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG6, p_sfpu::LREG2, 0);
                INSERT_SFPNOP();
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG7, p_sfpu::LREG0, 0);
            }
            INSERT_SFPNOP();
        }

        // Multiply by 2^k.
        TT_SFPADDI(0x42fe, p_sfpu::LREG1, 0);  // Add 127.
        INSERT_SFPNOP();
        TTI_SFP_STOCH_RND(0, 0, 0, p_sfpu::LREG1, p_sfpu::LREG2, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8);
        TTI_SFPSETEXP(0, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
        INSERT_SFPNOP();

        // Handle underflow: if k == 0, exp(x) = 0 (fixes -inf case).
        TTI_SFPSETCC(0, p_sfpu::LREG1, 0, 6);  // Set LaneFlags = (LREG1 == 0) and enable CC.
        TTI_SFPLOADI(p_sfpu::LREG2, 0, 0);     // LREG2 = 0 ONLY for lanes where LREG1 == 0.
        TTI_SFPENCC(0, 0, 0, 0);               // Disable CC and clear LaneFlags - ALL lanes active again.

        // Store the result.
        if constexpr (!IS_FP32_DEST_ACC_EN) {
            // LRegs work on float32 data. If DST is bfloat16 then SFPSTORE will truncate it
            // so convert to bfloat16 using round-to-nearest-even.
            TTI_SFP_STOCH_RND(0, 0, 0, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
        }
        TTI_SFPSTORE(p_sfpu::LREG2, input_type, ADDR_MOD_X, 0);
        TTI_INCRWC(0, 4, 0, 0);  // Skip odd columns.
    }
}

/**
 * exp_tile on only the columns 0:8 of a face
 */
template <bool SDPA_EXP_APPROX_MODE, uint16_t scale_bf16>
void calculate_exponential_first_column() {
    constexpr int ITERATIONS_HALF_FACE = 4;
    if constexpr (SDPA_EXP_APPROX_MODE) {
        for (int d = 0; d < ITERATIONS_HALF_FACE; d++) {
            sfpi::vFloat val = sfpi::dst_reg[0];
            sfpi::vFloat result = ckernel::sfpu::
                _calculate_exponential_piecewise_<EXP_APPROX_MODE, true /*SCALE_EN*/, true /*SKIP_POSITIVE_CHECK*/>(
                    val, scale_bf16);
            sfpi::dst_reg[0] = result;

            // Stride by 2 to skip columns 8:16 of the face
            sfpi::dst_reg += 2;
        }
    } else {
        constexpr int polynomial_degree = DST_ACCUM_MODE ? 4 : 2;
        calculate_exponential_polynomial<
            true,
            ITERATIONS_HALF_FACE,
            false,
            polynomial_degree,
            DST_ACCUM_MODE,
            scale_bf16>();
    }
}

template <bool SDPA_EXP_APPROX_MODE, uint16_t scale_bf16>
void exp_tile_first_column(uint32_t idst) {
    _llk_math_eltwise_unary_sfpu_params_<false /*APPROXIMATE*/>(
        calculate_exponential_first_column<SDPA_EXP_APPROX_MODE, scale_bf16>, idst, (int)VectorMode::C);
}
#endif  // defined(TRISC_MATH) || defined(TRISC_PACK)

/**
 * out_cb = exp((in0_cb - in1_cb) * scale_fp32)
 */
template <uint32_t scale_fp32>
void sub_exp_block(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb, uint32_t num_tiles) {
    // Precondition: in0_cb and in1_cb have num_tiles produced
    // Postcondition: out_cb has num_tiles produced
    // Postcondition: in0_cb and in1_cb has num_tiles produced

    sub_tiles_init(in0_cb, in1_cb);
    exp_tile_init<EXP_APPROX_MODE, false>();
    cb_wait_front(in0_cb, num_tiles);
    cb_wait_front(in1_cb, num_tiles);
    cb_reserve_back(out_cb, num_tiles);

    // Convert scale_fp32 to bf16 scale
    constexpr uint16_t scale_bf16 = scale_fp32 >> 16;

    for (uint32_t i = 0; i < num_tiles; i++) {
        invalidate_l1_cache();
        acquire_dst();
        sub_tiles(in0_cb, in1_cb, i, i, 0);
        MATH((exp_tile_first_column<EXP_APPROX_MODE, scale_bf16>(0)));
        pack_tile(0, out_cb);
        cb_push_back(out_cb, 1);
        release_dst();
    }
}

#ifdef TRISC_MATH
/**
 * The custom SFPI LLK function computes the following operation:
 * cur_max = max(prev_max, worker_max)
 * cur_sum = exp((worker_max - cur_max) * scale) * worker_sum + exp((prev_max - cur_max) * scale) * prev_sum
 * There are 4 results produced:
 * 1. exp_max_diff = exp((worker_max - cur_max) * scale), produced in dst_reg[prev_max_base_idx]
 * 2. exp_max_diff_2 = exp((prev_max - cur_max) * scale), produced in dst_reg[worker_max_base_idx]
 * 3. cur_sum produced in dst_reg[prev_sum_base_idx]
 * 4. cur_max produced in dst_reg[cur_max_base_idx]
 * fused_max_sub_exp_add_tile
 */
template <bool SDPA_EXP_APPROX_MODE>
void calculate_fused_max_sub_exp_add_tile(int scale_bf16) {
    constexpr int ITERATIONS_HALF_FACE = 4;
    constexpr uint32_t prev_max_base_idx = 0;      // dst_reg_0 (Tile 0)
    constexpr uint32_t worker_max_base_idx = 32;   // dst_reg_1 (Tile 1)
    constexpr uint32_t cur_max_base_idx = 64;      // dst_reg_2 (Tile 2)
    constexpr uint32_t prev_sum_base_idx = 96;     // dst_reg_3 (Tile 3)
    constexpr uint32_t worker_sum_base_idx = 128;  // dst_reg_4 (Tile 4)

    for (int d = 0; d < ITERATIONS_HALF_FACE; d++) {
        // Load inputs for this vector-slot into temporaries to avoid aliasing on dst_reg
        sfpi::vFloat prev_max_vec = sfpi::dst_reg[prev_max_base_idx];
        sfpi::vFloat worker_max_vec = sfpi::dst_reg[worker_max_base_idx];
        sfpi::vFloat prev_sum_vec = sfpi::dst_reg[prev_sum_base_idx];
        sfpi::vFloat worker_sum_vec = sfpi::dst_reg[worker_sum_base_idx];
        v_if(prev_max_vec < worker_max_vec) { sfpi::dst_reg[cur_max_base_idx] = worker_max_vec; }
        v_else { sfpi::dst_reg[cur_max_base_idx] = prev_max_vec; }
        v_endif;
        sfpi::vFloat cur_max = sfpi::dst_reg[cur_max_base_idx];

        // Compute differences
        sfpi::vFloat diff_prev = prev_max_vec - cur_max;
        sfpi::vFloat diff_worker = worker_max_vec - cur_max;

        // Exponentials of differences
        sfpi::vFloat exp_prev = ckernel::sfpu::
            _calculate_exponential_piecewise_<EXP_APPROX_MODE, true /*SCALE_EN*/, true /*SKIP_POSITIVE_CHECK*/>(
                diff_prev, scale_bf16);
        sfpi::vFloat exp_worker = ckernel::sfpu::
            _calculate_exponential_piecewise_<EXP_APPROX_MODE, true /*SCALE_EN*/, true /*SKIP_POSITIVE_CHECK*/>(
                diff_worker, scale_bf16);

        // Store exponentials for optional debug/pack-out
        sfpi::dst_reg[prev_max_base_idx] = exp_prev;
        sfpi::dst_reg[worker_max_base_idx] = exp_worker;

        // cur_sum = exp(worker_max - cur_max) * worker_sum + exp(prev_max - cur_max) * prev_sum
        sfpi::dst_reg[worker_sum_base_idx] = exp_worker * worker_sum_vec;
        sfpi::dst_reg[prev_sum_base_idx] = exp_prev * prev_sum_vec;
        sfpi::vFloat corr_worker_sum = sfpi::dst_reg[worker_sum_base_idx];
        sfpi::vFloat corr_prev_sum = sfpi::dst_reg[prev_sum_base_idx];
        sfpi::vFloat corr_sum = corr_worker_sum + corr_prev_sum;
        sfpi::dst_reg[prev_sum_base_idx] = corr_sum;
        sfpi::dst_reg += 2;
    }
}

template <bool SDPA_EXP_APPROX_MODE, int vector_mode = (int)VectorMode::C>
void fused_max_sub_exp_add_tile(uint32_t idst, int scale_bf16) {
    _llk_math_eltwise_unary_sfpu_params_<false /*APPROXIMATE*/>(
        calculate_fused_max_sub_exp_add_tile<SDPA_EXP_APPROX_MODE>, idst, vector_mode, scale_bf16);
}
#endif

template <uint32_t scale_fp32, int vector_mode = (int)VectorMode::C>
void correction_block(
    uint32_t cb_worker_max,
    uint32_t cb_worker_sum,
    uint32_t cb_cur_max,
    uint32_t cb_prev_max,
    uint32_t cb_cur_sum,
    uint32_t cb_prev_sum,
    uint32_t cb_exp_max_diff,
    uint32_t cb_exp_max_diff_2,
    uint32_t num_head_tiles) {
    cb_wait_front(cb_worker_max, num_head_tiles);
    cb_wait_front(cb_worker_sum, num_head_tiles);
    cb_wait_front(cb_prev_max, num_head_tiles);
    cb_wait_front(cb_prev_sum, num_head_tiles);

    cb_reserve_back(cb_cur_max, num_head_tiles);
    cb_reserve_back(cb_cur_sum, num_head_tiles);
    cb_reserve_back(cb_exp_max_diff, num_head_tiles);
    cb_reserve_back(cb_exp_max_diff_2, num_head_tiles);

    constexpr uint32_t dst_reg_0 = 0;  // dst_reg_0 is used for prev_max
    constexpr uint32_t dst_reg_1 = 1;  // dst_reg_1 is used for worker_max
    constexpr uint32_t dst_reg_2 = 2;  // dst_reg_2 is used for cur_max
    constexpr uint32_t dst_reg_3 = 3;  // dst_reg_3 is used for prev_sum, returns cur_sum
    constexpr uint32_t dst_reg_4 = 4;  // dst_reg_4 is used for worker_sum

    // convert scale from fp32 to bf16
    constexpr uint16_t scale_bf16 = scale_fp32 >> 16;

    for (uint32_t i = 0; i < num_head_tiles; i++) {
        acquire_dst();
        copy_tile_to_dst_init_short(cb_worker_max);
        exp_tile_init<EXP_APPROX_MODE, false>();
        copy_tile(cb_prev_max, i, dst_reg_0);
        copy_tile(cb_worker_max, i, dst_reg_1);
        copy_tile(cb_prev_sum, i, dst_reg_3);
        copy_tile(cb_worker_sum, i, dst_reg_4);
        MATH((fused_max_sub_exp_add_tile<EXP_APPROX_MODE, vector_mode>(0, scale_bf16)));
        pack_tile(dst_reg_0, cb_exp_max_diff);
        pack_tile(dst_reg_1, cb_exp_max_diff_2);
        pack_tile(dst_reg_2, cb_cur_max);
        pack_tile(dst_reg_3, cb_cur_sum);
        cb_push_back(cb_cur_max, 1);
        cb_push_back(cb_cur_sum, 1);
        cb_push_back(cb_exp_max_diff, 1);
        cb_push_back(cb_exp_max_diff_2, 1);
        release_dst();
    }
    cb_pop_front(cb_prev_sum, num_head_tiles);
    cb_pop_front(cb_worker_sum, num_head_tiles);
}

/**
 * in_cb -> out_cb
 */
template <bool pop_in_cb>
void move_block(uint32_t in_cb, uint32_t out_cb, uint32_t num_tiles) {
    // Precondition: in_cb has num_tiles produced
    // Precondition: out_cb has num_tiles free
    // Postcondition: in_cb has num_tiles consumed
    // Postcondition: out_cb has num_tiles produced

    copy_tile_to_dst_init_short(in_cb);

    cb_wait_front(in_cb, num_tiles);
    cb_reserve_back(out_cb, num_tiles);

#pragma GCC unroll 0
    for (uint32_t i = 0; i < num_tiles; i++) {
        acquire_dst();
        copy_tile(in_cb, i, 0 /*dst*/);
        pack_tile(0, out_cb);
        cb_push_back(out_cb, 1);
        release_dst();
    }
    if (pop_in_cb) {
        cb_pop_front(in_cb, num_tiles);
    }
}

void copy_block(uint32_t in_cb, uint32_t out_cb, uint32_t num_tiles) {
    // Precondition: in_cb has num_tiles produced
    // Precondition: out_cb has num_tiles free
    // Postcondition: in_cb has num_tiles consumed
    // Postcondition: out_cb has num_tiles produced
    copy_tile_to_dst_init_short(in_cb);
    cb_wait_front(in_cb, num_tiles);
    cb_reserve_back(out_cb, num_tiles);
#pragma GCC unroll 0
    for (uint32_t i = 0; i < num_tiles; i++) {
        acquire_dst();
        copy_tile(in_cb, i, 0 /*dst*/);
        pack_tile(0, out_cb);
        cb_push_back(out_cb, 1);
        release_dst();
    }
    cb_pop_front(in_cb, num_tiles);
}

void log_block(uint32_t in_cb, uint32_t out_cb, uint32_t num_tiles) {
    copy_tile_to_dst_init_short(in_cb);
    log_tile_init();
    cb_wait_front(in_cb, num_tiles);
    cb_reserve_back(out_cb, num_tiles);

    for (uint32_t i = 0; i < num_tiles; i++) {
        acquire_dst();
        copy_tile(in_cb, i, 0 /*dst*/);
        log_tile(0);
        pack_tile(0, out_cb);
        cb_push_back(out_cb, 1);
        release_dst();
    }
}

void sigmoid_sub(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb, uint32_t num_tiles) {
    // out_cb = sigmoid(in0_cb - in1_cb)
    /**
     * sigmoid(x) is accurately implemented as 1 / (1 + exp(-x))
     * This function manually implements the composite, accurate sigmoid.
     *
     * Each input tile has only the first column containing valid data, so VectorMode::C is a useful optimization.
     */
    cb_wait_front(in0_cb, num_tiles);
    cb_wait_front(in1_cb, num_tiles);
    cb_reserve_back(out_cb, num_tiles);
    sub_tiles_init(in0_cb, in1_cb);
    exp_tile_init<false, false>();
    // recip_tile_init<false>(); // Can omit this because accurate exp_tile_init performs reduce_tile_init

    for (uint32_t i = 0; i < num_tiles; i++) {
        acquire_dst();
        sub_tiles(in0_cb, in1_cb, i, i, 0);
        // exp_tile<false, false, true /*SCALE_EN*/>(0, (int)VectorMode::C, (uint16_t)0xBF80 /*bf16(-1.0) scale*/);
        MATH((exp_tile_first_column<false /*APPROX_MODE*/, (uint16_t)0xBF80 /*bf16(-1.0) scale*/>(0)));
        // add_unary_tile(0, 0x3F800000); // Call the LLK directly to get access to VectorMode argument
        MATH((llk_math_eltwise_unary_sfpu_binop_with_scalar<APPROX, ADD_UNARY>(0, 0x3F800000, (int)VectorMode::C)));
        // recip_tile<false>(0, (int)VectorMode::C);
        MATH((recip_tile_first_column<false>(0)));
        pack_tile(0, out_cb);
        release_dst();
    }
    cb_push_back(out_cb, num_tiles);
}

#ifdef TRISC_MATH
/**
 * softplus_tile on only the columns 0:8 of a face
 */
template <bool SDPA_EXP_APPROX_MODE>
void calculate_softplus_first_column(uint param0, uint param1, uint param2) {
    constexpr int ITERATIONS_HALF_FACE = 4;
    float beta = ckernel::sfpu::Converter::as_float(param0);
    float beta_reciprocal = ckernel::sfpu::Converter::as_float(param1);
    float threshold = ckernel::sfpu::Converter::as_float(param2);
    for (int d = 0; d < ITERATIONS_HALF_FACE; d++) {
        ckernel::sfpu::calculate_softplus_body<APPROX>(beta, beta_reciprocal, threshold);
        sfpi::dst_reg += 2;
    }
}

void softplus_tile_first_column(uint32_t idst, uint beta, uint beta_reciprocal, uint threshold) {
    _llk_math_eltwise_unary_sfpu_params_<APPROX /*APPROXIMATE*/>(
        calculate_softplus_first_column<APPROX>, idst, (int)VectorMode::C, beta, beta_reciprocal, threshold);
}
#endif

void logsigmoid_sub(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb, uint32_t num_tiles) {
    // out_cb = logsigmoid(in0_cb - in1_cb)
    // Implemented as softplus for numerical stability. logsigmoid(x) = -softplus(-x)
    cb_wait_front(in0_cb, num_tiles);
    cb_wait_front(in1_cb, num_tiles);
    cb_reserve_back(out_cb, num_tiles);
    sub_tiles_init(in0_cb, in1_cb);
    softplus_tile_init();
    constexpr uint32_t const_1_fp32 = 0x3F800000;
    constexpr uint32_t const_20_fp32 = 0x41A00000;

    for (uint32_t i = 0; i < num_tiles; i++) {
        acquire_dst();
        // Negate input to softplus by swapping inputs to sub
        sub_tiles(in1_cb, in0_cb, i, i, 0);
        // softplus_tile(0, 0x3F800000, 0x3F800000, 0x41A00000);  // beta, beta_reciprocal, threshold
        // MATH((llk_math_eltwise_unary_sfpu_softplus<APPROX>(
        //     0,
        //     const_1_fp32 /*beta*/,
        //     const_1_fp32 /*beta_reciprocal*/,
        //     const_20_fp32 /*threshold*/,
        //     (int)VectorMode::C)));

        MATH((softplus_tile_first_column(0, const_1_fp32, const_1_fp32, const_20_fp32)));
        // Negate the output of softplus
        negative_tile(0);
        pack_tile(0, out_cb);
        release_dst();
    }
    cb_push_back(out_cb, num_tiles);
}

/**
 * out_cb = in0_cb - in1_cb
 * Compile with size optimization to prevent binary size exceeding the limit.
 */
__attribute__((optimize("Os"))) void sub_block(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb, uint32_t num_tiles) {
    cb_wait_front(in0_cb, num_tiles);
    cb_wait_front(in1_cb, num_tiles);
    cb_reserve_back(out_cb, num_tiles);
    sub_tiles_init(in0_cb, in1_cb);

    for (uint32_t i = 0; i < num_tiles; i++) {
        acquire_dst();
        sub_tiles(in0_cb, in1_cb, i, i, 0);
        pack_tile(0, out_cb);
        release_dst();
    }
    cb_push_back(out_cb, num_tiles);
}

#ifdef FUSE_QKV
/**
 * ROOF Phase A: one (batch, head) slice of the qkv projection, done inside the consumer.
 *
 * in0_cb holds M x K tiles of the pre-projection pair tensor and is left in place -- q, k and v are
 * three passes over the same resident block. in1_cb holds the head's three K x N weight slices laid
 * q|k|v; in1_base selects one and it is never popped.
 *
 * The whole K = Ct contraction is one block with an N-wide, SUBBLOCK_H-tall subblock, which is what
 * `_MM_BLOCK[(4, 12)] = (4, 4, 1, 4, 1)` already does at this site -- so every output element is
 * accumulated in the order the standalone projection accumulates it. What is NOT the same is the
 * accumulator width: the standalone matmul runs with fp32_dest_acc_en on and this kernel's own ckc
 * decides it here.
 */
template <uint32_t M, uint32_t K, uint32_t N, uint32_t SUBBLOCK_H>
ALWI void project_into(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb, uint32_t in1_base) {
    mm_block_init_short(in0_cb, in1_cb, false /*transpose*/, N /*ct_dim*/, SUBBLOCK_H /*rt_dim*/,
                        K /*kt_dim*/);
    reconfig_data_format(in1_cb, in0_cb);
    cb_reserve_back(out_cb, M * N);
    uint32_t in0_index_offset = 0;
    for (uint32_t sub = 0; sub < M / SUBBLOCK_H; ++sub) {
        tile_regs_acquire();
        uint32_t in0_index = in0_index_offset;
        uint32_t in1_index = in1_base;
        for (uint32_t inner = 0; inner < K; ++inner) {
            matmul_block(in0_cb, in1_cb, in0_index, in1_index, 0 /*dst*/, false, N, SUBBLOCK_H, K);
            in0_index++;
            in1_index += N;
        }
        tile_regs_commit();
        tile_regs_wait();
        uint32_t dst_idx = 0;
        for (uint32_t r = 0; r < SUBBLOCK_H; ++r) {
            const uint32_t out_row = (sub * SUBBLOCK_H + r) * N;
            for (uint32_t c = 0; c < N; ++c) {
                pack_tile<true>(dst_idx++, out_cb, out_row + c);
            }
        }
        tile_regs_release();
        in0_index_offset += SUBBLOCK_H * K;
    }
    cb_push_back(out_cb, M * N);
}
#endif

#if defined(QK_MASK_PRELOAD) && defined(QK_SEED_SRCB)
// QK_SEED_SRCB (tt_bio.triatt_sdpa._SEED_SRCB): the mask seed of the QK^T stage through SrcB instead of SrcA.
// The stock seed re-programs the datacopy and then the whole matmul (both MOPs, the replay buffer, seven addr
// mods) for every subblock, and it queues its mask tiles on the SrcA unpacker behind the K tiles. Here a mask
// tile is one UNPACR into SrcB under the matmul's own unpack configuration (the mask shares Q's data format,
// the host checks it), and 16 MOVB2D carry it to DST. Nothing is re-programmed, the transposing SrcA path is
// not touched, and the values are the stock seed's: same tile, same DST rows, before the same MVMULs.
// Values of the switch: 1 the seed above; 2 its moves replayed (S2); 3 its tiles stepped inside the Tensix (S4);
// 4 both.
#define SEED_REPLAY_MOVES (QK_SEED_SRCB == 2 || QK_SEED_SRCB == 4)
#define SEED_STEP_TILES (QK_SEED_SRCB >= 3)
#ifdef TRISC_UNPACK
inline void seed_unpack_srcb(uint32_t cb, uint32_t tile_index) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    const uint32_t operand_id = get_operand_id(cb);
    const uint32_t address = get_local_cb_interface(operand_id).fifo_rd_ptr - 1 +
                             get_local_cb_interface(operand_id).fifo_page_size * tile_index;
    auto cfg = get_cfg_pointer();
    wait_for_next_context(2);
    cfg[(unp_cfg_context == 0) ? THCON_SEC1_REG3_Base_address_ADDR32 : THCON_SEC1_REG3_Base_cntx1_address_ADDR32] =
        address;
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    // The matmul's own in0 unpack: a whole tile into SrcB, valid set.
    TTI_UNPACR(SrcB, 0, 0, 0, 0, 1 /*OvrdThreadId*/, 1 /*Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
#if SEED_STEP_TILES
// S4 (_SEED_SRCB=3, or 4 with the replayed moves): one TRISC round trip a subblock row instead of one a tile.
// The first mask tile's address goes into the context's SrcB base register as above; the tiles behind it are
// reached the way the matmul reaches its own (llk_unpack_AB_matmul.h), by stepping that register one tile on
// inside the Tensix. TILE_SIZE_B is unpacker 1's tile size, and the mask shares Q's format.
inline void seed_unpack_srcb_row(uint32_t cb, uint32_t tile_index, uint32_t count) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    const uint32_t operand_id = get_operand_id(cb);
    const uint32_t address = get_local_cb_interface(operand_id).fifo_rd_ptr - 1 +
                             get_local_cb_interface(operand_id).fifo_page_size * tile_index;
    auto cfg = get_cfg_pointer();
    wait_for_next_context(2);
    cfg[(unp_cfg_context == 0) ? THCON_SEC1_REG3_Base_address_ADDR32 : THCON_SEC1_REG3_Base_cntx1_address_ADDR32] =
        address;
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    for (uint32_t c = 0; c < count; c++) {
        TTI_UNPACR(SrcB, 0, 0, 0, 0, 1 /*OvrdThreadId*/, 1 /*Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        if (c + 1 < count) {
            if (unp_cfg_context == 0) {
                TTI_RDCFG(p_gpr_unpack::TMP0, THCON_SEC1_REG3_Base_address_ADDR32);
                TTI_ADDDMAREG(0, p_gpr_unpack::TMP0, p_gpr_unpack::TMP0, p_gpr_unpack::TILE_SIZE_B);
                TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
                TTI_WRCFG(p_gpr_unpack::TMP0, 0, THCON_SEC1_REG3_Base_address_ADDR32);
            } else {
                TTI_RDCFG(p_gpr_unpack::TMP0, THCON_SEC1_REG3_Base_cntx1_address_ADDR32);
                TTI_ADDDMAREG(0, p_gpr_unpack::TMP0, p_gpr_unpack::TMP0, p_gpr_unpack::TILE_SIZE_B);
                TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
                TTI_WRCFG(p_gpr_unpack::TMP0, 0, THCON_SEC1_REG3_Base_cntx1_address_ADDR32);
            }
            TTI_NOP;  // the WRCFG takes two cycles
        }
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
#endif
#endif
#ifdef TRISC_MATH
inline void seed_addrmod_init() {
    // ADDR_MOD_3 is not one of the matmul's (0, 1, 2, 4, 5, 6): a no-increment mode for the moves below.
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 0},
    }
        .set(ADDR_MOD_3);
}
inline void seed_moves() {
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 0, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 0);
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 4, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 4);
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 8, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 8);
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 12, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 12);
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 16, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 16);
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 20, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 20);
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 24, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 24);
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 28, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 28);
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 32, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 32);
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 36, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 36);
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 40, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 40);
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 44, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 44);
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 48, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 48);
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 52, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 52);
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 56, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 56);
    TTI_MOVB2D(0, p_movb2d::SRC_ZERO_OFFSET + 60, ADDR_MOD_3, p_movb2d::MOV_4_ROWS, 60);
}
#if SEED_REPLAY_MOVES
// S2 (_SEED_SRCB=2): the 16 moves are recorded once a stage call in the SFPU half of the math thread's replay
// buffer (slots 0-15; the matmul owns 16-31, this stage runs no SFPU op, and the SUBEXP stage's exp_tile_init
// re-records all 32 before it replays any), so a tile's seed is 4 instruction pushes from the TRISC, not 19.
inline void seed_replay_init() {
    using namespace ckernel;
    load_replay_buf(0, 16, seed_moves);
}
#endif
inline void seed_srcb_to_dst(uint32_t dst_tile) {
    using namespace ckernel;
    ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_tile);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::SRCB_VLD);
#if defined(ABLATE_SEEDNOMOVE)
    // INSTRUMENT (TT_BIO_TRIATT_ABLATE=SEEDNOMOVE), wrong values on purpose: the seed keeps its unpack and the
    // SrcB valid/clear handshake and drops the 16 moves. s1 minus this arm is what the moves cost on the
    // stage's critical path, the ceiling of any seed that needs no moves.
#elif SEED_REPLAY_MOVES
    lltt::replay(0, 16);
#else
    seed_moves();
#endif
    TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
}
#endif
#endif

/**
 * out_cb = in0_cb @ in1_cb
 */
ALWI void matmul_blocks(
    const uint32_t& in0_cb,
    const uint32_t& in1_cb,
    const uint32_t& out_cb,
    const uint32_t& M,
    const uint32_t& N,
    const uint32_t& K,
    const uint32_t& num_blocks,
    const uint32_t& in0_num_subblocks,
    const uint32_t& in1_num_subblocks,
    const uint32_t& in0_block_w,
    const uint32_t& subblock_h,
    const uint32_t& subblock_w,
    const bool& transpose,
    const bool& add_mask = false,
    const uint32_t& mask_cb = 0,
    const uint32_t& zero_cb = 0,
    const bool& preload_mask = false,
    const uint32_t& mask_base = 0) {
    // precondition: in0_cb has M*K produced
    // precondition: in1_cb has K*N produced
    // postcondition: in0_cb is full, in1_cb is empty
    // postcondition: out_cb has M*N produced

    mm_block_init_short(
        in0_cb, in1_cb, transpose /*transpose*/, subblock_w /*ct_dim*/, subblock_h /*rt_dim*/, in0_block_w /*kt_dim*/);
#if defined(QK_MASK_PRELOAD) && defined(QK_SEED_SRCB)
    if (preload_mask) {
        MATH((seed_addrmod_init()));
#if SEED_REPLAY_MOVES
        MATH((seed_replay_init()));
#endif
    }
#endif

    const uint32_t output_num_tiles = M * N;
    const uint32_t out_subblock_num_tiles = subblock_h * subblock_w;
    const uint32_t in0_subblock_all_cols_num_tiles = subblock_h * N;

    uint32_t in0_index_offset = 0;

    const uint32_t in0_subblock_num_tiles = subblock_h * in0_block_w;
    uint32_t in0_wait_tiles = in0_subblock_num_tiles;

    reconfig_data_format(in1_cb, in0_cb);
    cb_wait_front(in1_cb, K * N);
    cb_reserve_back(out_cb, output_num_tiles);
#ifdef QK_MASK_PRELOAD
    if (preload_mask) {
        // The mask block for this k chunk is tiles [mask_base, mask_base + M*N), laid out like the
        // output. PERSISTENT_MASK never pops it; without it the caller pops the chunk at the front
        // (mask_base 0) once the scores are packed.
        cb_wait_front(mask_cb, mask_base + output_num_tiles);
    }
#endif

    for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; ++in0_subblock) {
        cb_wait_front(in0_cb, in0_wait_tiles);
        uint32_t in1_index_offset = 0;
        for (uint32_t in1_subblock = 0; in1_subblock < in1_num_subblocks; ++in1_subblock) {
            tile_regs_acquire();

#if defined(QK_MASK_PRELOAD) && !(defined(CORE_ABL) && (CORE_ABL & 2048))
            if (preload_mask) {
                // Seed DST with the mask so the matmul accumulates QK^T onto it: the scores are
                // packed once with the bias already in, and the separate add pass goes away.
#ifdef QK_SEED_SRCB
                [[maybe_unused]] const uint32_t sm0 = mask_base + in0_subblock * in0_subblock_all_cols_num_tiles +
                                                      in1_subblock * subblock_w;
                [[maybe_unused]] uint32_t sd = 0;
                for (uint32_t r = 0; r < subblock_h; r++) {
#if SEED_STEP_TILES
                    UNPACK((seed_unpack_srcb_row(mask_cb, sm0 + r * N, subblock_w)));
#endif
                    for (uint32_t c = 0; c < subblock_w; c++) {
#if !SEED_STEP_TILES
                        UNPACK((seed_unpack_srcb(mask_cb, sm0 + r * N + c)));
#endif
                        MATH((seed_srcb_to_dst(sd)));
                        sd++;
                    }
                }
#else
                // INSTRUMENT (TT_BIO_TRIATT_ABLATE), wrong values on purpose, to split what the seed costs
                // the QK^T stage: QKNOMASK drops the whole seed (copies and both re-inits), QKNOCOPY keeps
                // the datacopy init and the matmul re-init a subblock but drops the tile copies.
#ifndef ABLATE_QKNOMASK
                reconfig_data_format_srca(in1_cb, mask_cb);
                copy_tile_to_dst_init_short(mask_cb);
#ifndef ABLATE_QKNOCOPY
                uint32_t d = 0;
                const uint32_t m0 = mask_base + in0_subblock * in0_subblock_all_cols_num_tiles +
                                    in1_subblock * subblock_w;
                for (uint32_t r = 0; r < subblock_h; r++) {
                    for (uint32_t c = 0; c < subblock_w; c++) {
                        copy_tile(mask_cb, m0 + r * N + c, d++);
                    }
                }
#endif
                reconfig_data_format_srca(mask_cb, in1_cb);
                mm_block_init_short(
                    in0_cb, in1_cb, transpose, subblock_w /*ct_dim*/, subblock_h /*rt_dim*/, in0_block_w /*kt_dim*/);
#endif
#endif
            }
#endif

            uint32_t dst_index = 0;
            uint32_t in0_index = in0_index_offset;
            uint32_t in1_index = in1_index_offset;

            for (uint32_t inner_dim = 0; inner_dim < in0_block_w; inner_dim++) {
                matmul_block(
                    in0_cb, in1_cb, in0_index, in1_index, dst_index, transpose, subblock_w, subblock_h, in0_block_w);
                in0_index++;
                in1_index += N;
            }
            if (add_mask) {
                cb_wait_front(mask_cb, out_subblock_num_tiles);
                cb_wait_front(zero_cb, 1);
                add_tiles_init(zero_cb, mask_cb, true);
                for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                    add_tiles(zero_cb, mask_cb, 0, i, i);
                }
            }
#if defined(ABLATE_QKEXP) && defined(QK_MASK_PRELOAD)
            // INSTRUMENT (TT_BIO_TRIATT_ABLATE=QKEXP), wrong values on purpose: the QK^T stage takes
            // on the work a one-pass softmax would add to it, an exp of every score tile in DST and
            // an L1-accumulated row-sum pack, while MAX and SUBEXP still run. The one-pass ceiling
            // is TA_QK(this arm) + TA_PV. CB-neutral: the sum is packed onto the score block itself.
            // The exp runs on the math thread with the init's template arguments matching the
            // call's: a pack-thread exp raced the math thread's own SFPU work, and an init/call
            // clamping mismatch hangs the core (sub_exp_block_bcast_cols_inplace above).
            if (preload_mask) {
                exp_tile_init<true, true, 0x3F800000, InputClamping::None>();
                for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                    exp_tile<true, true, false, false, InputClamping::None, 32>(i, (int)VectorMode::None);
                }
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
#if defined(ABLATE_QKEXPPT) && defined(QK_MASK_PRELOAD)
            // INSTRUMENT (TT_BIO_TRIATT_ABLATE=QKEXPPT), the pack-thread twin of QKEXP: the exp runs on
            // the pack thread so it can hide under the next subblock's matmul. The init waits for the
            // first commit, which stalls on the math thread's own SFPU work, and its arguments match
            // the call's (compute_streaming.hpp's pack-thread exp). Pair it with the row-sum pack below.
            if (preload_mask) {
                if (in0_subblock == 0 && in1_subblock == 0) {
                    exp_packthread_tile_init<true, true, 0x3F800000, InputClamping::None>();
                }
                for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                    exp_packthread_tile<true, true, false, false, InputClamping::None, 32>(i, (int)VectorMode::None);
                }
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            }
#endif
            uint32_t dst_idx = 0;
            uint32_t out_col_offset = in1_subblock * subblock_w;
#if defined(ABLATE_QKNOPACK) && defined(QK_MASK_PRELOAD)
            // INSTRUMENT (TT_BIO_TRIATT_ABLATE=QKNOPACK, alone or with QKEXPPT), wrong values on purpose:
            // the score tiles are not packed, so the later stages read whatever the block held. It prices
            // the QK^T stage of a kernel whose score tile never leaves DST (with QKEXPPT: plus the exp on
            // the pack thread under the next subblock's matmul).
            if (!preload_mask)
#endif
            for (uint32_t r = 0; r < subblock_h; r++) {
                uint32_t out_row_offset = r * N;
                for (uint32_t c = 0; c < subblock_w; c++) {
                    pack_tile<true>(dst_idx, out_cb, out_row_offset + out_col_offset + c);
                    dst_idx++;
                }
            }
// INSTRUMENT: QKNOSUM (with QKEXP or QKEXPPT) leaves the row-sum pack out, so the stage carries the
// exp and ONE pack a tile: the price of a one-pass softmax whose row sum is taken in the PV stage.
#if (defined(ABLATE_QKEXP) || defined(ABLATE_QKEXPPT)) && defined(QK_MASK_PRELOAD) && !defined(ABLATE_QKNOPACK) && \
    !defined(ABLATE_QKNOSUM)
            if (preload_mask) {
                PACK((llk_pack_reconfig_l1_acc(1)));
                dst_idx = 0;
                for (uint32_t r = 0; r < subblock_h; r++) {
                    for (uint32_t c = 0; c < subblock_w; c++) {
                        pack_tile<true>(dst_idx++, out_cb, r * N + out_col_offset);
                    }
                }
                PACK((llk_pack_reconfig_l1_acc(0)));
            }
#endif
            tile_regs_release();
            in1_index_offset += subblock_w;
        }
        in0_index_offset += subblock_h * in0_block_w;
        in0_wait_tiles += in0_subblock_num_tiles;
        // Somewhat granularize the push of in0 subblocks
        cb_push_back(out_cb, in0_subblock_all_cols_num_tiles);
    }
    cb_pop_front(in1_cb, K * N);
}

#ifdef PV_FROM_DST
// PROBE (tt_bio.triatt_sdpa._PV_DST, never a shipped knob): out = P @ V with the P tile handed to the matmul
// from DST instead of from the unpacker. It answers one question for a fused one-pass softmax whose score
// tile never leaves DST: can a 32x32 tile in DST be the matmul's left operand. The LLK does this for one face
// in the eltwise ops (cmath_common.h move_d2b_fixed_face behind a dummy SrcB valid); here it is a whole tile.
// The P tile is copied L1 -> DST tile 1, moved DST -> SrcB by MOVD2B, and the stock MVMUL loop accumulates
// onto DST tile 0 across the K inner tiles. Same MVMULs on the same values as the stock path, so the output
// must be bit-identical to it. Slow by construction (inits a tile): a correctness probe, no timing claim.
#ifdef TRISC_MATH
inline void pv_dst_tile_to_srcb(uint32_t src_tile) {
    // ADDR_MOD_3 is not one of the matmul's (0, 1, 2, 4, 5, 6); the datacopy init may have set it, so set here.
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 0},
    }
        .set(ADDR_MOD_3);
    ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(src_tile);
    // The unpacker has loaded a decoy tile into SrcB and set its valid; MOVD2B then owns the math-side bank.
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::SRCB_VLD);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 0, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 0);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 4, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 4);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 8, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 8);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 12, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 12);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 16, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 16);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 20, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 20);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 24, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 24);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 28, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 28);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 32, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 32);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 36, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 36);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 40, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 40);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 44, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 44);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 48, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 48);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 52, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 52);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 56, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 56);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 60, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, 60);
}
#endif

ALWI void pv_from_dst(
    const uint32_t& in0_cb,
    const uint32_t& in1_cb,
    const uint32_t& out_cb,
    const uint32_t& M,
    const uint32_t& N,
    const uint32_t& K) {
    constexpr uint32_t scratch = 1;  // DST tile the P tile passes through; the output accumulates in tile 0
    reconfig_data_format(in1_cb, in0_cb);
    cb_wait_front(in1_cb, K * N);
    cb_wait_front(in0_cb, M * K);
    cb_reserve_back(out_cb, M * N);
    for (uint32_t r = 0; r < M; r++) {
        for (uint32_t n = 0; n < N; n++) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < K; k++) {
                reconfig_data_format_srca(in1_cb, in0_cb);
                copy_tile_to_dst_init_short(in0_cb);
                copy_tile(in0_cb, r * K + k, scratch);
                reconfig_data_format_srca(in0_cb, in1_cb);
                // in0 of the matmul is a decoy: V is unpacked into SrcB only for its valid, MOVD2B overwrites it.
                mm_block_init_short(in1_cb, in1_cb, 0 /*transpose*/, 1 /*ct_dim*/, 1 /*rt_dim*/, 1 /*kt_dim*/);
                UNPACK((llk_unpack_AB_matmul(in1_cb, in1_cb, k * N + n, k * N + n, 1, 1, 1)));
                MATH((pv_dst_tile_to_srcb(scratch)));
                MATH((matmul_block_math_dynamic_throttle(in1_cb, in1_cb, 0, 0 /*transpose*/, 1, 1)));
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, out_cb, r * N + n);
            tile_regs_release();
        }
    }
    cb_push_back(out_cb, M * N);
    cb_pop_front(in1_cb, K * N);
}
#endif

template <uint32_t M>
void matmul_reduce(uint32_t in1_cb, const uint32_t& out_cb) {
    // precondition: in0_cb has M*K produced
    // precondition: in1_cb has K*N produced
    // postcondition: in0_cb is full, in1_cb is empty
    // postcondition: out_cb has M*N produced

    constexpr uint32_t N = 1;  // Result of reduce is 1 column
    constexpr uint32_t in0_block_w = N;
    constexpr uint32_t subblock_w = N;
    // Reuse the Sq_chunk_t granularity chosen for sub_exp_block
#ifdef STATS_GRANULARITY
    constexpr uint32_t subblock_h = STATS_GRANULARITY;
    constexpr uint32_t in0_num_subblocks = M / STATS_GRANULARITY;
#else
    constexpr uint32_t subblock_h = 1;
    constexpr uint32_t in0_num_subblocks = M;
#endif

    /**
     * Use matmul on Mx1 input to reduce rows within tile to produce Mx1 output.
     */

    mm_block_init_short(
        out_cb, in1_cb, 0 /*transpose*/, subblock_w /*ct_dim*/, subblock_h /*rt_dim*/, in0_block_w /*kt_dim*/);

    constexpr uint32_t output_num_tiles = M * N;
    constexpr uint32_t out_subblock_num_tiles = subblock_h * subblock_w;

    reconfig_data_format(in1_cb, out_cb);
    cb_wait_front(in1_cb, N);
    cb_wait_front(out_cb, M);

    for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; ++in0_subblock) {
        tile_regs_acquire();

        uint32_t dst_index = 0;
        uint32_t in0_index = 0;
        uint32_t in1_index = 0;

        matmul_block(out_cb, in1_cb, in0_index, in1_index, dst_index, 0, subblock_w, subblock_h, in0_block_w);

        tile_regs_commit();
        cb_pop_front(out_cb, subblock_h);

        tile_regs_wait();
        for (uint32_t i = 0; i < subblock_h; i++) {
            pack_tile(i, out_cb);
        }
        tile_regs_release();
        cb_push_back(out_cb, subblock_h);
    }
}

/**
 * Lightweight padded-K mask: L1-accumulate a single permanently-fronted -inf tile onto padded
 * tile positions in out_cb. Runtime version for ring joint SDPA where num_padded varies per chunk.
 *
 * @param neginf_cb  CB holding mask tiles (tile 0 = -inf), permanently fronted
 * @param neginf_tile_idx  Tile index of the -inf tile within the CB (typically 0)
 * @param out_cb     QK intermediate CB (Sq_chunk_t * Sk_chunk_t tiles, already wait-fronted)
 * @param num_padded Number of fully padded K tile columns per row
 * @param num_cols   Total K tiles per row (Sk_chunk_t)
 * @param num_rows   Q tiles per chunk (Sq_chunk_t)
 */
void apply_padded_mask_lightweight_runtime(
    uint32_t neginf_cb,
    uint32_t neginf_tile_idx,
    uint32_t out_cb,
    uint32_t num_padded,
    uint32_t num_cols,
    uint32_t num_rows) {
    uint32_t start = num_cols - num_padded;

    copy_tile_to_dst_init_short(neginf_cb);
    PACK((llk_pack_reconfig_l1_acc(1)));

    constexpr uint32_t DST_BATCH = 8;
    for (uint32_t row = 0; row < num_rows; row++) {
        uint32_t row_offset = row * num_cols;
        for (uint32_t base = start; base < num_cols; base += DST_BATCH) {
            uint32_t batch = (num_cols - base < DST_BATCH) ? (num_cols - base) : DST_BATCH;
            tile_regs_acquire();
            for (uint32_t i = 0; i < batch; i++) {
                copy_tile(neginf_cb, neginf_tile_idx, i);  // Index into the single CB
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < batch; i++) {
                pack_tile<true>(i, out_cb, row_offset + base + i);
            }
            tile_regs_release();
        }
    }

    PACK((llk_pack_reconfig_l1_acc(0)));
}

/**
 * Lightweight partial mask: L1-accumulate a partial mask tile (0 for valid, -inf for padded columns)
 * onto the boundary tile position in out_cb. The partial tile is permanently fronted in the CB.
 *
 * @param mask_cb          CB holding mask tiles, permanently fronted
 * @param partial_tile_idx Index of the partial tile within the CB
 * @param out_cb           QK intermediate CB (already wait-fronted)
 * @param boundary_col     Column index within the chunk where the boundary tile is
 * @param num_cols         Total K tiles per row (Sk_chunk_t)
 * @param num_rows         Q tiles per chunk (Sq_chunk_t)
 */
void apply_partial_mask_lightweight(
    uint32_t mask_cb,
    uint32_t partial_tile_idx,
    uint32_t out_cb,
    uint32_t boundary_col,
    uint32_t num_cols,
    uint32_t num_rows) {
    copy_tile_to_dst_init_short(mask_cb);
    PACK((llk_pack_reconfig_l1_acc(1)));

    for (uint32_t row = 0; row < num_rows; row++) {
        tile_regs_acquire();
        copy_tile(mask_cb, partial_tile_idx, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, out_cb, row * num_cols + boundary_col);
        tile_regs_release();
    }

    PACK((llk_pack_reconfig_l1_acc(0)));
}

/**
 * Context for lightweight mask application in ring joint SDPA.
 * All mask tiles reside in a single CB. A default-constructed instance disables lightweight masking.
 */
struct LightweightMaskContext {
    bool enabled = false;
    uint32_t neginf_tile_idx = 0;            // Index of -inf tile in the mask CB
    uint32_t global_n_padded_tiles = 0;      // Fully padded K tile columns for global_n chunk
    uint32_t local_n_padded_tiles = 0;       // Fully padded K tile columns for local_n chunk
    uint32_t joint_n_padded_tiles = 0;       // Fully padded K tile columns for joint_l chunk
    uint32_t global_n_partial_col = 0;       // Column within tile where global_n padding starts (0 = no partial)
    uint32_t joint_l_partial_col = 0;        // Column within tile where joint_l padding starts (0 = no partial)
    uint32_t global_n_partial_tile_idx = 0;  // Index of global_n partial tile in the mask CB
    uint32_t joint_l_partial_tile_idx = 0;   // Index of joint_l partial tile in the mask CB

    /**
     * Resolve which mask type applies for a given K chunk and return pre-resolved params.
     * Called once per K chunk; the resolved values are then used per subblock.
     */
    void resolve_for_chunk(
        uint32_t Sk_chunk_t,
        uint32_t k_chunk,
        uint32_t num_local_k_chunks,
        bool ring_iter_needs_global_n_mask,
        bool ring_iter_needs_joint_n_mask,
        bool local_n_needs_masking,
        uint32_t global_n_mask_chunk_id,
        uint32_t local_n_mask_chunk_id,
        uint32_t joint_n_mask_chunk_id,
        uint32_t& out_num_padded,
        uint32_t& out_boundary_col,
        uint32_t& out_partial_tile_idx,
        bool& out_has_partial) const {
        out_num_padded = 0;
        out_has_partial = false;
        out_boundary_col = 0;
        out_partial_tile_idx = 0;

        if (ring_iter_needs_global_n_mask && k_chunk == global_n_mask_chunk_id) {
            out_num_padded = global_n_padded_tiles;
            out_has_partial = (global_n_partial_col > 0);
            out_boundary_col = Sk_chunk_t - out_num_padded - (out_has_partial ? 1 : 0);
            out_partial_tile_idx = global_n_partial_tile_idx;
        } else if (local_n_needs_masking && k_chunk == local_n_mask_chunk_id) {
            out_num_padded = local_n_padded_tiles;
        } else if (ring_iter_needs_joint_n_mask && (k_chunk - num_local_k_chunks) == joint_n_mask_chunk_id) {
            out_num_padded = joint_n_padded_tiles;
            out_has_partial = (joint_l_partial_col > 0);
            out_boundary_col = Sk_chunk_t - out_num_padded - (out_has_partial ? 1 : 0);
            out_partial_tile_idx = joint_l_partial_tile_idx;
        }
    }

    /**
     * Apply the lightweight mask for a given K chunk (non-streaming path).
     */
    void apply(
        uint32_t cb_mask_in,
        uint32_t cb_qk_im,
        uint32_t Sk_chunk_t,
        uint32_t Sq_chunk_t,
        uint32_t k_chunk,
        uint32_t num_local_k_chunks,
        bool ring_iter_needs_global_n_mask,
        bool ring_iter_needs_joint_n_mask,
        bool local_n_needs_masking,
        uint32_t global_n_mask_chunk_id,
        uint32_t local_n_mask_chunk_id,
        uint32_t joint_n_mask_chunk_id) const {
        uint32_t num_padded, boundary_col, partial_tile_idx;
        bool has_partial;
        resolve_for_chunk(
            Sk_chunk_t,
            k_chunk,
            num_local_k_chunks,
            ring_iter_needs_global_n_mask,
            ring_iter_needs_joint_n_mask,
            local_n_needs_masking,
            global_n_mask_chunk_id,
            local_n_mask_chunk_id,
            joint_n_mask_chunk_id,
            num_padded,
            boundary_col,
            partial_tile_idx,
            has_partial);

        if (has_partial) {
            apply_partial_mask_lightweight(
                cb_mask_in, partial_tile_idx, cb_qk_im, boundary_col, Sk_chunk_t, Sq_chunk_t);
        }
        if (num_padded > 0) {
            apply_padded_mask_lightweight_runtime(
                cb_mask_in, neginf_tile_idx, cb_qk_im, num_padded, Sk_chunk_t, Sq_chunk_t);
        }
    }
};

enum SDPAType {
    STANDARD = 0,
    JOINT = 1,
    RING = 2,
};

/******************************************************************************
 *                             SDPA INNER LOOP                                *
 ******************************************************************************/
/**
 * Use the specialized wrapper functions below instead of calling this directly.
 *
 * Template Parameters:
 * @tparam sdpa_type - SDPA variant: STANDARD, JOINT, or RING
 * @tparam cb_qk_im - QK intermediate buffer
 * @tparam cb_identity_scale_in - Identity scale buffer
 * @tparam cb_attention_sink - Attention sink buffer
 * @tparam cb_scale_in - Scale buffer
 * @tparam Sq_chunk_t - Query chunk size in tiles
 * @tparam Sk_chunk_t - Key chunk size in tiles
 * @tparam DHt - Head dimension in tiles
 * @tparam vDHt - Value head dimension in tiles
 * @tparam use_attention_sink - Whether to use attention sink
 * @tparam is_causal - Whether to use causal masking
 * @tparam use_provided_mask - Whether to use user-provided mask
 * @tparam use_padded_mask - Whether to use padding mask
 * @tparam use_joint_mask - Whether to use joint mask
 * @tparam is_chunked - Whether query is chunked
 * @tparam scale_fp32 - FP32 scale factor
 * @tparam sliding_window_size - Sliding window attention size
 *
 * Runtime Parameters:
 * @param Skt - Sequence length in tiles
 * @param qk_in0_block_w - QK matmul block width
 * @param qk_subblock_w - QK matmul subblock width
 * @param qk_subblock_h - QK matmul subblock height
 * @param qk_in0_num_subblocks - QK input0 subblocks
 * @param qk_in1_num_subblocks - QK input1 subblocks
 * @param qk_num_blocks - QK number of blocks
 * @param out_in0_block_w - Output matmul block width
 * @param out_subblock_w - Output matmul subblock width
 * @param out_subblock_h - Output matmul subblock height
 * @param out_in0_num_subblocks - Output input0 subblocks
 * @param out_in1_num_subblocks - Output input1 subblocks
 * @param out_num_blocks - Output number of blocks
 * @param iter_q_start - Query iteration start
 * @param iter_q_end - Query iteration end
 * @param q_num_chunks - Total query chunks
 * @param local_q_start - Local query start
 * @param chunked_q_chunk_offset - Chunked query offset
 * @param iter_k_chunk_start - Key chunk iteration start
 * @param iter_k_chunk_end - Key chunk iteration end
 * @param q_chunk_tiles - Query chunk tiles
 * @param k_chunk_tiles - Key chunk tiles
 * @param qk_chunk_tiles - QK chunk tiles
 * @param out_chunk_tiles - Output chunk tiles
 * @param mask_chunk_0 - First mask chunk index
 * @param mask_chunk_1 - Second mask chunk index
 * @param ring_iter - Ring iteration index
 * @param ring_id - Ring ID
 * @param num_local_k_chunks - Number of K chunks stored locally on this device (used in Ring SDPA)
 * @param local_padded_Nt - Padded sequence length in tiles for local K/V chunks on this device
 * @param logical_nt - Logical (unpadded) sequence length in tiles for K/V
 * @param ring_iter_needs_global_n_mask - Whether current ring iteration requires global N masking
 * @param ring_iter_needs_joint_n_mask - Whether current ring iteration requires joint N masking
 * @param local_n_needs_masking - Whether local N dimension requires masking
 * @param global_n_mask_chunk_id - K chunk index where global N mask should be applied
 * @param local_n_mask_chunk_id - K chunk index where local N mask should be applied
 * @param joint_n_mask_chunk_id - K chunk index where joint N mask should be applied (relative to joint chunks)
 * @param cb_q_in - Query input buffer
 * @param cb_k_in - Key input buffer
 * @param cb_v_in - Value input buffer
 * @param cb_mask_in - Mask input buffer
 * @param cb_col_identity - Column identity buffer
 * @param cb_out_im_A - Output intermediate buffer A
 * @param cb_out_im_B - Output intermediate buffer B
 * @param cb_max_A - Max buffer A
 * @param cb_max_B - Max buffer B
 * @param cb_sum_A - Sum buffer A
 * @param cb_sum_B - Sum buffer B
 * @param cb_exp_max_diff - Exp max diff buffer
 * @param cb_lse_in - LSE input buffer
 * @param cb_lse_out - LSE output buffer
 * @param cb_prev_out - Previous output buffer
 * @param cb_out - Output buffer
 */
template <
    SDPAType sdpa_type,
    uint32_t cb_qk_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_attention_sink,
    uint32_t cb_scale_in,
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t NH,
    uint32_t DHt,
    uint32_t vDHt,
    bool use_attention_sink,
    bool use_provided_mask,
    bool use_padded_mask,
    bool use_joint_mask,
    bool is_chunked,
    uint32_t scale_fp32,
    uint32_t sliding_window_size>
void sdpa_inner_loop(
    const uint32_t Skt,
    const uint32_t qk_in0_block_w,
    const uint32_t qk_subblock_w,
    const uint32_t qk_subblock_h,
    const uint32_t qk_in0_num_subblocks,
    const uint32_t qk_in1_num_subblocks,
    const uint32_t qk_num_blocks,
    const uint32_t out_in0_block_w,
    const uint32_t out_subblock_w,
    const uint32_t out_subblock_h,
    const uint32_t out_in0_num_subblocks,
    const uint32_t out_in1_num_subblocks,
    const uint32_t out_num_blocks,
    const uint32_t iter_q_start,
    const uint32_t iter_q_end,
    const uint32_t q_num_chunks,
    const uint32_t local_q_start,
    const uint32_t chunked_q_chunk_offset,
    const uint32_t iter_k_chunk_start,
    const uint32_t iter_k_chunk_end,
    const uint32_t q_chunk_tiles,
    const uint32_t k_chunk_tiles,
    const uint32_t v_chunk_tiles,
    const uint32_t qk_chunk_tiles,
    const uint32_t out_chunk_tiles,
    const uint32_t mask_chunk_0,
    const uint32_t mask_chunk_1,
    const uint32_t ring_iter,
    const uint32_t ring_id,
    const uint32_t num_local_k_chunks,
    const uint32_t local_padded_Nt,
    const uint32_t logical_nt,
    const bool ring_iter_needs_global_n_mask,
    const bool ring_iter_needs_joint_n_mask,
    const bool local_n_needs_masking,
    const uint32_t global_n_mask_chunk_id,
    const uint32_t local_n_mask_chunk_id,
    const uint32_t joint_n_mask_chunk_id,
    const uint32_t cb_q_in,
    const uint32_t cb_k_in,
    const uint32_t cb_v_in,
    const uint32_t cb_mask_in,
    const uint32_t cb_col_identity,
    const uint32_t cb_out_im_A,
    const uint32_t cb_out_im_B,
    const uint32_t cb_max_A,
    const uint32_t cb_max_B,
    const uint32_t cb_sum_A,
    const uint32_t cb_sum_B,
    const uint32_t cb_exp_max_diff,
    const uint32_t cb_lse_in,
    const uint32_t cb_lse_out,
    const uint32_t cb_prev_out,
    const uint32_t cb_out,
    const LightweightMaskContext& lw_mask = {},
    const bool is_causal = false,
    const bool is_balanced = false,
    const bool is_last_ring_iter = true) {
    uint32_t KV_chunks_processed_in_iter = 0;
    const uint32_t q_per_core = iter_q_end - iter_q_start;

    for (uint32_t q_iter = iter_q_start; q_iter < iter_q_end; ++q_iter) {
        TZONE("TA_ITER");  // one (batch row, q chunk) iteration, hand-offs included
#ifdef TRIATT_ZONES
        {
            // the waits the stages would otherwise hide inside themselves (a second wait is free)
            TZONE("TA_QWAIT");
            cb_wait_front(cb_q_in, q_chunk_tiles);
        }
#endif
        uint32_t q_low_idx;
        uint32_t q_high_idx;
        if constexpr (sdpa_type == STANDARD) {
            uint32_t q_chunk;
#if defined BALANCED_Q_PARALLEL
            uint32_t q_chunk_div_2 = iter_q_end / 2;  // q_chunks_per_core / 2.
            if (q_iter < q_chunk_div_2) {             // bottom half
                q_chunk = local_q_start + q_iter;
            } else {
                uint32_t back_q_iter = q_iter - q_chunk_div_2;  // Back half should start at 0
                q_chunk = q_num_chunks - 1 - (local_q_start + back_q_iter);
            }
#else
            q_chunk = local_q_start + q_iter;
#endif
            // Get Q chunk
            if constexpr (is_chunked) {
                q_chunk = chunked_q_chunk_offset + q_chunk;
            }
            q_low_idx = q_chunk * Sq_chunk_t;  // This is the sequence index of the first tile of this chunk
            if (is_causal) {
                q_high_idx = q_low_idx + Sq_chunk_t;
            } else {
                q_high_idx = Skt;
            }
        } else if (sdpa_type == RING) {
            const uint32_t q_chunk = q_iter % q_num_chunks;

            if (is_causal) {
                q_low_idx = q_chunk * Sq_chunk_t;
                q_high_idx = q_low_idx + Sq_chunk_t;
                q_high_idx = (q_high_idx + Sk_chunk_t - 1) / Sk_chunk_t;
            }
            if (is_balanced) {
                if (q_chunk < q_num_chunks / 2) {
                    continue;
                }
            }
        }

        // Set up ping pong buffers
        uint32_t alias_prev_sum = cb_sum_A;
        uint32_t alias_cur_sum = cb_sum_B;
        uint32_t alias_prev_max = cb_max_A;
        uint32_t alias_cur_max = cb_max_B;
        uint32_t alias_mm2_prev_out = cb_out_im_A;
        uint32_t alias_mm2_cur_out = cb_out_im_B;

        uint32_t k_chunk_end;
        if constexpr (sdpa_type == STANDARD) {
            // loop while k_low < q_high => (k_chunk * Sk_chunk_t) < q_high_idx.
#ifdef CSS_W
            k_chunk_end = get_arg_val<uint32_t>(CSS_COUNT_ARG + q_low_idx / Sq_chunk_t);
#else
            k_chunk_end = (q_high_idx + Sk_chunk_t - 1) / Sk_chunk_t;
#endif
        } else {  // RING or JOINT.
            k_chunk_end = iter_k_chunk_end;
        }

        uint32_t processed_k_chunks = 0;

        for (uint32_t k_chunk = iter_k_chunk_start; k_chunk < k_chunk_end; ++k_chunk) {
            if constexpr (sdpa_type == RING) {
                const bool kv_chunk_is_joint = k_chunk >= num_local_k_chunks;
                // Global index into the padded KV tensor
                const uint32_t kv_global_start_tile = local_padded_Nt * ring_id + k_chunk * Sk_chunk_t;
                if (!kv_chunk_is_joint && (kv_global_start_tile >= logical_nt)) {
                    // This is a KV chunk on spatial input beyond the logical N, and not joint KV. Skip it.
                    continue;
                }
            }

            KV_chunks_processed_in_iter++;

            if (sdpa_type == RING && k_chunk >= q_high_idx && is_causal) {
                cb_wait_front(cb_k_in, k_chunk_tiles);
                cb_wait_front(cb_v_in, v_chunk_tiles);
                cb_pop_front(cb_k_in, k_chunk_tiles);
                cb_pop_front(cb_v_in, v_chunk_tiles);

                continue;
            }

            /**
             * QK = Q_CHUNK @ K_CHUNK
             *
             * matmul_blocks internally waits on both inputs
             */
#ifdef QK_MASK_PRELOAD
            // Only where the add below would run on every k chunk: a provided mask, nothing causal,
            // windowed, ring or lightweight.
            const bool qk_mask_preload = use_provided_mask && !is_causal && sliding_window_size == 0 &&
                                         sdpa_type != RING && !lw_mask.enabled;
#endif
#ifdef TRIATT_ZONES
            {
                TZONE("TA_KWAIT");
                cb_wait_front(cb_k_in, k_chunk_tiles);
            }
#endif
            {
            TZONE("TA_QK");
#if defined(CORE_ABL) && (CORE_ABL & 8)
            cb_wait_front(cb_k_in, k_chunk_tiles);
            cb_wait_front(cb_q_in, q_chunk_tiles);
            cb_reserve_back(cb_qk_im, qk_chunk_tiles);
            cb_push_back(cb_qk_im, qk_chunk_tiles);
            cb_pop_front(cb_k_in, k_chunk_tiles);
#else
            reconfig_data_format(cb_k_in, cb_q_in);
            pack_reconfig_data_format(cb_qk_im);
            matmul_blocks(
                cb_q_in,
                cb_k_in,
                cb_qk_im,
                Sq_chunk_t,
                Sk_chunk_t,
                DHt,
                qk_num_blocks,
                qk_in0_num_subblocks,
                qk_in1_num_subblocks,
                qk_in0_block_w,
                qk_subblock_h,
                qk_subblock_w,
                true /*transpose*/
#ifdef QK_MASK_PRELOAD
                ,
                false,
                cb_mask_in,
                0,
#ifdef ABLATE_MASK_PRELOAD
                // Attribution only: neither the copy nor the add runs, the scores come back unbiased.
                false,
#else
                qk_mask_preload,
#endif
#ifdef PERSISTENT_MASK
                k_chunk * qk_chunk_tiles
#else
                0
#endif
#endif
            );
#endif
            }

            /**
             * Note
             * Typically, scores is multiplied by a scalar here. We employed an optimization
             * where we fuse the scaling into exp both in exp(x - max) and exp(prev_max - cur_max).
             * This gives us scaling for free on the performance-critical exp(x - max) computation.
             */

            bool apply_mask = false;
            if (sdpa_type == RING && !is_causal) {
                apply_mask = (ring_iter_needs_global_n_mask && k_chunk == global_n_mask_chunk_id) ||
                             (local_n_needs_masking && k_chunk == local_n_mask_chunk_id) ||
                             (ring_iter_needs_joint_n_mask && (k_chunk - num_local_k_chunks) == joint_n_mask_chunk_id);
            } else if (is_causal || sliding_window_size > 0) {
                // Finding the diagonal is harder now that q_chunk_size and k_chunk_size can differ
                // Q-range = [q_low, q_high)
                // K-range = [k_low, k_high)
                // does_overlap = not (q_low >= k_high or k_low >= q_high)
                // Due to loop bounds, we should never have k_low >= q_high.
                const uint32_t k_low_idx = k_chunk * Sk_chunk_t;
                const uint32_t k_high_idx = k_low_idx + Sk_chunk_t;
                // Apply mask if causal overlap or sliding window is active
                apply_mask = (q_low_idx < k_high_idx) || (sliding_window_size > 0);
            } else if constexpr (use_provided_mask) {
                apply_mask = true;
            } else if constexpr (use_padded_mask) {
                // Apply mask only on the last K chunk
                apply_mask = (k_chunk == iter_k_chunk_end - 1);
            } else if constexpr (use_joint_mask) {
                // Apply mask for specific chunk combinations
                apply_mask = (k_chunk == mask_chunk_0) || (k_chunk == mask_chunk_1);
            }

            if (apply_mask) {
                /* QK += MASK */
                reconfig_data_format(cb_qk_im, cb_mask_in);
                if (lw_mask.enabled) {
                    lw_mask.apply(
                        cb_mask_in,
                        cb_qk_im,
                        Sk_chunk_t,
                        Sq_chunk_t,
                        k_chunk,
                        num_local_k_chunks,
                        ring_iter_needs_global_n_mask,
                        ring_iter_needs_joint_n_mask,
                        local_n_needs_masking,
                        global_n_mask_chunk_id,
                        local_n_mask_chunk_id,
                        joint_n_mask_chunk_id);
                } else {
#if defined(PERSISTENT_MASK) && defined(QK_MASK_PRELOAD)
                    // The mask went into DST ahead of the QK^T matmul. Dropping the add is
                    // CB-neutral, as ABLATE_MASKADD measured: with pop_in1 false it pops and
                    // re-pushes in0 with no net effect.
                    if (!qk_mask_preload) {
                        add_block_inplace<false>(
                            cb_qk_im, cb_mask_in, qk_chunk_tiles, k_chunk * qk_chunk_tiles);
                    }
#elif defined(QK_MASK_PRELOAD)
                    // The stock double-buffered mask chunk, already in the scores: consume it. The
                    // add it replaces pops and re-pushes in0 with no net effect, so only the mask
                    // pop is left of it.
                    if (qk_mask_preload) {
                        cb_pop_front(cb_mask_in, qk_chunk_tiles);
                    } else {
                        add_block_inplace(cb_qk_im, cb_mask_in, qk_chunk_tiles);
                    }
#elif defined(PERSISTENT_MASK) && defined(ABLATE_MASKADD)
                    // Instrument arm: the reader still fills the whole fronted mask, so this
                    // prices the ADD alone, not the mask's bytes. With pop_in1 false the call
                    // it replaces pops and re-pushes in0 with no net effect, so dropping it
                    // leaves every circular buffer in the same state.
                    (void)qk_chunk_tiles;
#elif defined(PERSISTENT_MASK)
                    // The whole head's mask is fronted once; index block k_chunk
                    // and never pop, so the next batch reuses the same tiles.
                    add_block_inplace<false>(
                        cb_qk_im, cb_mask_in, qk_chunk_tiles, k_chunk * qk_chunk_tiles);
#ifdef ABLATE_MASKADD_X2
                    // The linear-pass control for ABLATE_MASKADD, and the reason it ADDS a pass
                    // instead of removing one. Removing a stage can leave a downstream
                    // `cb_wait_front` unsatisfied and wedge the card; running this stage twice is
                    // CB-neutral by construction -- pop_in1 is false so the mask is never popped,
                    // and the call pops and re-pushes cb_qk_im with no net effect -- so the second
                    // pass is free to add and cannot deadlock. The scores become qk + 2*mask, which
                    // is wrong on purpose; only the time means anything.
                    //
                    // What it tests: ABLATE_MASKADD says REMOVING this pass saves 1.373 ms. If the
                    // cost is per-pass and linear, as the packer model claims, then ADDING one
                    // identical pass must cost the same 1.373 ms. If instead it costs far less, the
                    // first pass was paying a one-off (a format reconfigure, a cold mask CB) and
                    // the packer attribution is wrong.
                    add_block_inplace<false>(
                        cb_qk_im, cb_mask_in, qk_chunk_tiles, k_chunk * qk_chunk_tiles);
#endif
#else
                    add_block_inplace(cb_qk_im, cb_mask_in, qk_chunk_tiles);
#endif
                }
            }

            /**
             * reduce_c can perform both reduce_max and eltwise max with previous result.
             * if do_eltwise_max:
             *  cur_max = eltwise_max(prev_max, max(qk, dim=-1))
             * else:
             *  cur_max = max(qk, dim=-1)
             */
            {
            TZONE("TA_MAX");
#if defined(CORE_ABL) && (CORE_ABL & 16)
            cb_wait_front(cb_qk_im, qk_chunk_tiles);
            cb_reserve_back(alias_cur_max, Sq_chunk_t);
            cb_push_back(alias_cur_max, Sq_chunk_t);
#else
            reconfig_data_format(cb_qk_im, cb_identity_scale_in);
            // The packer still holds cb_qk_im's format from the matmul and the mask add. The row
            // statistics are bf16, so a narrower score CB needs the packer moved before the max
            // lands in them (a no-op when both are bf16, the stock table).
            pack_reconfig_data_format(cb_qk_im, alias_cur_max);
#ifdef QK_TILEWISE_MAX
            reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, cb_qk_im, cb_identity_scale_in, Sq_chunk_t>(
                alias_cur_max, alias_prev_max, Sk_chunk_t, processed_k_chunks > 0);
#else
            reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, cb_qk_im, cb_identity_scale_in, Sq_chunk_t, Sk_chunk_t>(
                alias_cur_max, alias_prev_max, processed_k_chunks > 0);
#endif
#endif
            }

            /**
             * sub_exp fuses a few operations.
             * In-place it performs `QK = exp((QK - cur_max) * scale)`
             *
             * It also partially performs reduce_sum on the output using L1 accumulation.
             * `cur_sum = sum_tiles(exp((QK - cur_max) * scale), dim=-1)`
             *
             * Partial reduce_sum is used to push the final row_reduction within a tile
             * outside of the loop over K chunks.
             */
            {
            TZONE("TA_SUBEXP");
#if defined(CORE_ABL) && (CORE_ABL & 32)
            cb_wait_front(cb_qk_im, qk_chunk_tiles);
            cb_wait_front(alias_cur_max, Sq_chunk_t);
            cb_reserve_back(alias_cur_sum, Sq_chunk_t);
            cb_push_back(alias_cur_sum, Sq_chunk_t);
#else
            sub_exp_block_bcast_cols_inplace<cb_qk_im, Sq_chunk_t, scale_fp32, true>(
                alias_cur_max, alias_cur_sum, Sk_chunk_t);
#endif
            }

            // Reconfigure unpackers: srcA (context 0) = cb_v_in, srcB (context 1) = cb_qk_im (operands are swapped in matmul)
#ifdef TRIATT_ZONES
            {
                TZONE("TA_VWAIT");
                cb_wait_front(cb_v_in, v_chunk_tiles);
            }
#endif
            {
            TZONE("TA_PV");
#if defined(CORE_ABL) && (CORE_ABL & 64)
            cb_wait_front(cb_v_in, v_chunk_tiles);
            cb_wait_front(cb_qk_im, qk_chunk_tiles);
            cb_reserve_back(alias_mm2_cur_out, out_chunk_tiles);
            cb_push_back(alias_mm2_cur_out, out_chunk_tiles);
            cb_pop_front(cb_v_in, v_chunk_tiles);
            cb_pop_front(cb_qk_im, qk_chunk_tiles);
#else
            reconfig_data_format(cb_v_in, cb_qk_im);
            pack_reconfig_data_format(alias_mm2_cur_out);

            /* OUT_IM = QK @ V_CHUNK */
#ifdef PV_FROM_DST
            pv_from_dst(cb_qk_im, cb_v_in, alias_mm2_cur_out, Sq_chunk_t, vDHt, Sk_chunk_t);
#else
            matmul_blocks(
                cb_qk_im,
                cb_v_in,
                alias_mm2_cur_out,
                Sq_chunk_t,
                vDHt,
                Sk_chunk_t,
                out_num_blocks,
                out_in0_num_subblocks,
                out_in1_num_subblocks,
                out_in0_block_w,
                out_subblock_h,
                out_subblock_w,
                false /*transpose*/);
#endif

            cb_pop_front(cb_qk_im, qk_chunk_tiles);
#endif
            }
            reconfig_data_format(alias_prev_max, alias_cur_max);

            /* OUT_ACC += OUT_IM */
            if (processed_k_chunks > 0) {
                TZONE("TA_CORR");
                /**
                 * cb_exp_max_diff = torch.exp((cb_prev_max - cb_cur_max) * scale)
                 * Scale is fused into exp again since max is the max of unscaled scores.
                 */
                sub_exp_block<scale_fp32>(alias_prev_max, alias_cur_max, cb_exp_max_diff, Sq_chunk_t);
                cb_pop_front(alias_prev_max, Sq_chunk_t);

                /**
                 * cb_prev_sum *= cb_exp_max_diff
                 * This is a bcast_cols since max_diff is a column vector and prev_sum is a partial
                 * reduction, containing the sum of tiles in dim=-1 of QK.
                 */
                mul_tiles_bcast_cols_inplace(alias_prev_sum, cb_exp_max_diff, Sq_chunk_t);

                /* cb_cur_sum += cb_prev_sum */
                add_block_inplace(alias_cur_sum, alias_prev_sum, Sq_chunk_t);

                /**
                 * alias_mm2_cur_out += alias_mm2_prev_out * cb_exp_max_diff
                 * This uses L1 accumulation to accumulate onto mm2_cur_out.
                 */
                mul_block_bcast_cols<Sq_chunk_t, vDHt, false, true>(
                    alias_mm2_prev_out, cb_exp_max_diff, alias_mm2_cur_out);
            }

            // Swap CB handles to prepare for next iteration
            std::swap(alias_prev_sum, alias_cur_sum);
            std::swap(alias_mm2_prev_out, alias_mm2_cur_out);
            std::swap(alias_prev_max, alias_cur_max);

            processed_k_chunks++;
        }

        /**
         * Performs final row-reduction on the partial sum.
         */
        {
        TZONE("TA_RSUM");
#if !(defined(CORE_ABL) && (CORE_ABL & 128))
        matmul_reduce<Sq_chunk_t>(cb_col_identity, alias_prev_sum);
#else
        cb_wait_front(alias_prev_sum, Sq_chunk_t);
#endif
        }

        /**
         * Process attention sink as a virtual K chunk.
         * The attention sink provides additional logits that are included in the softmax
         * denominator but don't contribute to the output (no S @ V computation).
         * This effectively allows some attention probability to be "absorbed" by the sink,
         * reducing attention weights on actual tokens.
         *
         * Shape of attention_sink: [Sq_chunk_t, 1] tiles
         * Each head has one sink logit value that is broadcast to all query positions in the chunk.
         * The reader kernel replicates the per-head value across all Sq_chunk_t positions.
         */
        if constexpr (use_attention_sink) {
            // Treat attention_sink as scores (already scaled)
            // Shape: [Sq_chunk_t, 1] tiles - same per-head sink value broadcast to all query positions

            // 1. Update running max: cur_max = max(prev_max, attention_sink)
            //    This compares the previous max with the sink logit
            reconfig_data_format(cb_attention_sink, cb_identity_scale_in);

            reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, cb_attention_sink, cb_identity_scale_in, Sq_chunk_t, 1>(
                alias_cur_max, alias_prev_max, true);

            // 2. Compute exp((prev_max - cur_max) * scale) to rescale previous statistics
            sub_exp_block<scale_fp32>(alias_prev_max, alias_cur_max, cb_exp_max_diff, Sq_chunk_t);
            cb_pop_front(alias_prev_max, Sq_chunk_t);

            // 3. Rescale previous sum: prev_sum *= exp(prev_max - cur_max)
            mul_tiles_bcast_cols_inplace(alias_prev_sum, cb_exp_max_diff, Sq_chunk_t);
            // 4. Compute exp((attention_sink - cur_max) * scale) and accumulate in cur_sum
            //    This adds the attention sink's contribution to the softmax denominator
            sub_exp_block_bcast_cols_inplace<cb_attention_sink, Sq_chunk_t, scale_fp32, false>(
                alias_cur_max, alias_cur_sum, 1);

            // 5. Add rescaled previous sum to current sum: cur_sum += prev_sum
            add_block_inplace(alias_cur_sum, alias_prev_sum, Sq_chunk_t);

            // 6. Update running statistics for final normalization
            std::swap(alias_prev_sum, alias_cur_sum);
            std::swap(alias_prev_max, alias_cur_max);

            // 7. Rescale accumulated output: mm2_prev_out *= exp(prev_max - cur_max)
            //    Note: We do NOT compute attention_sink @ V, so output only has real token contributions
            //    But we need to rescale it due to the updated max
            mul_block_bcast_cols<Sq_chunk_t, vDHt, false, false>(
                alias_mm2_prev_out, cb_exp_max_diff, alias_mm2_cur_out);
            std::swap(alias_mm2_prev_out, alias_mm2_cur_out);
        }

        if constexpr (sdpa_type == RING) {
            log_block(alias_prev_sum, alias_cur_max, Sq_chunk_t);

            // Scale prev_max by scale_fp32
            mul_block_bcast_scalar_inplace<cb_scale_in, Sq_chunk_t>(alias_prev_max);
            add_block_inplace(alias_prev_max, alias_cur_max, Sq_chunk_t);

            /* cb_cur_sum = 1.0 / cb_cur_sum */
            recip_block_inplace(alias_prev_sum, Sq_chunk_t);
            /* cb_out_accumulate_im *= cb_cur_sum */
            mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(alias_mm2_prev_out, alias_prev_sum);

            if (ring_iter > 0) {
                // Update output according to previous and current LSE
                /**
                 * sig = torch.sigmoid(cur_lse - prev_lse)
                 * out = prev_out - sig * (prev_out - cur_out)
                 * lse = prev_lse - torch.logsigmoid(prev_lse - cur_lse)
                 */
                cb_wait_front(cb_lse_in, Sq_chunk_t);
                cb_wait_front(cb_prev_out, out_chunk_tiles);

                uint32_t alias_cur_lse = alias_prev_max;      // full
                uint32_t alias_sig = alias_cur_max;           // empty
                uint32_t alias_cur_out = alias_mm2_prev_out;  // full
                uint32_t alias_sub = alias_mm2_cur_out;       // empty

                // alias_sig = sigmoid(alias_cur_lse - cb_lse_in)
                sigmoid_sub(alias_cur_lse, cb_lse_in, alias_sig, Sq_chunk_t);

                // alias_sub = cb_prev_out - alias_cur_out
                reconfig_data_format(cb_prev_out, alias_cur_out);
                sub_block(cb_prev_out, alias_cur_out, alias_sub, out_chunk_tiles);
                // alias_sub *= alias_sig
                reconfig_data_format(alias_sub, alias_sig);
                mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(alias_sub, alias_sig);
                // cb_out = cb_prev_out - alias_sub
                reconfig_data_format(cb_prev_out, alias_sub);
                pack_reconfig_data_format(cb_out);
                sub_block(cb_prev_out, alias_sub, cb_out, out_chunk_tiles);
                cb_pop_front(cb_prev_out, out_chunk_tiles);
                cb_pop_front(alias_cur_out, out_chunk_tiles);
                cb_pop_front(alias_sub, out_chunk_tiles);

                // alias_sig = sigmoid(cb_lse_in - alias_cur_lse)
                // alias_cur_lse = log(alias_sig)
                // cb_lse_out = cb_lse_in - alias_cur_lse
                pack_reconfig_data_format(alias_sig);
                reconfig_data_format(cb_lse_in, alias_cur_lse);
                logsigmoid_sub(cb_lse_in, alias_cur_lse, alias_sig, Sq_chunk_t);
                sub_block(cb_lse_in, alias_sig, cb_lse_out, Sq_chunk_t);
                cb_pop_front(alias_sig, Sq_chunk_t);
                cb_pop_front(alias_cur_lse, Sq_chunk_t);
                cb_pop_front(cb_lse_in, Sq_chunk_t);
            } else {
                pack_reconfig_data_format(cb_out);
                copy_block(alias_mm2_prev_out, cb_out, out_chunk_tiles);

                pack_reconfig_data_format(cb_lse_out);
                copy_block(alias_prev_max, cb_lse_out, Sq_chunk_t);
            }
        } else {
            /* cb_cur_sum = 1.0 / cb_cur_sum */
            {
            TZONE("TA_RECIP");
#if !(defined(CORE_ABL) && (CORE_ABL & 128))
            recip_block_inplace(alias_prev_sum, Sq_chunk_t);
#endif
            }

            /* cb_out_accumulate_im *= cb_cur_sum */
            TZONE("TA_NORM");  // to the end of the iteration: normalise, pack out, pops
#if defined(CORE_ABL) && (CORE_ABL & 256)
            cb_wait_front(alias_mm2_prev_out, out_chunk_tiles);
            cb_wait_front(alias_prev_sum, Sq_chunk_t);
#ifdef GATE_EPILOGUE
            cb_wait_front(tt::CBIndex::c_12, Sq_chunk_t);
            cb_pop_front(tt::CBIndex::c_12, Sq_chunk_t);
#endif
            cb_reserve_back(cb_out, out_chunk_tiles);
            cb_push_back(cb_out, out_chunk_tiles);
            cb_pop_front(alias_prev_sum, Sq_chunk_t);
            cb_pop_front(alias_mm2_prev_out, out_chunk_tiles);
#else
            pack_reconfig_data_format(cb_out);
#ifdef GATE_EPILOGUE
            // ...and *= sigmoid(gate) in the same DST acquire. c_12 is the gate CB the reader
            // fills once per q chunk; the index is the host's contract, same as cb_x_in / cb_w_in.
            mul_block_bcast_cols_gated<Sq_chunk_t, vDHt, GATE_GRANULARITY>(
                alias_mm2_prev_out, alias_prev_sum, tt::CBIndex::c_12, cb_out);
#else
            mul_block_bcast_cols<Sq_chunk_t, vDHt, false, false>(alias_mm2_prev_out, alias_prev_sum, cb_out);
#endif
#endif

            // free up cb_prev_max after K chunks
            cb_pop_front(alias_prev_max, Sq_chunk_t);
        }

        // When q_per_core == 1, Q is identical across ring iterations so we keep it
        // fronted in the CB and only pop on the last iteration to avoid redundant DRAM re-reads.
        if (q_per_core > 1 || is_last_ring_iter) {
            cb_pop_front(cb_q_in, q_chunk_tiles);
        }
    }

    if constexpr (sdpa_type == RING) {
        if (KV_chunks_processed_in_iter % 2 == 0) {
            cb_wait_front(cb_k_in, k_chunk_tiles);
            cb_wait_front(cb_v_in, v_chunk_tiles);
            cb_pop_front(cb_k_in, k_chunk_tiles);
            cb_pop_front(cb_v_in, v_chunk_tiles);
        }
    }

    if constexpr (use_attention_sink) {
        cb_pop_front(cb_attention_sink, Sq_chunk_t);
    }
}

/******************************************************************************
 *                          SDPA WRAPPER FUNCTIONS                            *
 ******************************************************************************/

/**
 * Standard SDPA with optional causal masking, attention sink, and sliding window.
 */
template <
    uint32_t cb_qk_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_attention_sink,
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t DHt,
    uint32_t vDHt,
    bool use_attention_sink,
    bool is_causal,
    bool use_provided_mask,
    bool use_padded_mask,
    bool is_chunked,
    uint32_t scale_fp32,
    uint32_t sliding_window_size>
void sdpa_standard(
    const uint32_t Skt,
    const uint32_t qk_in0_block_w,
    const uint32_t qk_subblock_w,
    const uint32_t qk_subblock_h,
    const uint32_t qk_in0_num_subblocks,
    const uint32_t qk_in1_num_subblocks,
    const uint32_t qk_num_blocks,
    const uint32_t out_in0_block_w,
    const uint32_t out_subblock_w,
    const uint32_t out_subblock_h,
    const uint32_t out_in0_num_subblocks,
    const uint32_t out_in1_num_subblocks,
    const uint32_t out_num_blocks,
    const uint32_t iter_q_start,
    const uint32_t iter_q_end,
    const uint32_t q_num_chunks,
    const uint32_t local_q_start,
    const uint32_t chunked_q_chunk_offset,
    const uint32_t k_num_chunks,
    const uint32_t q_chunk_tiles,
    const uint32_t k_chunk_tiles,
    const uint32_t v_chunk_tiles,
    const uint32_t qk_chunk_tiles,
    const uint32_t out_chunk_tiles,
    const uint32_t cb_q_in,
    const uint32_t cb_k_in,
    const uint32_t cb_v_in,
    const uint32_t cb_mask_in,
    const uint32_t cb_col_identity,
    const uint32_t cb_out_im_A,
    const uint32_t cb_out_im_B,
    const uint32_t cb_max_A,
    const uint32_t cb_max_B,
    const uint32_t cb_sum_A,
    const uint32_t cb_sum_B,
    const uint32_t cb_exp_max_diff,
    const uint32_t cb_out) {
    sdpa_inner_loop<
        STANDARD,
        cb_qk_im,
        cb_identity_scale_in,
        cb_attention_sink,
        0,  // cb_scale_in (not used)
        Sq_chunk_t,
        Sk_chunk_t,
        0,  // NH (not used)
        DHt,
        vDHt,
        use_attention_sink,
        use_provided_mask,
        use_padded_mask,
        false,  // use_joint_mask (not used)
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
        iter_q_start,
        iter_q_end,
        q_num_chunks,
        local_q_start,
        chunked_q_chunk_offset,
        0,             // iter_k_chunk_start
        k_num_chunks,  // iter_k_chunk_end
        q_chunk_tiles,
        k_chunk_tiles,
        v_chunk_tiles,
        qk_chunk_tiles,
        out_chunk_tiles,
        0,      // mask_chunk_0 (not used)
        0,      // mask_chunk_1 (not used)
        0,      // ring_iter (not used)
        0,      // ring_id (not used)
        0,      // num_local_k_chunks (not used)
        0,      // local_padded_Nt (not used)
        0,      // logical_nt (not used)
        false,  // ring_iter_needs_global_n_mask (not used)
        false,  // ring_iter_needs_joint_n_mask (not used)
        false,  // local_n_needs_masking (not used)
        0,      // global_n_mask_chunk_id (not used)
        0,      // local_n_mask_chunk_id (not used)
        0,      // joint_n_mask_chunk_id (not used)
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
        0,  // cb_lse_in (not used)
        0,  // cb_lse_out (not used)
        0,  // cb_prev_out (not used)
        cb_out,
        {},  // lw_mask (not used)
        is_causal);
}

/**
 * Joint SDPA for multi-modal attention.
 */
template <
    uint32_t cb_qk_im,
    uint32_t cb_identity_scale_in,
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t DHt,
    bool use_joint_mask,
    uint32_t scale_fp32>
void sdpa_joint(
    const uint32_t Skt,
    const uint32_t qk_in0_block_w,
    const uint32_t qk_subblock_w,
    const uint32_t qk_subblock_h,
    const uint32_t qk_in0_num_subblocks,
    const uint32_t qk_in1_num_subblocks,
    const uint32_t qk_num_blocks,
    const uint32_t out_in0_block_w,
    const uint32_t out_subblock_w,
    const uint32_t out_subblock_h,
    const uint32_t out_in0_num_subblocks,
    const uint32_t out_in1_num_subblocks,
    const uint32_t out_num_blocks,
    const uint32_t local_q_start,
    const uint32_t local_q_end,
    const uint32_t k_num_chunks,
    const uint32_t q_chunk_tiles,
    const uint32_t k_chunk_tiles,
    const uint32_t qk_chunk_tiles,
    const uint32_t out_chunk_tiles,
    const uint32_t mask_chunk_0,
    const uint32_t mask_chunk_1,
    const uint32_t cb_q_in,
    const uint32_t cb_k_in,
    const uint32_t cb_v_in,
    const uint32_t cb_mask_in,
    const uint32_t cb_col_identity,
    const uint32_t cb_out_im_A,
    const uint32_t cb_out_im_B,
    const uint32_t cb_max_A,
    const uint32_t cb_max_B,
    const uint32_t cb_sum_A,
    const uint32_t cb_sum_B,
    const uint32_t cb_exp_max_diff,
    const uint32_t cb_out) {
    sdpa_inner_loop<
        JOINT,
        cb_qk_im,
        cb_identity_scale_in,
        0,  // cb_attention_sink (not used)
        0,  // cb_scale_in (not used)
        Sq_chunk_t,
        Sk_chunk_t,
        0,  // NH (not used)
        DHt,
        DHt,    // vDHt = DHt
        false,  // use_attention_sink (not used)
        false,  // use_provided_mask (not used)
        false,  // use_padded_mask (not used)
        use_joint_mask,
        false,  // is_chunked (not used)
        scale_fp32,
        0>(  // sliding_window_size (not used)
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
        local_q_start,  // iter_q_start
        local_q_end,    // iter_q_end
        0,              // q_num_chunks (not used)
        local_q_start,
        0,             // chunked_q_chunk_offset (not used)
        0,             // iter_k_chunk_start
        k_num_chunks,  // iter_k_chunk_end
        q_chunk_tiles,
        k_chunk_tiles,
        k_chunk_tiles,
        qk_chunk_tiles,
        out_chunk_tiles,
        mask_chunk_0,
        mask_chunk_1,
        0,      // ring_iter (not used)
        0,      // ring_id (not used)
        0,      // num_local_k_chunks (not used)
        0,      // local_padded_Nt (not used)
        0,      // logical_nt (not used)
        false,  // ring_iter_needs_global_n_mask (not used)
        false,  // ring_iter_needs_joint_n_mask (not used)
        false,  // local_n_needs_masking (not used)
        0,      // global_n_mask_chunk_id (not used)
        0,      // local_n_mask_chunk_id (not used)
        0,      // joint_n_mask_chunk_id (not used)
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
        0,  // cb_lse_in (not used)
        0,  // cb_lse_out (not used)
        0,  // cb_prev_out (not used)
        cb_out);
}

/**
 * Ring SDPA for distributed multi-device attention.
 */
template <
    uint32_t cb_qk_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_scale_in,
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t NH,
    uint32_t DHt,
    uint32_t vDHt,
    uint32_t scale_fp32>
void sdpa_ring(
    const uint32_t qk_in0_block_w,
    const uint32_t qk_subblock_w,
    const uint32_t qk_subblock_h,
    const uint32_t qk_in0_num_subblocks,
    const uint32_t qk_in1_num_subblocks,
    const uint32_t qk_num_blocks,
    const uint32_t out_in0_block_w,
    const uint32_t out_subblock_w,
    const uint32_t out_subblock_h,
    const uint32_t out_in0_num_subblocks,
    const uint32_t out_in1_num_subblocks,
    const uint32_t out_num_blocks,
    const uint32_t global_q_start,
    const uint32_t global_q_end,
    const uint32_t q_num_chunks,
    const uint32_t iter_k_chunk_start,
    const uint32_t iter_k_chunk_end,
    const uint32_t q_chunk_tiles,
    const uint32_t k_chunk_tiles,
    const uint32_t v_chunk_tiles,
    const uint32_t qk_chunk_tiles,
    const uint32_t out_chunk_tiles,
    const uint32_t ring_iter,
    const uint32_t ring_id,
    const uint32_t num_local_k_chunks,
    const uint32_t local_padded_Nt,
    const uint32_t logical_nt,
    const bool ring_iter_needs_global_n_mask,
    const bool ring_iter_needs_joint_n_mask,
    const bool local_n_needs_masking,
    const uint32_t global_n_mask_chunk_id,
    const uint32_t local_n_mask_chunk_id,
    const uint32_t joint_n_mask_chunk_id,
    const uint32_t cb_q_in,
    const uint32_t cb_k_in,
    const uint32_t cb_v_in,
    const uint32_t cb_mask_in,
    const uint32_t cb_col_identity,
    const uint32_t cb_out_im_A,
    const uint32_t cb_out_im_B,
    const uint32_t cb_max_A,
    const uint32_t cb_max_B,
    const uint32_t cb_sum_A,
    const uint32_t cb_sum_B,
    const uint32_t cb_exp_max_diff,
    const uint32_t cb_lse_in,
    const uint32_t cb_lse_out,
    const uint32_t cb_prev_out,
    const uint32_t cb_out,
    const LightweightMaskContext& lw_mask,
    const bool is_causal,
    const bool is_balanced,
    const bool is_last_ring_iter) {
    sdpa_inner_loop<
        RING,
        cb_qk_im,
        cb_identity_scale_in,
        0,  // cb_attention_sink (not used)
        cb_scale_in,
        Sq_chunk_t,
        Sk_chunk_t,
        NH,
        DHt,
        vDHt,
        false,  // use_attention_sink (not used)
        false,  // use_provided_mask (not used)
        false,  // use_padded_mask (not used)
        false,  // use_joint_mask (not used)
        false,  // is_chunked (not used)
        scale_fp32,
        0>(  // sliding_window_size (not used)
        0,   // Skt (not used)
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
        global_q_start,  // iter_q_start
        global_q_end,    // iter_q_end
        q_num_chunks,    // q_num_chunks (number of local q chunks)
        0,               // local_q_start (not used)
        0,               // chunked_q_chunk_offset (not used)
        0,
        iter_k_chunk_end,
        q_chunk_tiles,
        k_chunk_tiles,
        v_chunk_tiles,
        qk_chunk_tiles,
        out_chunk_tiles,
        0,  // mask_chunk_0 (not used)
        0,  // mask_chunk_1 (not used)
        ring_iter,
        ring_id,
        num_local_k_chunks,
        local_padded_Nt,
        logical_nt,
        ring_iter_needs_global_n_mask,
        ring_iter_needs_joint_n_mask,
        local_n_needs_masking,
        global_n_mask_chunk_id,
        local_n_mask_chunk_id,
        joint_n_mask_chunk_id,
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
        cb_lse_in,
        cb_lse_out,
        cb_prev_out,
        cb_out,
        lw_mask,
        is_causal,
        is_balanced,
        is_last_ring_iter);
}

/**
 * Windowed SDPA with user-provided mask.
 */
template <
    uint32_t cb_qk_im,
    uint32_t cb_identity_scale_in,
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t DHt,
    uint32_t scale_fp32>
void sdpa_windowed(
    const uint32_t Skt,
    const uint32_t qk_in0_block_w,
    const uint32_t qk_subblock_w,
    const uint32_t qk_subblock_h,
    const uint32_t qk_in0_num_subblocks,
    const uint32_t qk_in1_num_subblocks,
    const uint32_t qk_num_blocks,
    const uint32_t out_in0_block_w,
    const uint32_t out_subblock_w,
    const uint32_t out_subblock_h,
    const uint32_t out_in0_num_subblocks,
    const uint32_t out_in1_num_subblocks,
    const uint32_t out_num_blocks,
    const uint32_t local_q_start,
    const uint32_t q_chunks_per_core,
    const uint32_t q_chunk_tiles,
    const uint32_t k_chunk_tiles,
    const uint32_t qk_chunk_tiles,
    const uint32_t out_chunk_tiles,
    const uint32_t cb_q_in,
    const uint32_t cb_k_in,
    const uint32_t cb_v_in,
    const uint32_t cb_mask_in,
    const uint32_t cb_col_identity,
    const uint32_t cb_out_im_A,
    const uint32_t cb_out_im_B,
    const uint32_t cb_max_A,
    const uint32_t cb_max_B,
    const uint32_t cb_sum_A,
    const uint32_t cb_sum_B,
    const uint32_t cb_exp_max_diff,
    const uint32_t cb_out) {
    sdpa_inner_loop<
        STANDARD,
        cb_qk_im,
        cb_identity_scale_in,
        0,  // cb_attention_sink (not used)
        0,  // cb_scale_in (not used)
        Sq_chunk_t,
        Sk_chunk_t,
        0,  // NH (not used)
        DHt,
        DHt,    // vDHt = DHt
        false,  // use_attention_sink (not used)
        true,   // use_provided_mask (used)
        false,  // use_padded_mask (not used)
        false,  // use_joint_mask (not used)
        false,  // is_chunked (not used)
        scale_fp32,
        0>(  // sliding_window_size (not used)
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
        0,                  // q_num_chunks (not used)
        local_q_start,
        0,  // chunked_q_chunk_offset (not used)
        0,  // iter_k_chunk_start
        0,  // iter_k_chunk_end (not used -- uses Skt)
        q_chunk_tiles,
        k_chunk_tiles,
        k_chunk_tiles,
        qk_chunk_tiles,
        out_chunk_tiles,
        0,      // mask_chunk_0 (not used)
        0,      // mask_chunk_1 (not used)
        0,      // ring_iter (not used)
        0,      // ring_id (not used)
        0,      // num_local_k_chunks (not used)
        0,      // local_padded_Nt (not used)
        0,      // logical_nt (not used)
        false,  // ring_iter_needs_global_n_mask (not used)
        false,  // ring_iter_needs_joint_n_mask (not used)
        false,  // local_n_needs_masking (not used)
        0,      // global_n_mask_chunk_id (not used)
        0,      // local_n_mask_chunk_id (not used)
        0,      // joint_n_mask_chunk_id (not used)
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
        0,  // cb_lse_in (not used)
        0,  // cb_lse_out (not used)
        0,  // cb_prev_out (not used)
        cb_out);
}
