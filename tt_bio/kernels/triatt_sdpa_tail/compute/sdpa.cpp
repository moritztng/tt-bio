// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Triangle-attention SDPA with fused gated out-projection + residual (`sdpa_tail`).
//
// Each core owns one (batch_range, head h, q_chunk) as in triatt_sdpa, with GATE_EPILOGUE enabled on
// sdpa_standard so NORM multiplies by sigmoid(g) in the same DST acquire and writes y_local = o * sigmoid(g)
// into cb_out (c_16). After sdpa_standard finishes batch row nb (and has popped cb_qk_im = c_24), the writer
// all-gathers y_local across the 16 head cores of this (batch_group, q_chunk) rectangle into cb_y_all
// (reusing c_24 when qk_chunk_tiles >= 16 * Sq_chunk_t, else c_18) and pushes cb_z_in (c_13) once all 16
// heads have landed. This compute kernel then contracts y_all[m, 0..15] @ Wo[0..15, n=h] in fp32 DST,
// adds z_in[m, h] directly in fp32 DST with round-to-nearest-even, and packs z_new into cb_z_out (c_17).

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
#endif
#include "../../triatt_sdpa/compute/compute_common.hpp"

#ifndef TAIL_ABL
#define TAIL_ABL 0
#endif
#ifndef CORE_ABL
#define CORE_ABL 0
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

#ifdef BF16_DST_WO
    // bf16 DST holds 8 tiles: single acquire covers all valid_q_tiles (up to 6 at 1024, 4 at 512, 2 at 256).
    // Accumulate u = y_all @ Wo from 0.0 (8x smaller than z_in, so bf16 RNE noise stays below z_in's ULP),
    // then add z_in once at the end via add_tiles_init(cb_zero, cb_z_in, acc_to_dest=true): matches fp32 f64 parity.
    const uint32_t sb = (valid_q_tiles <= 8) ? valid_q_tiles : 4;
#else
    // fp32 DST holds 4 tiles: preload z_in into DST[0..sb-1] and accumulate y_all @ Wo directly onto it
    // (no separate add_binary_tile, and sb=4 at 256/512, sb=3 at 1024 cuts DST acquires in half).
    const uint32_t sb = (valid_q_tiles == 6) ? 3 : (valid_q_tiles >= 4 ? 4 : valid_q_tiles);
#endif

    auto run_wo_resid = [&]() {
        // Writer pushes cb_z_in ONLY AFTER all 16 heads' y_local have landed in cb_y_all.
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
            mm_block_init_short(cb_y_all, cb_wo, 0, 1, sb, 1);
            for (uint32_t k = 0; k < NQH; ++k) {
                matmul_block(cb_y_all, cb_wo, k * Sq_chunk_t + m0, k, 0, 0, 1, sb, 1);
            }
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

    // 1-row-lagged pipeline: while compute runs sdpa_standard(nb), writer runs the 2-phase ring
    // all-gather of row (nb - 1) into dedicated cb_y_all (c_18) + DRAM I/O, hiding 100% of exchange.
    for (uint32_t nb = local_batch_start; nb < local_batch_end; ++nb) {
#if (CORE_ABL & 4)
        cb_wait_front(cb_q_in, q_chunk_tiles);
        cb_wait_front(cb_k_in, k_chunk_tiles);
        cb_wait_front(cb_v_in, v_chunk_tiles);
#ifdef GATE_EPILOGUE
        cb_wait_front(tt::CBIndex::c_12, Sq_chunk_t);
        cb_pop_front(tt::CBIndex::c_12, Sq_chunk_t);
#endif
        cb_reserve_back(cb_out, out_chunk_tiles);
        cb_push_back(cb_out, out_chunk_tiles);
        cb_pop_front(cb_v_in, v_chunk_tiles);
        cb_pop_front(cb_k_in, k_chunk_tiles);
        cb_pop_front(cb_q_in, q_chunk_tiles);
#else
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
#endif

        if (nb > local_batch_start) {
            run_wo_resid();
        }
    }
    run_wo_resid();
}
