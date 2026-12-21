// SPDX-License-Identifier: Apache-2.0
// TRISC: Zero-RTA 10x12 (120-core) fused AdaLN + qkvg compute kernel.
// Distributed 12-core 2-pass LN prologue (cb_a_loc -> cb_at_loc -> ring all-gather cb_a[48]),
// then fp32-DST matmul for 4 QKV sub-cols (+ fused bias via cb_ones@cb_bias_b8) and
// (for c_idx < 8) 2 G sub-cols (+ optional QKVG_SIG_GATE sigmoid).
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reduce.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#include "../common/ln_prologue.hpp"
#ifdef QKVG_SIG_GATE
#include "../dit_ew_f32/dit_ew_sfpu.hpp"
#endif

void kernel_main() {
    constexpr uint32_t KB = get_compile_time_arg_val(0);       // 8
    constexpr uint32_t NB = get_compile_time_arg_val(1);       // 3
    constexpr uint32_t MY_PAIRS = get_compile_time_arg_val(2);
    constexpr uint32_t N_SUB = get_compile_time_arg_val(3);    // 6 (cols 0..7) or 4 (cols 8..11)
    if constexpr (MY_PAIRS == 0) return;

    constexpr uint32_t cb_a        = tt::CBIndex::c_0;  // 48t bf16
    constexpr uint32_t cb_w        = tt::CBIndex::c_1;  // 288t bfp8_b
    constexpr uint32_t cb_bias     = tt::CBIndex::c_2;  // 8t bfp8_b
    constexpr uint32_t cb_out      = tt::CBIndex::c_4;  // 8t bf16
    constexpr uint32_t cb_ones     = tt::CBIndex::c_5;  // 2t bf16
    constexpr uint32_t cb_a_loc    = tt::CBIndex::c_7;  // 4t bf16
    constexpr uint32_t cb_f32      = tt::CBIndex::c_9;  // 4t fp32
    constexpr uint32_t cb_sig2     = tt::CBIndex::c_11; // 4t bf16
    constexpr uint32_t cb_sc       = tt::CBIndex::c_12; // 4t bf16
    constexpr uint32_t cb_sb       = tt::CBIndex::c_13; // 4t bf16
    constexpr uint32_t cb_scaler   = tt::CBIndex::c_14; // 1t bf16
    constexpr uint32_t cb_eps      = tt::CBIndex::c_15; // 1t fp32
    constexpr uint32_t cb_ln_p     = tt::CBIndex::c_16; // 2t fp32
    constexpr uint32_t cb_ln_parts = tt::CBIndex::c_17; // 24t fp32
    constexpr uint32_t cb_ln_stats = tt::CBIndex::c_18; // 2t fp32
    constexpr uint32_t cb_ln_xc    = tt::CBIndex::c_19; // 4t fp32
    constexpr uint32_t cb_at_loc   = tt::CBIndex::c_20; // 4t bf16

    mm_block_init(cb_a, cb_w, cb_out, false, 2, 2, KB);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);
    cb_wait_front(cb_ones, 2);
    cb_wait_front(cb_bias, 8);

    auto sum_parts_2rows = [&]() {
        cb_wait_front(cb_ln_parts, 24);
        cb_reserve_back(cb_ln_stats, 2);
        reconfig_data_format(cb_ln_parts, cb_ln_parts);
        pack_reconfig_data_format(cb_ln_stats);
        tile_regs_acquire();
        for (uint32_t r = 0; r < 2; ++r) {
            const uint32_t base = r * 12;
            add_tiles_init(cb_ln_parts, cb_ln_parts, false);
            add_tiles(cb_ln_parts, cb_ln_parts, base + 0, base + 1, r);
            add_tiles_init(cb_ln_parts, cb_ln_parts, true);
            for (uint32_t k = 2; k < 12; k += 2) {
                add_tiles(cb_ln_parts, cb_ln_parts, base + k, base + k + 1, r);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ln_stats);
        pack_tile(1, cb_ln_stats);
        tile_regs_release();
        cb_push_back(cb_ln_stats, 2);
        cb_pop_front(cb_ln_parts, 24);
    };

    for (uint32_t mc = 0; mc < MY_PAIRS; ++mc) {
        // Stage 0: 12-core distributed AdaLN
        cb_wait_front(cb_a_loc, 4);
        cb_wait_front(cb_sc, 4);
        cb_wait_front(cb_sb, 4);

        cb_reserve_back(cb_ln_p, 2);
        reconfig_data_format(cb_a_loc, cb_scaler);
        pack_reconfig_data_format(cb_ln_p);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_a_loc, cb_scaler, cb_ln_p);
        tile_regs_acquire();
        reduce_tile(cb_a_loc, cb_scaler, 0, 0, 0);
        reduce_tile(cb_a_loc, cb_scaler, 1, 0, 0);
        reduce_tile(cb_a_loc, cb_scaler, 2, 0, 1);
        reduce_tile(cb_a_loc, cb_scaler, 3, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ln_p);
        pack_tile(1, cb_ln_p);
        tile_regs_release();
        reduce_uninit();
        cb_push_back(cb_ln_p, 2);

        sum_parts_2rows();

        cb_wait_front(cb_ln_stats, 2);
        cb_reserve_back(cb_ln_xc, 4);
        cb_reserve_back(cb_f32, 4);
        reconfig_data_format(cb_a_loc, cb_ln_stats);
        pack_reconfig_data_format(cb_ln_xc);
        for (uint32_t r = 0; r < 2; ++r) {
            const uint32_t t0 = r * 2;
            tile_regs_acquire();
            sub_bcast_cols_init_short(cb_a_loc, cb_ln_stats);
            sub_tiles_bcast_cols(cb_a_loc, cb_ln_stats, t0 + 0, r, 0);
            sub_tiles_bcast_cols(cb_a_loc, cb_ln_stats, t0 + 1, r, 1);
            sub_tiles_bcast_cols(cb_a_loc, cb_ln_stats, t0 + 0, r, 2);
            sub_tiles_bcast_cols(cb_a_loc, cb_ln_stats, t0 + 1, r, 3);
            square_tile_init();
            square_tile(2);
            square_tile(3);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_ln_xc);
            pack_tile(1, cb_ln_xc);
            pack_tile(2, cb_f32);
            pack_tile(3, cb_f32);
            tile_regs_release();
        }
        cb_push_back(cb_ln_xc, 4);
        cb_push_back(cb_f32, 4);
        cb_pop_front(cb_ln_stats, 2);
        cb_pop_front(cb_a_loc, 4);

        cb_wait_front(cb_f32, 4);
        cb_reserve_back(cb_ln_p, 2);
        reconfig_data_format(cb_f32, cb_scaler);
        pack_reconfig_data_format(cb_ln_p);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_f32, cb_scaler, cb_ln_p);
        tile_regs_acquire();
        reduce_tile(cb_f32, cb_scaler, 0, 0, 0);
        reduce_tile(cb_f32, cb_scaler, 1, 0, 0);
        reduce_tile(cb_f32, cb_scaler, 2, 0, 1);
        reduce_tile(cb_f32, cb_scaler, 3, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ln_p);
        pack_tile(1, cb_ln_p);
        tile_regs_release();
        reduce_uninit();
        cb_push_back(cb_ln_p, 2);
        cb_pop_front(cb_f32, 4);

        // Overlap sigmoid(sc) with Pass 2 partial-sum ring.
        cb_reserve_back(cb_sig2, 4);
        reconfig_data_format_srca(cb_sc);
        pack_reconfig_data_format(cb_sig2);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_sc);
        for (uint32_t j = 0; j < 4; ++j) copy_tile(cb_sc, j, j);
#ifdef ADALN_SIG_POLY
        sigmoid_poly_init();
        for (uint32_t j = 0; j < 4; ++j) sigmoid_poly_tile_noinit<1>(j);
#else
        MATH((llk_math_eltwise_unary_sfpu_sigmoid_init<false>()));
        for (uint32_t j = 0; j < 4; ++j)
            MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(j, VectorMode::RC)));
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile_block(0, cb_sig2, 4);
        tile_regs_release();
        cb_push_back(cb_sig2, 4);
        cb_pop_front(cb_sc, 4);

        sum_parts_2rows();

        cb_wait_front(cb_ln_stats, 2);
        cb_reserve_back(cb_f32, 2);
        reconfig_data_format(cb_ln_stats, cb_eps);
        pack_reconfig_data_format(cb_f32);
        add_tiles_init(cb_ln_stats, cb_eps);
        tile_regs_acquire();
        add_tiles(cb_ln_stats, cb_eps, 0, 0, 0);
        add_tiles(cb_ln_stats, cb_eps, 1, 0, 1);
        rsqrt_tile_init();
        rsqrt_tile(0);
        rsqrt_tile(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_f32);
        pack_tile(1, cb_f32);
        tile_regs_release();
        cb_push_back(cb_f32, 2);
        cb_pop_front(cb_ln_stats, 2);

        cb_wait_front(cb_ln_xc, 4);
        cb_wait_front(cb_f32, 2);
        cb_wait_front(cb_sig2, 4);
        cb_reserve_back(cb_at_loc, 4);
        pack_reconfig_data_format(cb_at_loc);
        tile_regs_acquire();
        reconfig_data_format(cb_ln_xc, cb_f32);
        mul_bcast_cols_init_short(cb_ln_xc, cb_f32);
        mul_tiles_bcast_cols(cb_ln_xc, cb_f32, 0, 0, 0);
        mul_tiles_bcast_cols(cb_ln_xc, cb_f32, 1, 0, 1);
        mul_tiles_bcast_cols(cb_ln_xc, cb_f32, 2, 1, 2);
        mul_tiles_bcast_cols(cb_ln_xc, cb_f32, 3, 1, 3);
        reconfig_data_format_srcb(cb_sig2);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sig2);
        for (uint32_t j = 0; j < 4; ++j)
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sig2, j, j);
        reconfig_data_format_srcb(cb_sb);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sb);
        for (uint32_t j = 0; j < 4; ++j) {
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sb, j, j);
            round_bf16_rne_tile(j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile_block(0, cb_at_loc, 4);
        tile_regs_release();
        cb_push_back(cb_at_loc, 4);
        cb_pop_front(cb_ln_xc, 4);
        cb_pop_front(cb_f32, 2);
        cb_pop_front(cb_sig2, 4);
        cb_pop_front(cb_sb, 4);

        // Stage 1: QKV (ns=0..3) + G (ns=4..5 for cols 0..7)
        reconfig_data_format(cb_w, cb_a);
        pack_reconfig_data_format(cb_out);
        mm_block_init_short(cb_a, cb_w, false, 2, 2, KB);
#ifdef QKVG_SIG_GATE
        MATH((ckernel::sfpu::_dit_ew_sfpu_init_()));
#endif
        cb_wait_front(cb_a, 48);
        for (uint32_t ns = 0; ns < N_SUB; ++ns) {
            if (mc == 0) cb_wait_front(cb_w, (ns + 1) * 48);
            const uint32_t w_base = ns * 48;
            tile_regs_acquire();
            for (uint32_t kb = 0; kb < NB; ++kb) {
                const uint32_t a_off = kb * 16;
                const uint32_t w_off = w_base + kb * 16;
                for (uint32_t k = 0; k < KB; ++k) {
                    matmul_block(cb_a, cb_w, a_off + k, w_off + k * 2, 0, false, 2, 2, KB);
                }
            }
            if (ns < 4) {
                matmul_block(cb_ones, cb_bias, 0, ns * 2, 0, false, 2, 2, 1);
            }
#ifdef QKVG_SIG_GATE
            else {
                for (uint32_t d = 0; d < 4; ++d) dit_ew_f32_tile<0, 0, 2>(d);
            }
#endif
            tile_regs_commit();
            cb_reserve_back(cb_out, 4);
            tile_regs_wait();
            pack_tile_block(0, cb_out, 4);
            tile_regs_release();
            cb_push_back(cb_out, 4);
        }
        cb_pop_front(cb_a, 48);
    }
    cb_pop_front(cb_w, N_SUB * 48);
    cb_pop_front(cb_bias, 8);
    cb_pop_front(cb_ones, 2);
}
