// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_trans_pb compute (tt_bio/pair_trans_pb.py):
//   Stage-major batched fused Pairformer Transition(z) + optional APB._pair_bias epilogue.
//   Processes CMP_BATCH (2 or 4) row tiles per batch across 3 stages:
//     Stage A: Fast batched fp32-statistics LayerNorm (cb_xraw -> cb_x, keeping cb_xraw for residual).
//              LN_FUSE_TAIL=1 collapses (xc * rstd) * gamma + beta into ONE DST acquire via DEST_TO_SRCB.
//     Stage B: Uniform-bf16 batched SwiGLU (ZERO reconfig_data_format across fc1/fc2/gate/fc3!):
//              - FC2_SEP=1: fc1 (pack-thread LUT2 SiLU) -> cb_gate, fc2 -> cb_fc2 (1 mm_block_init_short
//                covers BOTH fc1 & fc2!), mul_tiles(cb_fc2, cb_gate) -> cb_hid (1 mul_tiles_init!).
//              - FC2_SEP=0: fc1 -> cb_gate, fc2 + DEST_TO_SRCB gate mul -> cb_hid (no cb_fc2).
//              - fc3 + residual z (cb_xraw) -> cb_out (DRAM) [+ cb_zb (L1) when HM=1].
//                FC3_SEP=1: batched fc3 -> fp32 cb_fc3 (1 mm_block_init_short), then add_tiles(cb_fc3, cb_xraw).
//                FC3_SEP=0: seed_res + fc3 per row (zero reconfig since all bf16).
//     Stage C (HM == 1): Fast batched LN on cb_zb -> z'_norm @ w_pb -> transpose -> cb_pbout.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW

#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/transpose_wh.h"
#include "../common/ln_prologue.hpp"

#define WS_PACK_SILU 1
#define WS_SILU_LUT2 1
#if defined(TRISC_PACK)
#include "llk_math_eltwise_unary_sfpu_silu.h"
#endif
#include "../trimul_gin_moved/sigmoid_poly.hpp"

#ifndef HM
#define HM 0
#endif
#ifndef CMP_BATCH
#define CMP_BATCH 4
#endif
#ifndef J_CHUNK
#define J_CHUNK 8
#endif
#ifndef FC2_SEP
#define FC2_SEP 1
#endif
#ifndef FC3_SEP
#define FC3_SEP 1
#endif
#ifndef LN_FUSE_TAIL
#define LN_FUSE_TAIL 1
#endif
#ifndef DO_RESID
#define DO_RESID 1
#endif
#ifndef ABL
#define ABL 0
#endif
#ifndef PB_FID
#define PB_FID MathFidelity::HiFi3
#endif

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t NH = get_compile_time_arg_val(1);
constexpr uint32_t CT = get_compile_time_arg_val(2);

constexpr uint32_t cb_w12 = 0;
constexpr uint32_t cb_w3 = 1;
constexpr uint32_t cb_out = 2;
constexpr uint32_t cb_gate = 3;
constexpr uint32_t cb_fc2 = 4;
constexpr uint32_t cb_hid = 5;
constexpr uint32_t cb_x = 6;
constexpr uint32_t cb_xraw = 7;
constexpr uint32_t cb_gamma = 8;
constexpr uint32_t cb_beta = 9;
constexpr uint32_t cb_scaler = 10;
constexpr uint32_t cb_eps = 11;
constexpr uint32_t cb_mean = 12;
constexpr uint32_t cb_var = 13;
constexpr uint32_t cb_rstd = 14;
constexpr uint32_t cb_xc = 16;
constexpr uint32_t cb_tmp = 17;
constexpr uint32_t cb_fc3 = 18;
constexpr uint32_t cb_zb = 19;
constexpr uint32_t cb_wpb = 20;
constexpr uint32_t cb_gpb = 21;
constexpr uint32_t cb_bpb = 22;
constexpr uint32_t cb_pbtmp = 23;
constexpr uint32_t cb_pbout = 24;

ALWI void row_mean_batch(uint32_t in, uint32_t out, uint32_t B, bool pop) {
    reconfig_data_format(in, cb_scaler);
    pack_reconfig_data_format(out);
    cb_wait_front(in, B * Kt);
    cb_reserve_back(out, B);
    tile_regs_acquire();
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(in, cb_scaler, out);
    MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t i = 0; i < Kt; ++i) {
            MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(in, cb_scaler, b)));
            UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(in, cb_scaler, b * Kt + i, 0)));
        }
    }
    reduce_uninit<true>();
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < B; ++b) pack_tile(b, out);
    tile_regs_release();
    cb_push_back(out, B);
    if (pop) cb_pop_front(in, B * Kt);
}

enum BatchOp { B_SUB_COL, B_MUL, B_MUL_COL, B_MUL_ROW, B_ADD_ROW };

template <BatchOp OP>
ALWI void stage_batch(uint32_t a, uint32_t b_cb, uint32_t out, uint32_t B) {
    reconfig_data_format(a, b_cb);
    pack_reconfig_data_format(out);
    if constexpr (OP == B_SUB_COL) sub_bcast_cols_init_short(a, b_cb);
    if constexpr (OP == B_MUL) {
        mul_tiles_init(a, b_cb);
        ln_prologue::mul_math_init<BroadcastType::NONE, LN_QFID>(a, b_cb);
    }
    if constexpr (OP == B_MUL_COL) {
        mul_bcast_cols_init_short(a, b_cb);
        ln_prologue::mul_math_init<BroadcastType::COL, LN_CFID>(a, b_cb);
    }
    if constexpr (OP == B_MUL_ROW) {
        mul_bcast_rows_init_short(a, b_cb);
        ln_prologue::mul_math_init<BroadcastType::ROW, LN_GFID>(a, b_cb);
    }
    if constexpr (OP == B_ADD_ROW) add_bcast_rows_init_short(a, b_cb);
    cb_reserve_back(out, B * Kt);
    for (uint32_t row = 0; row < B; ++row) {
        const uint32_t base = row * Kt;
        tile_regs_acquire();
        for (uint32_t i = 0; i < Kt; ++i) {
            if constexpr (OP == B_SUB_COL) sub_tiles_bcast_cols(a, b_cb, base + i, row, i);
            if constexpr (OP == B_MUL) ln_prologue::mul<BroadcastType::NONE, LN_QFID>(a, b_cb, base + i, base + i, i);
            if constexpr (OP == B_MUL_COL) ln_prologue::mul<BroadcastType::COL, LN_CFID>(a, b_cb, base + i, row, i);
            if constexpr (OP == B_MUL_ROW) ln_prologue::mul<BroadcastType::ROW, LN_GFID>(a, b_cb, base + i, i, i);
            if constexpr (OP == B_ADD_ROW) add_tiles_bcast_rows(a, b_cb, base + i, i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < Kt; ++i) pack_tile(i, out);
        tile_regs_release();
    }
    cb_push_back(out, B * Kt);
}

ALWI void layer_norm_batch(uint32_t src_cb, uint32_t g_cb, uint32_t b_cb, uint32_t dst_cb, uint32_t B, bool pop_src) {
    row_mean_batch(src_cb, cb_mean, B, false);
    cb_wait_front(cb_mean, B);
    stage_batch<B_SUB_COL>(src_cb, cb_mean, cb_xc, B);
    if (pop_src) cb_pop_front(src_cb, B * Kt);
    cb_pop_front(cb_mean, B);
    cb_wait_front(cb_xc, B * Kt);
    stage_batch<B_MUL>(cb_xc, cb_xc, cb_tmp, B);
    row_mean_batch(cb_tmp, cb_var, B, true);
    cb_wait_front(cb_var, B);
    reconfig_data_format(cb_var, cb_eps);
    pack_reconfig_data_format(cb_rstd);
    add_tiles_init(cb_var, cb_eps);
    cb_reserve_back(cb_rstd, B);
    tile_regs_acquire();
    for (uint32_t b = 0; b < B; ++b) add_tiles(cb_var, cb_eps, b, 0, b);
    rsqrt_tile_init();
    for (uint32_t b = 0; b < B; ++b) rsqrt_tile(b);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t b = 0; b < B; ++b) pack_tile(b, cb_rstd);
    tile_regs_release();
    cb_push_back(cb_rstd, B);
    cb_pop_front(cb_var, B);
    cb_wait_front(cb_rstd, B);

#if LN_FUSE_TAIL
    // Fused (xc * rstd) * gamma + beta in ONE DST acquire per row via DEST_TO_SRCB.
    // gamma and beta were row-0-replicated across all 32 rows by the reader before multicast.
    pack_reconfig_data_format(dst_cb);
    for (uint32_t row = 0; row < B; ++row) {
        const uint32_t base = row * Kt;
        tile_regs_acquire();
        reconfig_data_format(cb_xc, cb_rstd);
        mul_bcast_cols_init_short(cb_xc, cb_rstd);
        ln_prologue::mul_math_init<BroadcastType::COL, LN_CFID>(cb_xc, cb_rstd);
        for (uint32_t i = 0; i < Kt; ++i) {
            ln_prologue::mul<BroadcastType::COL, LN_CFID>(cb_xc, cb_rstd, base + i, row, i);
        }
        reconfig_data_format_srca(cb_xc, g_cb);
        UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
            false, false, g_cb)));
        MATH((llk_math_eltwise_binary_init<ELWMUL, BroadcastType::NONE, LN_GFID,
                                           EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
        for (uint32_t i = 0; i < Kt; ++i) {
            UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(g_cb, i)));
            MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, LN_GFID,
                                          EltwiseBinaryReuseDestType::DEST_TO_SRCB>(g_cb, g_cb, i, true)));
        }
        UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
            false, false, b_cb)));
        MATH((llk_math_eltwise_binary_init<ELWADD, BroadcastType::NONE, MathFidelity::HiFi4,
                                           EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
        for (uint32_t i = 0; i < Kt; ++i) {
            UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(b_cb, i)));
            MATH((llk_math_eltwise_binary<ELWADD, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
                                          EltwiseBinaryReuseDestType::DEST_TO_SRCB>(b_cb, b_cb, i, true)));
        }
        tile_regs_commit();
        cb_reserve_back(dst_cb, Kt);
        tile_regs_wait();
        pack_tile_block(0, dst_cb, Kt);
        tile_regs_release();
        cb_push_back(dst_cb, Kt);
    }
    cb_pop_front(cb_xc, B * Kt);
    cb_pop_front(cb_rstd, B);
#else
    stage_batch<B_MUL_COL>(cb_xc, cb_rstd, cb_tmp, B);
    cb_pop_front(cb_xc, B * Kt);
    cb_pop_front(cb_rstd, B);
    cb_wait_front(cb_tmp, B * Kt);
    stage_batch<B_MUL_ROW>(cb_tmp, g_cb, cb_xc, B);
    cb_pop_front(cb_tmp, B * Kt);
    cb_wait_front(cb_xc, B * Kt);
    stage_batch<B_ADD_ROW>(cb_xc, b_cb, dst_cb, B);
    cb_pop_front(cb_xc, B * Kt);
#endif
}

ALWI void pack_silu_block4(uint32_t dst_cb) {
    cb_reserve_back(dst_cb, 4);
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
        semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    for (uint32_t i = 0; i < 4; ++i) {
        silu_lut2_tile_pack_nostall(i);
    }
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    pack_tile_block(0, dst_cb, 4);
    tile_regs_release();
    cb_push_back(dst_cb, 4);
}

void kernel_main() {
    static_assert(Kt == 4 && CT == 4 && NH % 4 == 0 && J_CHUNK % 4 == 0 && NH % J_CHUNK == 0);
    const uint32_t nrows = get_arg_val<uint32_t>(0);
    if (nrows == 0) return;

    mm_block_init(cb_x, cb_w12, cb_gate, false, 4, 1, Kt);
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));

    cb_wait_front(cb_w12, Kt * 2 * NH);
    cb_wait_front(cb_w3, NH * CT);
    cb_wait_front(cb_gamma, Kt);
    cb_wait_front(cb_beta, Kt);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);
#if HM
    cb_wait_front(cb_wpb, Kt);
    cb_wait_front(cb_gpb, Kt);
    cb_wait_front(cb_bpb, Kt);
#endif

    for (uint32_t r = 0; r < nrows; r += CMP_BATCH) {
        const uint32_t B = (nrows - r < CMP_BATCH) ? (nrows - r) : CMP_BATCH;

        if constexpr (ABL & 1) {
            cb_wait_front(cb_xraw, B * Kt);
            cb_pop_front(cb_xraw, B * Kt);
            cb_reserve_back(cb_out, B * CT);
            cb_push_back(cb_out, B * CT);
#if HM
            cb_reserve_back(cb_pbout, B);
            cb_push_back(cb_pbout, B);
#endif
            continue;
        }

        // ============================================================
        // STAGE A: Batched LayerNorm (cb_xraw -> cb_x; keep cb_xraw!)
        // ============================================================
        layer_norm_batch(cb_xraw, cb_gamma, cb_beta, cb_x, B, /*pop_src=*/!(DO_RESID));
        cb_wait_front(cb_x, B * Kt);

        // ============================================================
        // STAGE B: Uniform-bf16 Batched SwiGLU + fc3 + resid
        //   All operands (cb_x, cb_w12, cb_w3, cb_gate, cb_fc2, cb_hid, cb_xraw, cb_out)
        //   are bfloat16 -> ZERO reconfig_data_format calls inside Stage B!
        // ============================================================
        silu_lut2_init_pack();
        reconfig_data_format(cb_w12, cb_x);
        pack_reconfig_data_format(cb_gate);

#if FC2_SEP
        // Chunk NH into J_CHUNK-wide groups (e.g. J_CHUNK=8 -> 2 chunks; J_CHUNK=16 -> 1 chunk).
        // Per chunk: ONE mm_block_init_short covers ALL fc1 + ALL fc2 across all B rows!
        // Then ONE mul_tiles_init covers ALL B * J_CHUNK gate multiplies!
        cb_reserve_back(cb_hid, B * NH);
        for (uint32_t j0 = 0; j0 < NH; j0 += J_CHUNK) {
            mm_block_init_short(cb_x, cb_w12, false, 4, 1, Kt);
            // 1. fc1 + pack-thread LUT2 SiLU -> cb_gate (B * J_CHUNK tiles)
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t xbase = b * Kt;
                for (uint32_t j = j0; j < j0 + J_CHUNK; j += 4) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < Kt; ++k) {
                        matmul_block(cb_x, cb_w12, xbase + k, k * 2 * NH + j, 0, false, 4, 1, Kt);
                    }
                    tile_regs_commit();
                    pack_silu_block4(cb_gate);
                }
            }
            // 2. fc2 -> cb_fc2 (B * J_CHUNK tiles), STILL armed with exact same mm_block_init_short!
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t xbase = b * Kt;
                for (uint32_t j = j0; j < j0 + J_CHUNK; j += 4) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < Kt; ++k) {
                        matmul_block(cb_x, cb_w12, xbase + k, k * 2 * NH + NH + j, 0, false, 4, 1, Kt);
                    }
                    tile_regs_commit();
                    cb_reserve_back(cb_fc2, 4);
                    tile_regs_wait();
                    pack_tile_block(0, cb_fc2, 4);
                    tile_regs_release();
                    cb_push_back(cb_fc2, 4);
                }
            }
            // 3. gate * fc2 -> cb_hid (B * J_CHUNK tiles), ONE mul_tiles_init (HiFi4)!
            cb_wait_front(cb_gate, B * J_CHUNK);
            cb_wait_front(cb_fc2, B * J_CHUNK);
            mul_tiles_init(cb_fc2, cb_gate);
            ln_prologue::mul_math_init<BroadcastType::NONE, MathFidelity::HiFi4>(cb_fc2, cb_gate);
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t jj = 0; jj < J_CHUNK; jj += 4) {
                    const uint32_t idx = b * J_CHUNK + jj;
                    const uint32_t hidx = b * NH + j0 + jj;
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < 4; ++i) {
                        ln_prologue::mul<BroadcastType::NONE, MathFidelity::HiFi4>(
                            cb_fc2, cb_gate, idx + i, idx + i, i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, cb_hid, hidx + i);
                    tile_regs_release();
                }
            }
            cb_pop_front(cb_gate, B * J_CHUNK);
            cb_pop_front(cb_fc2, B * J_CHUNK);
        }
        cb_push_back(cb_hid, B * NH);
#else
        // FC2_SEP=0: fc1 -> cb_gate (J_CHUNK wide), then fc2 + DEST_TO_SRCB gate mul -> cb_hid
        // (No cb_fc2 needed, zero reconfig_data_format since all bf16).
        cb_reserve_back(cb_hid, B * NH);
        for (uint32_t j0 = 0; j0 < NH; j0 += J_CHUNK) {
            mm_block_init_short(cb_x, cb_w12, false, 4, 1, Kt);
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t xbase = b * Kt;
                for (uint32_t j = j0; j < j0 + J_CHUNK; j += 4) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < Kt; ++k) {
                        matmul_block(cb_x, cb_w12, xbase + k, k * 2 * NH + j, 0, false, 4, 1, Kt);
                    }
                    tile_regs_commit();
                    pack_silu_block4(cb_gate);
                }
            }
            cb_wait_front(cb_gate, B * J_CHUNK);
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t xbase = b * Kt;
                for (uint32_t jj = 0; jj < J_CHUNK; jj += 4) {
                    const uint32_t j = j0 + jj;
                    if (b > 0 || jj > 0) {
                        mm_block_init_short(cb_x, cb_w12, false, 4, 1, Kt);
                    }
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < Kt; ++k) {
                        matmul_block(cb_x, cb_w12, xbase + k, k * 2 * NH + NH + j, 0, false, 4, 1, Kt);
                    }
                    UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                        false, false, cb_gate)));
                    MATH((llk_math_eltwise_binary_init<ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4,
                                                       EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
                    const uint32_t gidx = b * J_CHUNK + jj;
                    for (uint32_t i = 0; i < 4; ++i) {
                        UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                            cb_gate, gidx + i)));
                        MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
                                                      EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                            cb_gate, cb_gate, i, true)));
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    const uint32_t hidx = b * NH + j;
                    for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, cb_hid, hidx + i);
                    tile_regs_release();
                }
            }
            cb_pop_front(cb_gate, B * J_CHUNK);
        }
        cb_push_back(cb_hid, B * NH);
#endif
        cb_pop_front(cb_x, B * Kt);

        // ------------------------------------------------------------
        // fc3 + residual z (cb_xraw) -> cb_out [+ cb_zb when HM=1]
        // ------------------------------------------------------------
        cb_wait_front(cb_hid, B * NH);
#if DO_RESID && FC3_SEP
        // ONE mm_block_init_short for ALL B rows -> fp32 cb_fc3, then ONE add_tiles_init(cb_fc3, cb_xraw)
        // Exact single bf16 rounding for z + fp32(fc3), identical to seed_res!
        mm_block_init_short(cb_hid, cb_w3, false, CT, 1, NH);
        pack_reconfig_data_format(cb_fc3);
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t hbase = b * NH;
            tile_regs_acquire();
            for (uint32_t k = 0; k < NH; ++k) {
                matmul_block(cb_hid, cb_w3, hbase + k, k * CT, 0, false, CT, 1, NH);
            }
            tile_regs_commit();
            cb_reserve_back(cb_fc3, CT);
            tile_regs_wait();
            pack_tile_block(0, cb_fc3, CT);
            tile_regs_release();
            cb_push_back(cb_fc3, CT);
        }
        cb_pop_front(cb_hid, B * NH);

        cb_wait_front(cb_fc3, B * CT);
        reconfig_data_format(cb_fc3, cb_xraw);
        pack_reconfig_data_format(cb_out);
        add_tiles_init(cb_fc3, cb_xraw);
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t base = b * CT;
            tile_regs_acquire();
            for (uint32_t c = 0; c < CT; ++c) {
                add_tiles(cb_fc3, cb_xraw, base + c, base + c, c);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, CT);
#if HM
            cb_reserve_back(cb_zb, CT);
#endif
            tile_regs_wait();
            pack_tile_block(0, cb_out, CT);
#if HM
            pack_tile_block(0, cb_zb, CT);
#endif
            tile_regs_release();
            cb_push_back(cb_out, CT);
#if HM
            cb_push_back(cb_zb, CT);
#endif
        }
        cb_pop_front(cb_fc3, B * CT);
        cb_pop_front(cb_xraw, B * Kt);
#else
        // FC3_SEP=0 (or !DO_RESID): seed_res per row (zero reconfig since all bf16!)
#if !DO_RESID
        mm_block_init_short(cb_hid, cb_w3, false, CT, 1, NH);
#endif
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t hbase = b * NH;
            const uint32_t rbase = b * CT;
            tile_regs_acquire();
#if DO_RESID
            copy_tile_to_dst_init_short(cb_xraw);
            for (uint32_t c = 0; c < CT; ++c) copy_tile(cb_xraw, rbase + c, c);
            mm_block_init_short(cb_hid, cb_w3, false, CT, 1, NH);
#endif
            for (uint32_t k = 0; k < NH; ++k) {
                matmul_block(cb_hid, cb_w3, hbase + k, k * CT, 0, false, CT, 1, NH);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, CT);
#if HM
            cb_reserve_back(cb_zb, CT);
#endif
            tile_regs_wait();
            pack_tile_block(0, cb_out, CT);
#if HM
            pack_tile_block(0, cb_zb, CT);
#endif
            tile_regs_release();
            cb_push_back(cb_out, CT);
#if HM
            cb_push_back(cb_zb, CT);
#endif
        }
        cb_pop_front(cb_hid, B * NH);
#if DO_RESID
        cb_pop_front(cb_xraw, B * Kt);
#endif
#endif

        // ============================================================
        // STAGE C (HM == 1): Fused APB._pair_bias epilogue on cb_zb!
        //   LN_pb(z') -> cb_x -> matmul(cb_x, cb_wpb) -> cb_pbtmp -> transpose -> cb_pbout
        //   (Overlaps 100% with DRAM write of z' from cb_out!)
        // ============================================================
#if HM
        layer_norm_batch(cb_zb, cb_gpb, cb_bpb, cb_x, B, /*pop_src=*/true);
        cb_wait_front(cb_x, B * Kt);
        cb_reserve_back(cb_pbtmp, B);
        reconfig_data_format(cb_wpb, cb_x);
        pack_reconfig_data_format(cb_pbtmp);
        mm_block_init_short(cb_x, cb_wpb, false, 1, B, Kt);
        tile_regs_acquire();
        for (uint32_t k = 0; k < Kt; ++k) {
            matmul_block(cb_x, cb_wpb, k, k, 0, false, 1, B, Kt);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t b = 0; b < B; ++b) pack_tile<true>(b, cb_pbtmp, b);
        tile_regs_release();
        cb_pop_front(cb_x, B * Kt);
        cb_push_back(cb_pbtmp, B);

        cb_wait_front(cb_pbtmp, B);
        cb_reserve_back(cb_pbout, B);
        transpose_wh_init_short(cb_pbtmp);
        pack_reconfig_data_format(cb_pbout);
        tile_regs_acquire();
        for (uint32_t b = 0; b < B; ++b) transpose_wh_tile(cb_pbtmp, b, b);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t b = 0; b < B; ++b) pack_tile<true>(b, cb_pbout, b);
        tile_regs_release();
        cb_pop_front(cb_pbtmp, B);
        cb_push_back(cb_pbout, B);
#endif
    }
}
