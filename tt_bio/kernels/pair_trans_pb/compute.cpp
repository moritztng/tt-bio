// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_trans_pb compute (tt_bio/pair_trans_pb.py):
//   Stage-major batched fused Transition(z) + optional APB._pair_bias.
//   Supports:
//     - MM2X2=1: 2x2 (rt=2, ct=2) matmul_block for fc1, fc2, fc3 (-20% unpack traffic).
//     - GATE_FID: HiFi2 (exact for bf16 x bf16!) vs HiFi4 for gate mul_tiles.
//     - PB_FOLD=1: weight-folded 1-pass APB._pair_bias: P = z' @ W_pb_c (fp32),
//                  rstd = rsqrt(max(E[z'^2] - E[z']^2, 0) + eps), pb = P * rstd + b_pb -> transpose.
//     - STAGE_MASK (bitmask for stage attribution):
//         bit 0 (1): Stage A (LN_z)
//         bit 1 (2): fc1 + silu
//         bit 2 (4): fc2
//         bit 3 (8): gate mul
//         bit 4 (16): fc3 + resid
//         bit 5 (32): Stage C (pb)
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
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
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
#ifndef PB_FOLD
#define PB_FOLD 0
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
#define FC3_SEP 0
#endif
#ifndef MM2X2
#define MM2X2 0
#endif
#ifndef GATE_FID
#define GATE_FID MathFidelity::HiFi2
#endif
#ifndef DO_RESID
#define DO_RESID 1
#endif
#ifndef ABL
#define ABL 0
#endif
#ifndef STAGE_MASK
#define STAGE_MASK 63
#endif

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t NH = get_compile_time_arg_val(1);
constexpr uint32_t CT = get_compile_time_arg_val(2);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(3);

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
    stage_batch<B_MUL_COL>(cb_xc, cb_rstd, cb_tmp, B);
    cb_pop_front(cb_xc, B * Kt);
    cb_pop_front(cb_rstd, B);
    cb_wait_front(cb_tmp, B * Kt);
    stage_batch<B_MUL_ROW>(cb_tmp, g_cb, cb_xc, B);
    cb_pop_front(cb_tmp, B * Kt);
    cb_wait_front(cb_xc, B * Kt);
    stage_batch<B_ADD_ROW>(cb_xc, b_cb, dst_cb, B);
    cb_pop_front(cb_xc, B * Kt);
}

ALWI void pack_silu_4(uint32_t dst_cb, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
        semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    for (uint32_t i = 0; i < 4; ++i) silu_lut2_tile_pack_nostall(i);
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    pack_tile<true>(0, dst_cb, i0);
    pack_tile<true>(1, dst_cb, i1);
    pack_tile<true>(2, dst_cb, i2);
    pack_tile<true>(3, dst_cb, i3);
    tile_regs_release();
}

ALWI void pack_silu_block4(uint32_t dst_cb) {
    cb_reserve_back(dst_cb, 4);
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
        semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    for (uint32_t i = 0; i < 4; ++i) silu_lut2_tile_pack_nostall(i);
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
#if PB_FOLD
    cb_wait_front(cb_bpb, 1);
#else
    cb_wait_front(cb_gpb, Kt);
    cb_wait_front(cb_bpb, Kt);
#endif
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
        if constexpr (STAGE_MASK & 1) {
            layer_norm_batch(cb_xraw, cb_gamma, cb_beta, cb_x, B, /*pop_src=*/!(DO_RESID));
        } else {
            cb_wait_front(cb_xraw, B * Kt);
            if constexpr (!DO_RESID) cb_pop_front(cb_xraw, B * Kt);
            cb_reserve_back(cb_x, B * Kt);
            cb_push_back(cb_x, B * Kt);
        }
        cb_wait_front(cb_x, B * Kt);

        // ============================================================
        // STAGE B: Batched SwiGLU + fc3 + resid
        // ============================================================
        if constexpr (STAGE_MASK & 14) {
            silu_lut2_init_pack();
            cb_reserve_back(cb_hid, B * NH);
            for (uint32_t j0 = 0; j0 < NH; j0 += J_CHUNK) {
                const bool use2x2 = (MM2X2 != 0) && ((B & 1) == 0);
                reconfig_data_format(cb_w12, cb_x);
                pack_reconfig_data_format(cb_gate);
                if (use2x2) {
                    mm_block_init_short(cb_x, cb_w12, false, 2, 2, Kt);
                } else {
                    mm_block_init_short(cb_x, cb_w12, false, 4, 1, Kt);
                }

                // 1. fc1 + pack-thread LUT2 SiLU -> cb_gate
                cb_reserve_back(cb_gate, B * J_CHUNK);
                if constexpr (STAGE_MASK & 2) {
                    if (use2x2) {
                        for (uint32_t b = 0; b < B; b += 2) {
                            const uint32_t xbase = b * Kt;
                            for (uint32_t jj = 0; jj < J_CHUNK; jj += 2) {
                                const uint32_t j = j0 + jj;
                                tile_regs_acquire();
                                for (uint32_t k = 0; k < Kt; ++k) {
                                    matmul_block(cb_x, cb_w12, xbase + k, k * 2 * NH + j, 0, false, 2, 2, Kt);
                                }
                                tile_regs_commit();
                                const uint32_t r0i = b * J_CHUNK + jj;
                                const uint32_t r1i = (b + 1) * J_CHUNK + jj;
                                pack_silu_4(cb_gate, r0i, r0i + 1, r1i, r1i + 1);
                            }
                        }
                    } else {
                        for (uint32_t b = 0; b < B; ++b) {
                            const uint32_t xbase = b * Kt;
                            for (uint32_t jj = 0; jj < J_CHUNK; jj += 4) {
                                const uint32_t j = j0 + jj;
                                tile_regs_acquire();
                                for (uint32_t k = 0; k < Kt; ++k) {
                                    matmul_block(cb_x, cb_w12, xbase + k, k * 2 * NH + j, 0, false, 4, 1, Kt);
                                }
                                tile_regs_commit();
                                const uint32_t base = b * J_CHUNK + jj;
                                pack_silu_4(cb_gate, base, base + 1, base + 2, base + 3);
                            }
                        }
                    }
                }
                cb_push_back(cb_gate, B * J_CHUNK);

                // 2. fc2 -> cb_fc2 (STILL armed with exact same mm_block_init_short!)
                cb_reserve_back(cb_fc2, B * J_CHUNK);
                if constexpr (STAGE_MASK & 4) {
                    if (use2x2) {
                        for (uint32_t b = 0; b < B; b += 2) {
                            const uint32_t xbase = b * Kt;
                            for (uint32_t jj = 0; jj < J_CHUNK; jj += 2) {
                                const uint32_t j = j0 + jj;
                                tile_regs_acquire();
                                for (uint32_t k = 0; k < Kt; ++k) {
                                    matmul_block(cb_x, cb_w12, xbase + k, k * 2 * NH + NH + j, 0, false, 2, 2, Kt);
                                }
                                tile_regs_commit();
                                tile_regs_wait();
                                const uint32_t r0i = b * J_CHUNK + jj;
                                const uint32_t r1i = (b + 1) * J_CHUNK + jj;
                                pack_tile<true>(0, cb_fc2, r0i);
                                pack_tile<true>(1, cb_fc2, r0i + 1);
                                pack_tile<true>(2, cb_fc2, r1i);
                                pack_tile<true>(3, cb_fc2, r1i + 1);
                                tile_regs_release();
                            }
                        }
                    } else {
                        for (uint32_t b = 0; b < B; ++b) {
                            const uint32_t xbase = b * Kt;
                            for (uint32_t jj = 0; jj < J_CHUNK; jj += 4) {
                                const uint32_t j = j0 + jj;
                                tile_regs_acquire();
                                for (uint32_t k = 0; k < Kt; ++k) {
                                    matmul_block(cb_x, cb_w12, xbase + k, k * 2 * NH + NH + j, 0, false, 4, 1, Kt);
                                }
                                tile_regs_commit();
                                tile_regs_wait();
                                const uint32_t base = b * J_CHUNK + jj;
                                for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, cb_fc2, base + i);
                                tile_regs_release();
                            }
                        }
                    }
                }
                cb_push_back(cb_fc2, B * J_CHUNK);

                // 3. gate * fc2 -> cb_hid (GATE_FID = HiFi2: exact for bf16 x bf16!)
                cb_wait_front(cb_gate, B * J_CHUNK);
                cb_wait_front(cb_fc2, B * J_CHUNK);
                if constexpr (STAGE_MASK & 8) {
                    reconfig_data_format(cb_fc2, cb_gate);
                    mul_tiles_init(cb_fc2, cb_gate);
                    ln_prologue::mul_math_init<BroadcastType::NONE, GATE_FID>(cb_fc2, cb_gate);
                    for (uint32_t b = 0; b < B; ++b) {
                        for (uint32_t jj = 0; jj < J_CHUNK; jj += 4) {
                            const uint32_t idx = b * J_CHUNK + jj;
                            const uint32_t hidx = b * NH + j0 + jj;
                            tile_regs_acquire();
                            for (uint32_t i = 0; i < 4; ++i) {
                                ln_prologue::mul<BroadcastType::NONE, GATE_FID>(
                                    cb_fc2, cb_gate, idx + i, idx + i, i);
                            }
                            tile_regs_commit();
                            tile_regs_wait();
                            for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, cb_hid, hidx + i);
                            tile_regs_release();
                        }
                    }
                }
                cb_pop_front(cb_gate, B * J_CHUNK);
                cb_pop_front(cb_fc2, B * J_CHUNK);
            }
            cb_push_back(cb_hid, B * NH);
        } else {
            cb_reserve_back(cb_hid, B * NH);
            cb_push_back(cb_hid, B * NH);
        }
        cb_pop_front(cb_x, B * Kt);

        // ------------------------------------------------------------
        // fc3 + residual z (cb_xraw) -> cb_out [+ cb_zb when HM=1]
        // ------------------------------------------------------------
        cb_wait_front(cb_hid, B * NH);
        if constexpr (STAGE_MASK & 16) {
#if DO_RESID && FC3_SEP
            const bool use2x2 = (MM2X2 != 0) && ((B & 1) == 0);
            reconfig_data_format(cb_w3, cb_hid);
            pack_reconfig_data_format(cb_fc3);
            if (use2x2) {
                mm_block_init_short(cb_hid, cb_w3, false, 2, 2, NH);
                cb_reserve_back(cb_fc3, B * CT);
                for (uint32_t b = 0; b < B; b += 2) {
                    const uint32_t hbase = b * NH;
                    for (uint32_t c = 0; c < CT; c += 2) {
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < NH; ++k) {
                            matmul_block(cb_hid, cb_w3, hbase + k, k * CT + c, 0, false, 2, 2, NH);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile<true>(0, cb_fc3, b * CT + c);
                        pack_tile<true>(1, cb_fc3, b * CT + c + 1);
                        pack_tile<true>(2, cb_fc3, (b + 1) * CT + c);
                        pack_tile<true>(3, cb_fc3, (b + 1) * CT + c + 1);
                        tile_regs_release();
                    }
                }
                cb_push_back(cb_fc3, B * CT);
            } else {
                mm_block_init_short(cb_hid, cb_w3, false, CT, 1, NH);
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
            }
            cb_pop_front(cb_hid, B * NH);
            cb_wait_front(cb_fc3, B * CT);
            reconfig_data_format(cb_fc3, cb_xraw);
            pack_reconfig_data_format(cb_out);
            add_tiles_init(cb_fc3, cb_xraw);
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t base = b * CT;
                tile_regs_acquire();
                for (uint32_t c = 0; c < CT; ++c) add_tiles(cb_fc3, cb_xraw, base + c, base + c, c);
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
            // FC3_SEP=0: seed_res per row (with MM2X2 support when B is even!)
            const bool use2x2 = (MM2X2 != 0) && ((B & 1) == 0);
            reconfig_data_format_srcb(cb_hid);
            pack_reconfig_data_format(cb_out);
            if (use2x2) {
                cb_reserve_back(cb_out, B * CT);
#if HM
                cb_reserve_back(cb_zb, B * CT);
#endif
                for (uint32_t b = 0; b < B; b += 2) {
                    const uint32_t hbase = b * NH;
                    for (uint32_t c = 0; c < CT; c += 2) {
                        tile_regs_acquire();
#if DO_RESID
                        copy_tile_to_dst_init_short(cb_xraw);
                        reconfig_data_format_srca(cb_w3, cb_xraw);
                        copy_tile(cb_xraw, b * CT + c, 0);
                        copy_tile(cb_xraw, b * CT + c + 1, 1);
                        copy_tile(cb_xraw, (b + 1) * CT + c, 2);
                        copy_tile(cb_xraw, (b + 1) * CT + c + 1, 3);
                        mm_block_init_short(cb_hid, cb_w3, false, 2, 2, NH);
                        reconfig_data_format_srca(cb_xraw, cb_w3);
#else
                        if (b == 0 && c == 0) {
                            mm_block_init_short(cb_hid, cb_w3, false, 2, 2, NH);
                            reconfig_data_format(cb_w3, cb_hid);
                        }
#endif
                        for (uint32_t k = 0; k < NH; ++k) {
                            matmul_block(cb_hid, cb_w3, hbase + k, k * CT + c, 0, false, 2, 2, NH);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile<true>(0, cb_out, b * CT + c);
                        pack_tile<true>(1, cb_out, b * CT + c + 1);
                        pack_tile<true>(2, cb_out, (b + 1) * CT + c);
                        pack_tile<true>(3, cb_out, (b + 1) * CT + c + 1);
#if HM
                        pack_tile<true>(0, cb_zb, b * CT + c);
                        pack_tile<true>(1, cb_zb, b * CT + c + 1);
                        pack_tile<true>(2, cb_zb, (b + 1) * CT + c);
                        pack_tile<true>(3, cb_zb, (b + 1) * CT + c + 1);
#endif
                        tile_regs_release();
                    }
                }
                cb_push_back(cb_out, B * CT);
#if HM
                cb_push_back(cb_zb, B * CT);
#endif
            } else {
#if !DO_RESID
                mm_block_init_short(cb_hid, cb_w3, false, CT, 1, NH);
                reconfig_data_format(cb_w3, cb_hid);
#endif
                for (uint32_t b = 0; b < B; ++b) {
                    const uint32_t hbase = b * NH;
                    const uint32_t rbase = b * CT;
                    tile_regs_acquire();
#if DO_RESID
                    copy_tile_to_dst_init_short(cb_xraw);
                    reconfig_data_format_srca(cb_w3, cb_xraw);
                    for (uint32_t c = 0; c < CT; ++c) copy_tile(cb_xraw, rbase + c, c);
                    mm_block_init_short(cb_hid, cb_w3, false, CT, 1, NH);
                    reconfig_data_format_srca(cb_xraw, cb_w3);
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
            }
            cb_pop_front(cb_hid, B * NH);
#if DO_RESID
            cb_pop_front(cb_xraw, B * Kt);
#endif
#endif
        } else {
            cb_pop_front(cb_hid, B * NH);
#if DO_RESID
            cb_pop_front(cb_xraw, B * Kt);
#endif
            cb_reserve_back(cb_out, B * CT);
            cb_push_back(cb_out, B * CT);
#if HM
            cb_reserve_back(cb_zb, B * CT);
            cb_push_back(cb_zb, B * CT);
#endif
        }

        // ============================================================
        // STAGE C (HM == 1): Fused APB._pair_bias epilogue on cb_zb!
        // ============================================================
#if HM
        if constexpr (STAGE_MASK & 32) {
#if PB_FOLD
            // Weight-folded 1-pass APB._pair_bias (ZERO LN_pb stages!):
            //   1. P = z' @ W_pb_c -> fp32 cb_pbtmp (1 acquire!)
            //   2. m1 = mean(z') -> fp32 cb_mean (1 acquire!)
            //   3. z'^2 = z' * z' -> fp32 cb_tmp -> m2 = mean(z'^2) -> fp32 cb_var
            //   4. rstd = rsqrt(max(m2 - m1^2, 0) + eps) -> fp32 cb_rstd
            //   5. pb = P * rstd + b_pb -> bf16 cb_x (1 acquire!)
            //   6. transpose(cb_x) -> bf16 cb_pbout (1 acquire!)
            cb_wait_front(cb_zb, B * Kt);
            // 1. P = z' @ W_pb_c -> fp32 cb_pbtmp
            reconfig_data_format(cb_wpb, cb_zb);
            pack_reconfig_data_format(cb_pbtmp);
            mm_block_init_short(cb_zb, cb_wpb, false, 1, B, Kt);
            cb_reserve_back(cb_pbtmp, B);
            tile_regs_acquire();
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_block(cb_zb, cb_wpb, k, k, 0, false, 1, B, Kt);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) pack_tile<true>(b, cb_pbtmp, b);
            tile_regs_release();
            cb_push_back(cb_pbtmp, B);

            // 2. m1 = mean(z')
            row_mean_batch(cb_zb, cb_mean, B, false);

            // 3. z'^2 -> cb_tmp -> m2 = mean(z'^2)
            stage_batch<B_MUL>(cb_zb, cb_zb, cb_tmp, B);
            cb_pop_front(cb_zb, B * Kt);
            row_mean_batch(cb_tmp, cb_var, B, true);

            // 4. m1^2 -> cb_tmp (B tiles), then rstd = rsqrt(relu(m2 - m1^2) + eps) -> cb_rstd
            cb_wait_front(cb_mean, B);
            reconfig_data_format(cb_mean, cb_mean);
            pack_reconfig_data_format(cb_tmp);
            mul_tiles_init(cb_mean, cb_mean);
            ln_prologue::mul_math_init<BroadcastType::NONE, LN_QFID>(cb_mean, cb_mean);
            cb_reserve_back(cb_tmp, B);
            tile_regs_acquire();
            for (uint32_t b = 0; b < B; ++b) {
                ln_prologue::mul<BroadcastType::NONE, LN_QFID>(cb_mean, cb_mean, b, b, b);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) pack_tile(b, cb_tmp);
            tile_regs_release();
            cb_push_back(cb_tmp, B);
            cb_pop_front(cb_mean, B);

            cb_wait_front(cb_var, B);
            cb_wait_front(cb_tmp, B);
            reconfig_data_format(cb_var, cb_tmp);
            pack_reconfig_data_format(cb_rstd);
            sub_tiles_init(cb_var, cb_tmp);
            cb_reserve_back(cb_rstd, B);
            tile_regs_acquire();
            for (uint32_t b = 0; b < B; ++b) sub_tiles(cb_var, cb_tmp, b, b, b);
            relu_tile_init();
            for (uint32_t b = 0; b < B; ++b) relu_tile(b);
            binop_with_scalar_tile_init();
            for (uint32_t b = 0; b < B; ++b) add_unary_tile(b, EPS_BITS);
            rsqrt_tile_init();
            for (uint32_t b = 0; b < B; ++b) rsqrt_tile(b);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) pack_tile(b, cb_rstd);
            tile_regs_release();
            cb_push_back(cb_rstd, B);
            cb_pop_front(cb_var, B);
            cb_pop_front(cb_tmp, B);

            // 5. pb = P * rstd + b_pb -> bf16 cb_x (1 DST acquire for all B rows!)
            cb_wait_front(cb_pbtmp, B);
            cb_wait_front(cb_rstd, B);
            reconfig_data_format(cb_pbtmp, cb_rstd);
            pack_reconfig_data_format(cb_x);
            mul_bcast_cols_init_short(cb_pbtmp, cb_rstd);
            ln_prologue::mul_math_init<BroadcastType::COL, MathFidelity::HiFi4>(cb_pbtmp, cb_rstd);
            cb_reserve_back(cb_x, B);
            tile_regs_acquire();
            for (uint32_t b = 0; b < B; ++b) {
                ln_prologue::mul<BroadcastType::COL, MathFidelity::HiFi4>(cb_pbtmp, cb_rstd, b, b, b);
            }
            reconfig_data_format_srca(cb_pbtmp, cb_bpb);
            UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                false, false, cb_bpb)));
            MATH((llk_math_eltwise_binary_init<ELWADD, BroadcastType::NONE, MathFidelity::HiFi4,
                                               EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false)));
            for (uint32_t b = 0; b < B; ++b) {
                UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_bpb, 0)));
                MATH((llk_math_eltwise_binary<ELWADD, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
                                              EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_bpb, cb_bpb, b, true)));
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) pack_tile<true>(b, cb_x, b);
            tile_regs_release();
            cb_push_back(cb_x, B);
            cb_pop_front(cb_pbtmp, B);
            cb_pop_front(cb_rstd, B);

            // 6. transpose(cb_x) -> cb_pbout
            cb_wait_front(cb_x, B);
            cb_reserve_back(cb_pbout, B);
            reconfig_data_format_srca(cb_bpb, cb_x);
            transpose_wh_init_short(cb_x);
            pack_reconfig_data_format(cb_pbout);
            tile_regs_acquire();
            for (uint32_t b = 0; b < B; ++b) transpose_wh_tile(cb_x, b, b);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) pack_tile<true>(b, cb_pbout, b);
            tile_regs_release();
            cb_pop_front(cb_x, B);
            cb_push_back(cb_pbout, B);
#else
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
        } else {
            cb_wait_front(cb_zb, B * Kt);
            cb_pop_front(cb_zb, B * Kt);
            cb_reserve_back(cb_pbout, B);
            cb_push_back(cb_pbout, B);
        }
#endif
    }
}
