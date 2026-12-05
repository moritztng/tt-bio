// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul forward BMM compute (tt_bio/rfd4/trimul_bmm_fused.py).
// Computes C[c] = opA(A[c]) @ opB(B[c]) per channel in fp32 DEST using SBH x SBW subblocking.
// Splits output rows across cb_out0 (c_16, rows 0..MT_TOP-1 -> NOC0) and cb_out1 (c_17,
// rows MT_TOP..MT-1 -> NOC1) for exact 50/50 Dual-NOC DRAM bandwidth balance.
// Elides data-format reconfigs when CB formats match (pure BF16 HiFi4 fast path).
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_api.h"

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr bool TA = get_compile_time_arg_val(3);
    constexpr bool TB = get_compile_time_arg_val(4);
    constexpr uint32_t SBH = get_compile_time_arg_val(5);
    constexpr uint32_t SBW = get_compile_time_arg_val(6);
    constexpr uint32_t MT_TOP = get_compile_time_arg_val(7);
    constexpr bool RECONFIG_A = get_compile_time_arg_val(8);
    constexpr bool RECONFIG_OUT = get_compile_time_arg_val(9);

    const uint32_t num_ch = get_arg_val<uint32_t>(1);
    if (num_ch == 0) {
        return;
    }

    constexpr uint32_t cb_a = 0;
    constexpr uint32_t cb_b = 1;
    constexpr uint32_t cb_a_raw = 2;
    constexpr uint32_t cb_out0 = 16;
    constexpr uint32_t cb_out1 = 17;
    constexpr uint32_t A_TILES = MT * KT;
    constexpr uint32_t B_TILES = KT * NT;
    constexpr uint32_t SUB_TILES = SBH * SBW;

    mm_block_init(cb_a, cb_b, cb_out1, TB, SBW, SBH, KT);

    for (uint32_t ch = 0; ch < num_ch; ++ch) {
        if constexpr (TA) {
            // Single-shot channel-level transpose of A_raw -> A (bf16 lossless staging).
            // Waits on cb_a_raw before cb_b so transpose overlaps with B arrival on NOC1.
            if constexpr (RECONFIG_A) {
                reconfig_data_format_srca(cb_b, cb_a_raw);
            }
            transpose_wh_init_short(cb_a_raw);
            if constexpr (RECONFIG_OUT) {
                PACK((pack_reconfig_data_format(cb_a)));
            }

            cb_wait_front(cb_a_raw, A_TILES);
            cb_reserve_back(cb_a, A_TILES);
            for (uint32_t t = 0; t < A_TILES; t += 4) {
                const uint32_t nb = (A_TILES - t < 4) ? (A_TILES - t) : 4;
                tile_regs_acquire();
                for (uint32_t j = 0; j < nb; ++j) {
                    transpose_wh_tile(cb_a_raw, t + j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < nb; ++j) {
                    pack_tile(j, cb_a);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_a_raw, A_TILES);
            cb_push_back(cb_a, A_TILES);

            if constexpr (RECONFIG_A) {
                reconfig_data_format_srca(cb_a_raw, cb_b);
            }
            mm_block_init_short(cb_a, cb_b, TB, SBW, SBH, KT);
            if constexpr (RECONFIG_OUT) {
                PACK((pack_reconfig_data_format(cb_out1)));
            }
        }

        cb_wait_front(cb_a, A_TILES);
        cb_wait_front(cb_b, B_TILES);

        if constexpr (MT_TOP > 0) {
            for (uint32_t m = 0; m < MT_TOP; m += SBH) {
                const uint32_t m_kt = m * KT;
                for (uint32_t n = 0; n < NT; n += SBW) {
                    tile_regs_acquire();
                    uint32_t in0_idx = m_kt;
                    uint32_t in1_idx = n;
                    for (uint32_t k = 0; k < KT; ++k) {
                        matmul_block(cb_a, cb_b, in0_idx, in1_idx, 0, TB, SBW, SBH, KT);
                        in0_idx += 1;
                        in1_idx += NT;
                    }
                    tile_regs_commit();
                    cb_reserve_back(cb_out0, SUB_TILES);
                    tile_regs_wait();
                    for (uint32_t j = 0; j < SUB_TILES; ++j) {
                        pack_tile(j, cb_out0);
                    }
                    tile_regs_release();
                    cb_push_back(cb_out0, SUB_TILES);
                }
            }
        }

        for (uint32_t m = MT_TOP; m < MT; m += SBH) {
            const uint32_t m_kt = m * KT;
            for (uint32_t n = 0; n < NT; n += SBW) {
                tile_regs_acquire();
                uint32_t in0_idx = m_kt;
                uint32_t in1_idx = n;
                for (uint32_t k = 0; k < KT; ++k) {
                    matmul_block(cb_a, cb_b, in0_idx, in1_idx, 0, TB, SBW, SBH, KT);
                    in0_idx += 1;
                    in1_idx += NT;
                }
                tile_regs_commit();
                cb_reserve_back(cb_out1, SUB_TILES);
                tile_regs_wait();
                for (uint32_t j = 0; j < SUB_TILES; ++j) {
                    pack_tile(j, cb_out1);
                }
                tile_regs_release();
                cb_push_back(cb_out1, SUB_TILES);
            }
        }

        cb_pop_front(cb_a, A_TILES);
        cb_pop_front(cb_b, B_TILES);
    }
}
