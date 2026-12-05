// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul forward BMM compute (tt_bio/rfd4/trimul_bmm_fused.py).
// Computes C[c] = opA(A[c]) @ opB(B[c]) per channel in fp32 DEST using SBH x SBW output subblocking
// (default 2x2 = 4 fp32 tiles/DEST pass, reducing unpacker traffic by 20% vs 1x4).
// Uses contiguous in-order pack_tile per subblock (zero out-of-order pack stalls, 4-tile write pipelining).
// Supports bfloat16 and bfloat8_b inputs and outputs.
// When TA=true, transposes all MT*KT tiles of A[c] once per channel (1 init switch/channel instead of MT).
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

    const uint32_t num_ch = get_arg_val<uint32_t>(1);
    if (num_ch == 0) {
        return;
    }

    constexpr uint32_t cb_a = 0;
    constexpr uint32_t cb_b = 1;
    constexpr uint32_t cb_a_raw = 2;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t A_TILES = MT * KT;
    constexpr uint32_t B_TILES = KT * NT;
    constexpr uint32_t SUB_TILES = SBH * SBW;

    mm_block_init(cb_a, cb_b, cb_out, TB, SBW, SBH, KT);

    for (uint32_t ch = 0; ch < num_ch; ++ch) {
        if constexpr (TA) {
            // Single-shot channel-level transpose of A_raw -> A (bf16 lossless staging)
            reconfig_data_format_srca(cb_b, cb_a_raw);
            transpose_wh_init_short(cb_a_raw);
            PACK((pack_reconfig_data_format(cb_a)));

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

            reconfig_data_format_srca(cb_a_raw, cb_b);
            mm_block_init_short(cb_a, cb_b, TB, SBW, SBH, KT);
            PACK((pack_reconfig_data_format(cb_out)));
        }

        cb_wait_front(cb_b, B_TILES);
        cb_wait_front(cb_a, A_TILES);

        for (uint32_t m = 0; m < MT; m += SBH) {
            const uint32_t m_kt = m * KT;
            for (uint32_t n = 0; n < NT; n += SBW) {
                cb_reserve_back(cb_out, SUB_TILES);
                tile_regs_acquire();
                uint32_t in0_idx = m_kt;
                uint32_t in1_idx = n;
                for (uint32_t k = 0; k < KT; ++k) {
                    matmul_block(cb_a, cb_b, in0_idx, in1_idx, 0, TB, SBW, SBH, KT);
                    in0_idx += 1;
                    in1_idx += NT;
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < SUB_TILES; ++j) {
                    pack_tile(j, cb_out);
                }
                tile_regs_release();
                cb_push_back(cb_out, SUB_TILES);
            }
        }

        cb_pop_front(cb_a, A_TILES);
        cb_pop_front(cb_b, B_TILES);
    }
}
