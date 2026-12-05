// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused single-pass TriMul backward BMM compute (tt_bio/rfd4/trimul_bmm_fused.py).
// Computes BOTH dA[c] and dB[c] from L1-resident dC[c] (read once from DRAM):
//   INCOMING=0 (tri_out, fwd C = A @ B^T):
//     1. dA = dC @ B        (2x2 subblock, contiguous in-order pack_tile)
//     2. dC_t = transpose(dC) in L1 (once per channel, 4 tiles/DEST)
//     3. dB = dC_t @ A      (2x2 subblock, contiguous in-order pack_tile)
//   INCOMING=1 (tri_in, fwd C = A^T @ B):
//     1. dA = B @ dC^T      (4x1 subblock, hardware unpacker TB=1 on dC, ZERO transpose_wh!)
//     2. dB = A @ dC        (2x2 subblock, contiguous in-order pack_tile)
// Outputs dA[c] then dB[c] sequentially into shared cb_out (c_16) in 4-tile contiguous subblocks.
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_api.h"

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);       // square N/32 (MT=KT=NT)
    constexpr bool INCOMING = get_compile_time_arg_val(1);     // 0=tri_out, 1=tri_in
    constexpr uint32_t SBH = get_compile_time_arg_val(2);      // 2
    constexpr uint32_t SBW = get_compile_time_arg_val(3);      // 2

    const uint32_t num_ch = get_arg_val<uint32_t>(1);
    if (num_ch == 0) {
        return;
    }

    constexpr uint32_t cb_dc = 0;
    constexpr uint32_t cb_ab = 1;
    constexpr uint32_t cb_dc_t = 2;  // BF16 L1 staging for dC^T (tri_out only)
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t CH_TILES = NT * NT;
    constexpr uint32_t SUB_TILES = SBH * SBW;

    if constexpr (!INCOMING) {
        // tri_out: dA = dC @ B, dB = dC^T @ A
        mm_block_init(cb_dc, cb_ab, cb_out, false, SBW, SBH, NT);
        for (uint32_t ch = 0; ch < num_ch; ++ch) {
            cb_wait_front(cb_dc, CH_TILES);
            cb_wait_front(cb_ab, CH_TILES);  // B[c]

            // 1. dA = dC @ B
            if (ch > 0) {
                reconfig_data_format(cb_ab, cb_dc);
                mm_block_init_short(cb_dc, cb_ab, false, SBW, SBH, NT);
                PACK((pack_reconfig_data_format(cb_out)));
            }
            for (uint32_t m = 0; m < NT; m += SBH) {
                const uint32_t m_nt = m * NT;
                for (uint32_t n = 0; n < NT; n += SBW) {
                    cb_reserve_back(cb_out, SUB_TILES);
                    tile_regs_acquire();
                    uint32_t i0 = m_nt;
                    uint32_t i1 = n;
                    for (uint32_t k = 0; k < NT; ++k) {
                        matmul_block(cb_dc, cb_ab, i0, i1, 0, false, SBW, SBH, NT);
                        i0 += 1;
                        i1 += NT;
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
            cb_pop_front(cb_ab, CH_TILES);  // free B[c]

            // 2. One-shot L1 transpose: cb_dc_t[i, j] = (dC[j, i])^T
            reconfig_data_format_srca(cb_ab, cb_dc);
            transpose_wh_init_short(cb_dc);
            PACK((pack_reconfig_data_format(cb_dc_t)));

            cb_reserve_back(cb_dc_t, CH_TILES);
            for (uint32_t i = 0; i < NT; ++i) {
                for (uint32_t j = 0; j < NT; j += 4) {
                    const uint32_t nb = (NT - j < 4) ? (NT - j) : 4;
                    tile_regs_acquire();
                    for (uint32_t t = 0; t < nb; ++t) {
                        transpose_wh_tile(cb_dc, (j + t) * NT + i, t);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t t = 0; t < nb; ++t) {
                        pack_tile(t, cb_dc_t);
                    }
                    tile_regs_release();
                }
            }
            cb_pop_front(cb_dc, CH_TILES);  // free dC[c]
            cb_push_back(cb_dc_t, CH_TILES);

            // 3. dB = dC^T @ A
            reconfig_data_format(cb_ab, cb_dc_t);
            mm_block_init_short(cb_dc_t, cb_ab, false, SBW, SBH, NT);
            PACK((pack_reconfig_data_format(cb_out)));

            cb_wait_front(cb_dc_t, CH_TILES);
            cb_wait_front(cb_ab, CH_TILES);  // A[c]
            for (uint32_t m = 0; m < NT; m += SBH) {
                const uint32_t m_nt = m * NT;
                for (uint32_t n = 0; n < NT; n += SBW) {
                    cb_reserve_back(cb_out, SUB_TILES);
                    tile_regs_acquire();
                    uint32_t i0 = m_nt;
                    uint32_t i1 = n;
                    for (uint32_t k = 0; k < NT; ++k) {
                        matmul_block(cb_dc_t, cb_ab, i0, i1, 0, false, SBW, SBH, NT);
                        i0 += 1;
                        i1 += NT;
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
            cb_pop_front(cb_dc_t, CH_TILES);
            cb_pop_front(cb_ab, CH_TILES);  // free A[c]
        }
    } else {
        // tri_in: dA = B @ dC^T (hardware TB=1 with SBH_A x 1), dB = A @ dC (SBH x SBW)
        // ZERO transpose_wh calls!
        constexpr uint32_t SBH_A = (NT % 4 == 0) ? 4 : ((NT % 2 == 0) ? 2 : 1);
        mm_block_init(cb_ab, cb_dc, cb_out, true, 1, SBH_A, NT);

        for (uint32_t ch = 0; ch < num_ch; ++ch) {
            cb_wait_front(cb_dc, CH_TILES);
            cb_wait_front(cb_ab, CH_TILES);  // B[c]

            // 1. dA = B @ dC^T: tile (m+r, n) = sum_k B[m+r, k] @ (dC[n, k])^T
            if (ch > 0) {
                mm_block_init_short(cb_ab, cb_dc, true, 1, SBH_A, NT);
            }
            for (uint32_t m = 0; m < NT; m += SBH_A) {
                const uint32_t m_nt = m * NT;
                for (uint32_t n = 0; n < NT; ++n) {
                    cb_reserve_back(cb_out, SBH_A);
                    tile_regs_acquire();
                    uint32_t i0 = m_nt;
                    uint32_t i1 = n * NT;
                    for (uint32_t k = 0; k < NT; ++k) {
                        matmul_block(cb_ab, cb_dc, i0, i1, 0, true, 1, SBH_A, NT);
                        i0 += 1;
                        i1 += 1;
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t r = 0; r < SBH_A; ++r) {
                        pack_tile(r, cb_out);
                    }
                    tile_regs_release();
                    cb_push_back(cb_out, SBH_A);
                }
            }
            cb_pop_front(cb_ab, CH_TILES);  // free B[c]

            // 2. dB = A @ dC: tile (m+r, n+c) = sum_k A[m+r, k] @ dC[k, n+c]
            mm_block_init_short(cb_ab, cb_dc, false, SBW, SBH, NT);
            cb_wait_front(cb_ab, CH_TILES);  // A[c]
            for (uint32_t m = 0; m < NT; m += SBH) {
                const uint32_t m_nt = m * NT;
                for (uint32_t n = 0; n < NT; n += SBW) {
                    cb_reserve_back(cb_out, SUB_TILES);
                    tile_regs_acquire();
                    uint32_t i0 = m_nt;
                    uint32_t i1 = n;
                    for (uint32_t k = 0; k < NT; ++k) {
                        matmul_block(cb_ab, cb_dc, i0, i1, 0, false, SBW, SBH, NT);
                        i0 += 1;
                        i1 += NT;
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
            cb_pop_front(cb_dc, CH_TILES);  // free dC[c]
            cb_pop_front(cb_ab, CH_TILES);  // free A[c]
        }
    }
}
