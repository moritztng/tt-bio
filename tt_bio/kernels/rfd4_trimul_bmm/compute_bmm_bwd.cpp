// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused single-pass TriMul backward BMM compute (tt_bio/rfd4/trimul_bmm_fused.py).
// Computes BOTH dA[c] and dB[c] from L1-resident dC[c] (read once from DRAM):
//   INCOMING=0 (tri_out, fwd C = A @ B^T):
//     1. dA = dC @ B        -> cb_out1 (c_17, NOC1)
//     2. dC_t = transpose(dC) in L1 (once per channel, 4 tiles/DEST)
//     3. dB = dC_t @ A      -> rows 0..DB_TOP_ROWS-1 to cb_out0 (c_16, NOC0), rest to cb_out1 (c_17, NOC1)
//   INCOMING=1 (tri_in, fwd C = A^T @ B):
//     1. dA = B @ dC^T      -> cb_out1 (c_17, NOC1; hardware TB=1, ZERO transpose_wh)
//     2. dB = A @ dC        -> rows 0..DB_TOP_ROWS-1 to cb_out0 (c_16, NOC0), rest to cb_out1 (c_17, NOC1)
// Elides data-format reconfigs when CB formats match (pure BF16 HiFi4 fast path).
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_api.h"

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr bool INCOMING = get_compile_time_arg_val(1);
    constexpr uint32_t SBH = get_compile_time_arg_val(2);
    constexpr uint32_t SBW = get_compile_time_arg_val(3);
    constexpr uint32_t DB_TOP_ROWS = get_compile_time_arg_val(4);
    constexpr bool RECONFIG_DC_AB = get_compile_time_arg_val(5);
    constexpr bool RECONFIG_DC_T = get_compile_time_arg_val(6);
    constexpr bool RECONFIG_OUT = get_compile_time_arg_val(7);

    const uint32_t num_ch = get_arg_val<uint32_t>(1);
    if (num_ch == 0) {
        return;
    }

    constexpr uint32_t cb_dc = 0;
    constexpr uint32_t cb_b = 1;
    constexpr uint32_t cb_dc_t = 2;  // BF16 L1 staging for dC^T (tri_out only)
    constexpr uint32_t cb_a = 3;
    constexpr uint32_t cb_out0 = 16;   // NOC0 dB top rows
    constexpr uint32_t cb_out_da = 17; // NOC1 dA
    constexpr uint32_t cb_out_db1 = 18; // NOC1 dB bottom rows
    constexpr uint32_t CH_TILES = NT * NT;
    constexpr uint32_t SUB_TILES = SBH * SBW;

    if constexpr (!INCOMING) {
        // tri_out: dA = dC @ B, dB = dC^T @ A
        mm_block_init(cb_dc, cb_b, cb_out_da, false, SBW, SBH, NT);
        for (uint32_t ch = 0; ch < num_ch; ++ch) {
            cb_wait_front(cb_dc, CH_TILES);
            cb_wait_front(cb_b, CH_TILES);

            // 1. dA = dC @ B -> cb_out_da
            if (ch > 0) {
                if constexpr (RECONFIG_DC_T) {
                    reconfig_data_format(cb_b, cb_dc);
                }
                mm_block_init_short(cb_dc, cb_b, false, SBW, SBH, NT);
                if constexpr (RECONFIG_OUT) {
                    PACK((pack_reconfig_data_format(cb_out_da)));
                }
            }
            for (uint32_t m = 0; m < NT; m += SBH) {
                const uint32_t m_nt = m * NT;
                for (uint32_t n = 0; n < NT; n += SBW) {
                    tile_regs_acquire();
                    uint32_t i0 = m_nt;
                    uint32_t i1 = n;
                    for (uint32_t k = 0; k < NT; ++k) {
                        matmul_block(cb_dc, cb_b, i0, i1, 0, false, SBW, SBH, NT);
                        i0 += 1;
                        i1 += NT;
                    }
                    tile_regs_commit();
                    cb_reserve_back(cb_out_da, SUB_TILES);
                    tile_regs_wait();
                    for (uint32_t j = 0; j < SUB_TILES; ++j) {
                        pack_tile(j, cb_out_da);
                    }
                    tile_regs_release();
                    cb_push_back(cb_out_da, SUB_TILES);
                }
            }
            cb_pop_front(cb_b, CH_TILES);

            // 2. One-shot L1 transpose: cb_dc_t[i, j] = (dC[j, i])^T
            if constexpr (RECONFIG_DC_AB) {
                reconfig_data_format_srca(cb_b, cb_dc);
            }
            transpose_wh_init_short(cb_dc);
            if constexpr (RECONFIG_OUT) {
                PACK((pack_reconfig_data_format(cb_dc_t)));
            }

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
            cb_pop_front(cb_dc, CH_TILES);
            cb_push_back(cb_dc_t, CH_TILES);

            // 3. dB = dC^T @ A -> top rows cb_out0, bottom rows cb_out_db1
            if constexpr (RECONFIG_DC_AB || RECONFIG_DC_T) {
                reconfig_data_format(cb_a, cb_dc_t);
            }
            mm_block_init_short(cb_dc_t, cb_a, false, SBW, SBH, NT);
            if constexpr (RECONFIG_OUT) {
                PACK((pack_reconfig_data_format(cb_out_da)));
            }

            cb_wait_front(cb_dc_t, CH_TILES);
            cb_wait_front(cb_a, CH_TILES);
            if constexpr (DB_TOP_ROWS > 0) {
                for (uint32_t m = 0; m < DB_TOP_ROWS; m += SBH) {
                    const uint32_t m_nt = m * NT;
                    for (uint32_t n = 0; n < NT; n += SBW) {
                        tile_regs_acquire();
                        uint32_t i0 = m_nt;
                        uint32_t i1 = n;
                        for (uint32_t k = 0; k < NT; ++k) {
                            matmul_block(cb_dc_t, cb_a, i0, i1, 0, false, SBW, SBH, NT);
                            i0 += 1;
                            i1 += NT;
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
            for (uint32_t m = DB_TOP_ROWS; m < NT; m += SBH) {
                const uint32_t m_nt = m * NT;
                for (uint32_t n = 0; n < NT; n += SBW) {
                    tile_regs_acquire();
                    uint32_t i0 = m_nt;
                    uint32_t i1 = n;
                    for (uint32_t k = 0; k < NT; ++k) {
                        matmul_block(cb_dc_t, cb_a, i0, i1, 0, false, SBW, SBH, NT);
                        i0 += 1;
                        i1 += NT;
                    }
                    tile_regs_commit();
                    cb_reserve_back(cb_out_db1, SUB_TILES);
                    tile_regs_wait();
                    for (uint32_t j = 0; j < SUB_TILES; ++j) {
                        pack_tile(j, cb_out_db1);
                    }
                    tile_regs_release();
                    cb_push_back(cb_out_db1, SUB_TILES);
                }
            }
            cb_pop_front(cb_dc_t, CH_TILES);
            cb_pop_front(cb_a, CH_TILES);
        }
    } else {
        // tri_in: dA = B @ dC^T (hardware TB=1, SBH_A x 1), dB = A @ dC (SBH x SBW)
        constexpr uint32_t SBH_A = (NT % 4 == 0) ? 4 : ((NT % 2 == 0) ? 2 : 1);
        mm_block_init(cb_b, cb_dc, cb_out_da, true, 1, SBH_A, NT);

        for (uint32_t ch = 0; ch < num_ch; ++ch) {
            cb_wait_front(cb_dc, CH_TILES);
            cb_wait_front(cb_b, CH_TILES);

            // 1. dA = B @ dC^T -> cb_out_da
            if (ch > 0) {
                mm_block_init_short(cb_b, cb_dc, true, 1, SBH_A, NT);
            }
            for (uint32_t m = 0; m < NT; m += SBH_A) {
                const uint32_t m_nt = m * NT;
                for (uint32_t n = 0; n < NT; ++n) {
                    tile_regs_acquire();
                    uint32_t i0 = m_nt;
                    uint32_t i1 = n * NT;
                    for (uint32_t k = 0; k < NT; ++k) {
                        matmul_block(cb_b, cb_dc, i0, i1, 0, true, 1, SBH_A, NT);
                        i0 += 1;
                        i1 += 1;
                    }
                    tile_regs_commit();
                    cb_reserve_back(cb_out_da, SBH_A);
                    tile_regs_wait();
                    for (uint32_t r = 0; r < SBH_A; ++r) {
                        pack_tile(r, cb_out_da);
                    }
                    tile_regs_release();
                    cb_push_back(cb_out_da, SBH_A);
                }
            }
            cb_pop_front(cb_b, CH_TILES);

            // 2. dB = A @ dC -> top rows cb_out0, bottom rows cb_out_db1
            mm_block_init_short(cb_a, cb_dc, false, SBW, SBH, NT);
            cb_wait_front(cb_a, CH_TILES);
            if constexpr (DB_TOP_ROWS > 0) {
                for (uint32_t m = 0; m < DB_TOP_ROWS; m += SBH) {
                    const uint32_t m_nt = m * NT;
                    for (uint32_t n = 0; n < NT; n += SBW) {
                        tile_regs_acquire();
                        uint32_t i0 = m_nt;
                        uint32_t i1 = n;
                        for (uint32_t k = 0; k < NT; ++k) {
                            matmul_block(cb_a, cb_dc, i0, i1, 0, false, SBW, SBH, NT);
                            i0 += 1;
                            i1 += NT;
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
            for (uint32_t m = DB_TOP_ROWS; m < NT; m += SBH) {
                const uint32_t m_nt = m * NT;
                for (uint32_t n = 0; n < NT; n += SBW) {
                    tile_regs_acquire();
                    uint32_t i0 = m_nt;
                    uint32_t i1 = n;
                    for (uint32_t k = 0; k < NT; ++k) {
                        matmul_block(cb_a, cb_dc, i0, i1, 0, false, SBW, SBH, NT);
                        i0 += 1;
                        i1 += NT;
                    }
                    tile_regs_commit();
                    cb_reserve_back(cb_out_db1, SUB_TILES);
                    tile_regs_wait();
                    for (uint32_t j = 0; j < SUB_TILES; ++j) {
                        pack_tile(j, cb_out_db1);
                    }
                    tile_regs_release();
                    cb_push_back(cb_out_db1, SUB_TILES);
                }
            }
            cb_pop_front(cb_dc, CH_TILES);
            cb_pop_front(cb_a, CH_TILES);
        }
    }
}
