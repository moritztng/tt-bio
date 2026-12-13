// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Blackhole 12x10 2D-multicast K-streamed seq_dw compute (TRISC, fp32 DEST + packer_l1_acc).
// For each K chunk c = 0 .. KT/KB - 1:
//   1. Transposes arriving X chunk (bf16 or bfp8_b) in cb_x_raw -> lossless bf16 cb_xt (pm * KB tiles).
//   2. Accumulates X_chunk^T @ G_chunk into fp32 cb_out (pm * pn tiles) via hardware packer_l1_acc
//      (zero fp32 unpack/reload; overlapped with DRAM read + mcast of chunk c+1!).
//   3. When HAS_DB == 1 on db-owner cores, accumulates exact fp32 db += sum(G_chunk) into cb_db (pn tiles).
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_api.h"

static_assert(DST_ACCUM_MODE == 1, "rfd4_seq_mm seq_dw requires fp32_dest_acc_en");

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KB = get_compile_time_arg_val(1);
    constexpr uint32_t X_SLOT_TILES = get_compile_time_arg_val(2);  // pm_max * KB
    constexpr uint32_t G_SLOT_TILES = get_compile_time_arg_val(3);  // pn_max * KB
    constexpr uint32_t OUT_SLOT_TILES = get_compile_time_arg_val(4); // pm_max * pn_max
    constexpr uint32_t DB_SLOT_TILES = get_compile_time_arg_val(5);  // pn_max
    constexpr uint32_t HAS_DB = get_compile_time_arg_val(6);
    constexpr uint32_t SAME_DT = get_compile_time_arg_val(7);
    constexpr uint32_t N_CHUNKS = KT / KB;

    const uint32_t pm = get_arg_val<uint32_t>(0);
    const uint32_t pn = get_arg_val<uint32_t>(1);
    const uint32_t is_db_owner = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_x_raw = 0;
    constexpr uint32_t cb_g = 1;
    constexpr uint32_t cb_xt = 2;
    constexpr uint32_t cb_ones = 3;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t cb_db = 17;

    const uint32_t x_chunk = pm * KB;

    mm_block_init(cb_xt, cb_g, cb_out, false, 1, 1, KB);

    // Reserve/push full CB slot sizes so non-max cores (pm < pm_max or pn < pn_max)
    // always reset read/write pointers to tile 0 across K chunks and trace replays.
    cb_reserve_back(cb_out, OUT_SLOT_TILES);
    if constexpr (HAS_DB != 0) {
        if (is_db_owner) {
            cb_reserve_back(cb_db, DB_SLOT_TILES);
            cb_wait_front(cb_ones, 1);
        }
    }

    for (uint32_t c = 0; c < N_CHUNKS; ++c) {
        // 1. Transpose arriving X chunk (bf16 or bfp8_b) -> lossless bf16 cb_xt.
        if constexpr (N_CHUNKS > 1) {
            pack_reconfig_l1_acc(0);
        }
        if constexpr (SAME_DT == 0) {
            reconfig_data_format_srca(cb_g, cb_x_raw);
        }
        transpose_wh_init_short(cb_x_raw);
        PACK((pack_reconfig_data_format(cb_xt)));

        cb_wait_front(cb_x_raw, X_SLOT_TILES);
        cb_reserve_back(cb_xt, X_SLOT_TILES);
        for (uint32_t t = 0; t < x_chunk; t += 4) {
            const uint32_t nb = (x_chunk - t < 4) ? (x_chunk - t) : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < nb; ++j) {
                transpose_wh_tile(cb_x_raw, t + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < nb; ++j) {
                pack_tile<true>(j, cb_xt, t + j);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_x_raw, X_SLOT_TILES);
        cb_push_back(cb_xt, X_SLOT_TILES);

        // 2. Accumulate X_chunk^T @ G_chunk directly into fp32 cb_out via hardware packer_l1_acc.
        if constexpr (SAME_DT == 0) {
            reconfig_data_format_srca(cb_x_raw, cb_g);
        }
        PACK((pack_reconfig_data_format(cb_out)));
        if constexpr (N_CHUNKS > 1) {
            pack_reconfig_l1_acc(c > 0);
        }

        cb_wait_front(cb_xt, X_SLOT_TILES);
        cb_wait_front(cb_g, G_SLOT_TILES);

        uint32_t cur_sbh = 0;
        uint32_t cur_sbw = 0;
        uint32_t m = 0;
        while (m < pm) {
            const uint32_t sbh = (pm - m >= 2) ? 2 : 1;
            const uint32_t max_sbw = (sbh == 2) ? 2 : 4;
            uint32_t n = 0;
            while (n < pn) {
                const uint32_t rem_n = pn - n;
                const uint32_t sbw = (rem_n >= max_sbw) ? max_sbw : rem_n;
                if (sbh != cur_sbh || sbw != cur_sbw) {
                    mm_block_init_short(cb_xt, cb_g, false, sbw, sbh, KB);
                    cur_sbh = sbh;
                    cur_sbw = sbw;
                }
                tile_regs_acquire();
                uint32_t in0_idx = m * KB;
                uint32_t in1_idx = n;
                for (uint32_t kk = 0; kk < KB; ++kk) {
                    matmul_block(cb_xt, cb_g, in0_idx, in1_idx, 0, false, sbw, sbh, KB);
                    in0_idx += 1;
                    in1_idx += pn;
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t r = 0; r < sbh; ++r) {
                    const uint32_t row_base = (m + r) * pn + n;
                    for (uint32_t col = 0; col < sbw; ++col) {
                        pack_tile<true>(r * sbw + col, cb_out, row_base + col);
                    }
                }
                tile_regs_release();
                n += sbw;
            }
            m += sbh;
        }

        // 3. Optional fused exact fp32 db += sum(G_chunk) while G_chunk is hot in L1.
        if constexpr (HAS_DB != 0) {
            if (is_db_owner) {
                uint32_t db_cur_w = 0;
                uint32_t n = 0;
                while (n < pn) {
                    const uint32_t rem = pn - n;
                    const uint32_t w = (rem >= 4) ? 4 : rem;
                    if (w != db_cur_w) {
                        mm_block_init_short(cb_ones, cb_g, false, w, 1, 1);
                        db_cur_w = w;
                    }
                    tile_regs_acquire();
                    uint32_t in1_idx = n;
                    for (uint32_t kk = 0; kk < KB; ++kk) {
                        matmul_block(cb_ones, cb_g, 0, in1_idx, 0, false, w, 1, 1);
                        in1_idx += pn;
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < w; ++j) {
                        pack_tile<true>(j, cb_db, n + j);
                    }
                    tile_regs_release();
                    n += w;
                }
            }
        }

        cb_pop_front(cb_xt, X_SLOT_TILES);
        cb_pop_front(cb_g, G_SLOT_TILES);
    }

    pack_reconfig_l1_acc(0);
    cb_push_back(cb_out, OUT_SLOT_TILES);
    if constexpr (HAS_DB != 0) {
        if (is_db_owner) {
            cb_pop_front(cb_ones, 1);
            cb_push_back(cb_db, DB_SLOT_TILES);
        }
    }
}
