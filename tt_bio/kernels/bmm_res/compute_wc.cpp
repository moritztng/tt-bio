// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res whole-channel batched compute (tt_bio/bmm_res.py): processes K_MAX channels per batch.
// When TA is set, transposes all k_eff * MT * KT tiles of a in one burst (one pipeline switch per
// K_MAX channels instead of per row), then runs all k_eff channels of matmul_block in the exact
// k = 0..KT-1 fp32 DEST order as compute.cpp (bit-identical).
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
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
    constexpr uint32_t K_MAX = get_compile_time_arg_val(5);
    constexpr bool SAME_AB = get_compile_time_arg_val(6);
    const uint32_t count = get_arg_val<uint32_t>(1);
    constexpr uint32_t OG = NT % 4 == 0 ? 4 : (NT % 2 == 0 ? 2 : 1);
    constexpr uint32_t AN = MT * KT;
    constexpr uint32_t BN = KT * NT;
    constexpr uint32_t cb_a = 0, cb_b = 1, cb_a_raw = 2, cb_out = 16;
    if (count == 0) {
        return;
    }

    mm_block_init(cb_a, cb_b, cb_out, TB, OG, 1, KT);

    for (uint32_t off = 0; off < count; off += K_MAX) {
        const uint32_t k_eff = (count - off < K_MAX) ? (count - off) : K_MAX;
        const uint32_t n_a = k_eff * AN;
        const uint32_t n_b = k_eff * BN;

        if constexpr (TA) {
            cb_wait_front(cb_a_raw, n_a);
            if constexpr (!SAME_AB) {
                reconfig_data_format_srca(cb_b, cb_a_raw);
            }
            transpose_wh_init_short(cb_a_raw);
            PACK((pack_reconfig_data_format(cb_a)));
            cb_reserve_back(cb_a, n_a);
            for (uint32_t i = 0; i < n_a; i += 4) {
                const uint32_t nb = (n_a - i < 4) ? (n_a - i) : 4;
                tile_regs_acquire();
                for (uint32_t j = 0; j < nb; ++j) {
                    transpose_wh_tile(cb_a_raw, i + j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < nb; ++j) {
                    pack_tile(j, cb_a);
                }
                tile_regs_release();
            }
            cb_push_back(cb_a, n_a);
            cb_pop_front(cb_a_raw, n_a);
            if constexpr (!SAME_AB) {
                reconfig_data_format_srca(cb_a_raw, cb_b);
            }
            mm_block_init_short(cb_a, cb_b, TB, OG, 1, KT);
            PACK((pack_reconfig_data_format(cb_out)));
        }

        cb_wait_front(cb_a, n_a);
        cb_wait_front(cb_b, n_b);

        for (uint32_t bi = 0; bi < k_eff; ++bi) {
            const uint32_t a_base = bi * AN;
            const uint32_t b_base = bi * BN;
            for (uint32_t r = 0; r < MT; ++r) {
                const uint32_t a_row = a_base + r * KT;
                for (uint32_t n = 0; n < NT; n += OG) {
                    tile_regs_acquire();
#ifndef BRES_NO_MM
                    for (uint32_t k = 0; k < KT; ++k) {
                        matmul_block(cb_a, cb_b, a_row + k, b_base + k * NT + n, 0, TB, OG, 1, KT);
                    }
#endif
                    tile_regs_commit();
                    cb_reserve_back(cb_out, OG);
                    tile_regs_wait();
                    pack_tile_block(0, cb_out, OG);
                    tile_regs_release();
                    cb_push_back(cb_out, OG);
                }
            }
        }

        cb_pop_front(cb_a, n_a);
        cb_pop_front(cb_b, n_b);
    }
}
