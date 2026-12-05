// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_outer_hadamard forward compute:
//   out[b, i, j, c] = rne_bf16((pi[b, j, c] * mask[b, j]) * (pj[b, i, c] * mask[b, i]))
// Uses mul_tiles_bcast_rows with GRAN tiles per acquire (exact fp32 DEST -> RNE bf16).
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "rne_helper.hpp"

static_assert(DST_ACCUM_MODE == 1, "pair_outer_hadamard fwd requires fp32_dest_acc_en");

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(2);
    constexpr uint32_t GRAN = get_compile_time_arg_val(3);  // divides KT, <= 4

    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_pi_in = 0;
    constexpr uint32_t cb_pj = 1;
    constexpr uint32_t cb_m = 3;
    constexpr uint32_t cb_pi_m = 4;  // masked pi when MASKED=1
    constexpr uint32_t cb_out = 16;

    constexpr uint32_t ROW_TILES = NT * KT;

    binary_op_init_common(cb_pi_in, cb_pj, cb_out);

    uint32_t cur_b = 0xFFFFFFFFu;
    bool have_pi = false;

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t bi = row0 + r;
        const uint32_t b = bi / N;
        if (b != cur_b) {
            if (have_pi) {
#if MASKED
                cb_pop_front(cb_pi_m, ROW_TILES);
#else
                cb_pop_front(cb_pi_in, ROW_TILES);
#endif
            }
            cb_wait_front(cb_pi_in, ROW_TILES);
#if MASKED
            cb_wait_front(cb_m, NT);
            cb_reserve_back(cb_pi_m, ROW_TILES);
            reconfig_data_format(cb_pi_in, cb_m);
            mul_bcast_cols_init_short(cb_pi_in, cb_m);
            pack_reconfig_data_format(cb_pi_m);
            for (uint32_t jt = 0; jt < NT; ++jt) {
                for (uint32_t ct = 0; ct < KT; ct += GRAN) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < GRAN; ++k) {
                        mul_tiles_bcast_cols(cb_pi_in, cb_m, jt * KT + ct + k, jt, k);
                    }
                    rne_bf16_init();
                    for (uint32_t k = 0; k < GRAN; ++k) {
                        rne_bf16_dst(k);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < GRAN; ++k) {
                        pack_tile(k, cb_pi_m);
                    }
                    tile_regs_release();
                }
            }
            cb_pop_front(cb_pi_in, ROW_TILES);
            cb_pop_front(cb_m, NT);
            cb_push_back(cb_pi_m, ROW_TILES);
            cb_wait_front(cb_pi_m, ROW_TILES);
#endif
            cur_b = b;
            have_pi = true;
        }

        constexpr uint32_t cb_pi_use = MASKED ? cb_pi_m : cb_pi_in;
        cb_wait_front(cb_pj, KT);
        reconfig_data_format(cb_pi_use, cb_pj);
        mul_bcast_rows_init_short(cb_pi_use, cb_pj);
        pack_reconfig_data_format(cb_out);

        for (uint32_t jt = 0; jt < NT; ++jt) {
            const uint32_t j_off = jt * KT;
            for (uint32_t ct = 0; ct < KT; ct += GRAN) {
                cb_reserve_back(cb_out, GRAN);
                tile_regs_acquire();
                for (uint32_t k = 0; k < GRAN; ++k) {
                    mul_tiles_bcast_rows(cb_pi_use, cb_pj, j_off + ct + k, ct + k, k);
                }
                rne_bf16_init();
                for (uint32_t k = 0; k < GRAN; ++k) {
                    rne_bf16_dst(k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < GRAN; ++k) {
                    pack_tile(k, cb_out);
                }
                tile_regs_release();
                cb_push_back(cb_out, GRAN);
            }
        }
        cb_pop_front(cb_pj, KT);
    }

    if (have_pi) {
#if MASKED
        cb_pop_front(cb_pi_m, ROW_TILES);
#else
        cb_pop_front(cb_pi_in, ROW_TILES);
#endif
    }
}
