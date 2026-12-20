// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res balanced-NOC split-B compute: identical fp32 k=0..KT-1 accumulation order to compute.cpp,
// reading columns [0, NB0) from cb_b0 (c_1, loaded by reader/NOC 0) and [NB0, NT) from cb_b1 (c_3,
// loaded by writer/NOC 1).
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
    constexpr uint32_t NB0 = get_compile_time_arg_val(5);
    constexpr bool SAME_AB = get_compile_time_arg_val(6);
    constexpr uint32_t NB1 = NT - NB0;
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t tail_rc = get_arg_val<uint32_t>(4);
    constexpr uint32_t OG = 4;
    constexpr uint32_t cb_a = 0, cb_b0 = 1, cb_a_raw = 2, cb_b1 = 3, cb_out = 16;
    if (count == 0 && tail_rc == 0) {
        return;
    }
    constexpr uint32_t cb_init_b = NB0 > 0 ? cb_b0 : cb_b1;
    mm_block_init(cb_a, cb_init_b, cb_out, TB, OG, 1, KT);
    auto run_unit = [&](uint32_t rc) {
        if constexpr (NB0 > 0) {
            cb_wait_front(cb_b0, KT * NB0);
        }
        if constexpr (NB1 > 0) {
            cb_wait_front(cb_b1, KT * NB1);
        }
        for (uint32_t r = 0; r < rc; ++r) {
            if constexpr (TA) {
                if constexpr (!SAME_AB) {
                    reconfig_data_format_srca(cb_init_b, cb_a_raw);
                }
                transpose_wh_init_short(cb_a_raw);
                PACK((pack_reconfig_data_format(cb_a)));
                for (uint32_t k = 0; k < KT; k += 4) {
                    const uint32_t nb = KT - k < 4 ? KT - k : 4;
                    cb_wait_front(cb_a_raw, nb);
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < nb; ++i) {
                        transpose_wh_tile(cb_a_raw, i, i);
                    }
                    tile_regs_commit();
                    cb_pop_front(cb_a_raw, nb);
                    cb_reserve_back(cb_a, nb);
                    tile_regs_wait();
                    for (uint32_t i = 0; i < nb; ++i) {
                        pack_tile(i, cb_a);
                    }
                    tile_regs_release();
                    cb_push_back(cb_a, nb);
                }
                if constexpr (!SAME_AB) {
                    reconfig_data_format_srca(cb_a_raw, cb_init_b);
                }
                mm_block_init_short(cb_a, cb_init_b, TB, OG, 1, KT);
                PACK((pack_reconfig_data_format(cb_out)));
            }
            cb_wait_front(cb_a, KT);
            for (uint32_t n = 0; n < NB0; n += OG) {
                tile_regs_acquire();
#ifndef BRES_NO_MM
                for (uint32_t k = 0; k < KT; ++k) {
                    matmul_block(cb_a, cb_b0, k, k * NB0 + n, 0, TB, OG, 1, KT);
                }
#endif
                tile_regs_commit();
                cb_reserve_back(cb_out, OG);
                tile_regs_wait();
                pack_tile_block(0, cb_out, OG);
                tile_regs_release();
                cb_push_back(cb_out, OG);
            }
            for (uint32_t lo = 0; lo < NB1; lo += OG) {
                tile_regs_acquire();
#ifndef BRES_NO_MM
                for (uint32_t k = 0; k < KT; ++k) {
                    matmul_block(cb_a, cb_b1, k, k * NB1 + lo, 0, TB, OG, 1, KT);
                }
#endif
                tile_regs_commit();
                cb_reserve_back(cb_out, OG);
                tile_regs_wait();
                pack_tile_block(0, cb_out, OG);
                tile_regs_release();
                cb_push_back(cb_out, OG);
            }
            cb_pop_front(cb_a, KT);
        }
        if constexpr (NB0 > 0) {
            cb_pop_front(cb_b0, KT * NB0);
        }
        if constexpr (NB1 > 0) {
            cb_pop_front(cb_b1, KT * NB1);
        }
    };
    for (uint32_t ch = 0; ch < count; ++ch) {
        run_unit(MT);
    }
    if (tail_rc > 0) {
        run_unit(tail_rc);
    }
}
