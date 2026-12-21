// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res a-resident compute (tt_bio/bmm_res.py, res_a=True): out[c] = a[c] @ b[c] with a[c] resident in cb_a
// (rc * KT tiles) and b[c] streamed 1 column (KT tiles) at a time in double-buffered cb_b. Computes RH x 1 output
// subblocks (4 fp32 dest regs when MT % 4 == 0) in exact k = 0..KT-1 order (bit-identical to ttnn.matmul).
// TA: a[c] arrives once per channel via cb_a_raw and is transposed into cb_a with a single init/reconfig per channel.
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
    constexpr uint32_t RH = get_compile_time_arg_val(5);
    constexpr uint32_t A_CHUNK_ROWS = get_compile_time_arg_val(6);
    constexpr uint32_t AG_RAW = get_compile_time_arg_val(7);
    constexpr bool SAME_AB = get_compile_time_arg_val(8);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t tail_nb = get_arg_val<uint32_t>(4);
    const uint32_t tail_rc = get_arg_val<uint32_t>(6);
    constexpr uint32_t cb_a = 0, cb_b = 1, cb_a_raw = 2, cb_out = 16;
    if (count == 0 && tail_rc == 0) {
        return;
    }
    mm_block_init(cb_a, cb_b, cb_out, TB, 1, RH, KT);

    auto run_unit = [&](uint32_t rc, uint32_t nb_eff) {
        if constexpr (TA) {
            if constexpr (!SAME_AB) {
                reconfig_data_format_srca(cb_b, cb_a_raw);
            }
            transpose_wh_init_short(cb_a_raw);
            PACK((pack_reconfig_data_format(cb_a)));
            cb_reserve_back(cb_a, rc * KT);
            const uint32_t total = rc * KT;
            for (uint32_t t = 0; t < total; t += AG_RAW) {
                cb_wait_front(cb_a_raw, AG_RAW);
                tile_regs_acquire();
                for (uint32_t i = 0; i < AG_RAW; ++i) {
                    transpose_wh_tile(cb_a_raw, i, i);
                }
                tile_regs_commit();
                cb_pop_front(cb_a_raw, AG_RAW);
                tile_regs_wait();
                for (uint32_t i = 0; i < AG_RAW; ++i) {
                    pack_tile(i, cb_a);
                }
                tile_regs_release();
            }
            cb_push_back(cb_a, rc * KT);
            if constexpr (!SAME_AB) {
                reconfig_data_format_srca(cb_a_raw, cb_b);
            }
            mm_block_init_short(cb_a, cb_b, TB, 1, RH, KT);
            PACK((pack_reconfig_data_format(cb_out)));
            cb_wait_front(cb_a, rc * KT);
        }
        const uint32_t chunk_r = (!TA && A_CHUNK_ROWS > 0 && A_CHUNK_ROWS < rc) ? A_CHUNK_ROWS : rc;
        for (uint32_t ni = 0; ni < nb_eff; ++ni) {
            cb_wait_front(cb_b, KT);
            for (uint32_t ri0 = 0; ri0 < rc; ri0 += RH) {
                if constexpr (!TA) {
                    if (ni == 0 && (ri0 % chunk_r) == 0) {
                        const uint32_t need = (ri0 + chunk_r <= rc ? ri0 + chunk_r : rc) * KT;
                        cb_wait_front(cb_a, need);
                    }
                }
                tile_regs_acquire();
#ifndef BRES_NO_MM
                for (uint32_t k = 0; k < KT; ++k) {
                    matmul_block(cb_a, cb_b, ri0 * KT + k, k, 0, TB, 1, RH, KT);
                }
#endif
                tile_regs_commit();
                cb_reserve_back(cb_out, RH);
                tile_regs_wait();
                pack_tile_block(0, cb_out, RH);
                tile_regs_release();
                cb_push_back(cb_out, RH);
            }
            cb_pop_front(cb_b, KT);
        }
        cb_pop_front(cb_a, rc * KT);
    };

#ifdef BRES_A_BAND
    constexpr uint32_t MB = BRES_A_BAND;
    for (uint32_t ch = 0; ch < count; ++ch) {
        for (uint32_t r_off = 0; r_off < MT; r_off += MB) {
            const uint32_t mb_eff = (MT - r_off < MB) ? (MT - r_off) : MB;
            run_unit(mb_eff, NT);
        }
    }
    if (tail_rc > 0) {
        for (uint32_t r_off = 0; r_off < tail_rc; r_off += MB) {
            const uint32_t mb_eff = (tail_rc - r_off < MB) ? (tail_rc - r_off) : MB;
            run_unit(mb_eff, tail_nb);
        }
    }
#else
    for (uint32_t ch = 0; ch < count; ++ch) {
        run_unit(MT, NT);
    }
    if (tail_rc > 0) {
        run_unit(tail_rc, tail_nb);
    }
#endif
}
