// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// opm_fused compute (tt_bio/opm_fused.py):
//   Stage 1 (unit k): O[jl] = sum_{st=0..ST-1} a[i, st] @ b[j_local*32 + jl, st]^T  -> cb_O (32 tiles)
//   (Writer performs in-L1 opm_relayout cb_O -> cb_Y overlapped with Stage 1 of unit k+1)
//   Stage 3 (unit k): out[kt] = (z_in[kt] +) bias[kt] + sum_{c=0..31} Y[c] @ W_o[c, kt] -> cb_out (KT tiles)
#include <cstdint>

#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_api.h"

void kernel_main() {
    constexpr uint32_t ST = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr bool HAS_RESID = get_compile_time_arg_val(2);
    constexpr uint32_t SUB_KT = KT < 4 ? KT : 4;
    constexpr uint32_t W_TILES = 32 * KT;

    const uint32_t njt = get_arg_val<uint32_t>(0);
    const uint32_t u0 = get_arg_val<uint32_t>(1);
    const uint32_t nu = get_arg_val<uint32_t>(2);
    const uint32_t rot = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_w = tt::CBIndex::c_0;
    constexpr uint32_t cb_bias = tt::CBIndex::c_1;
    constexpr uint32_t cb_b = tt::CBIndex::c_2;
    constexpr uint32_t cb_a = tt::CBIndex::c_3;
    constexpr uint32_t cb_z = tt::CBIndex::c_4;
    constexpr uint32_t cb_O = tt::CBIndex::c_24;
    constexpr uint32_t cb_Y = tt::CBIndex::c_25;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    cb_wait_front(cb_w, W_TILES);
    cb_wait_front(cb_bias, KT);

    if (nu == 0 || njt == 0) {
        cb_pop_front(cb_w, W_TILES);
        cb_pop_front(cb_bias, KT);
        return;
    }

    const uint32_t b_tiles = njt * 32 * ST;
    cb_wait_front(cb_b, b_tiles);

    mm_init(cb_a, cb_b, cb_O, 1);

    auto unit_u = [&](uint32_t k) -> uint32_t {
        const uint32_t kr = k + rot;
        return u0 + (kr >= nu ? kr - nu : kr);
    };

    uint32_t prev_s1_i = 0xFFFFFFFFu;
    auto run_stage1 = [&](uint32_t k) {
        const uint32_t u = unit_u(k);
        const uint32_t i = u / njt;
        const uint32_t j_local = u % njt;
        if (i != prev_s1_i) {
            prev_s1_i = i;
            cb_wait_front(cb_a, ST);
        }
        cb_reserve_back(cb_O, 32);
        mm_init_short(cb_a, cb_b, 1);
        const uint32_t b_j_base = j_local * 32 * ST;
        for (uint32_t j0 = 0; j0 < 32; j0 += 4) {
            tile_regs_acquire();
            for (uint32_t st = 0; st < ST; ++st) {
                for (uint32_t d = 0; d < 4; ++d) {
                    matmul_tiles(cb_a, cb_b, st, b_j_base + (j0 + d) * ST + st, d);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_O, 4);
            tile_regs_release();
        }
        cb_push_back(cb_O, 32);
        const bool last_of_i = (k + 1 == nu) || ((unit_u(k + 1) / njt) != i);
        if (last_of_i) {
            cb_pop_front(cb_a, ST);
        }
    };

    // 1-unit software pipeline: Stage 1(k+1) overlaps Writer relayout(k)
    run_stage1(0);

    for (uint32_t k = 0; k < nu; ++k) {
        if (k + 1 < nu) {
            run_stage1(k + 1);
        }
        cb_wait_front(cb_Y, 32);
        if constexpr (HAS_RESID) {
            cb_wait_front(cb_z, KT);
        }
        cb_reserve_back(cb_out, KT);
        for (uint32_t k0 = 0; k0 < KT; k0 += SUB_KT) {
            const uint32_t ck = (k0 + SUB_KT <= KT) ? SUB_KT : (KT - k0);
            tile_regs_acquire();
            if constexpr (HAS_RESID) {
                add_tiles_init(cb_z, cb_bias);
                for (uint32_t c = 0; c < ck; ++c) {
                    add_tiles(cb_z, cb_bias, k0 + c, k0 + c, c);
                }
            } else {
                copy_tile_to_dst_init_short(cb_bias);
                for (uint32_t c = 0; c < ck; ++c) {
                    copy_tile(cb_bias, k0 + c, c);
                }
            }
            mm_init_short(cb_Y, cb_w, 0);
            for (uint32_t m = 0; m < 32; ++m) {
                const uint32_t w_base = m * KT + k0;
                for (uint32_t c = 0; c < ck; ++c) {
                    matmul_tiles(cb_Y, cb_w, m, w_base + c, c);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_out, ck);
            tile_regs_release();
        }
        cb_pop_front(cb_Y, 32);
        if constexpr (HAS_RESID) {
            cb_pop_front(cb_z, KT);
        }
        cb_push_back(cb_out, KT);
    }

    cb_pop_front(cb_b, b_tiles);
    cb_pop_front(cb_w, W_TILES);
    cb_pop_front(cb_bias, KT);
}
