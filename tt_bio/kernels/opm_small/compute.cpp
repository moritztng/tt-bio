// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// opm_small compute (tt_bio/opm_small.py):
//   z_out[i, jt, kt] = (z_in[i, jt, kt] +) bias[kt] + sum_{s=0..R-1} b[s, jt] @ A[s, i, kt]
// All accumulation runs in fp32 DST (4 regs/pass, HiFi4/caller fidelity).
#include <cstdint>

#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_api.h"

void kernel_main() {
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr uint32_t JT = get_compile_time_arg_val(1);
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    constexpr bool HAS_RESID = get_compile_time_arg_val(3);
    constexpr uint32_t SUB_KT = KT < 4 ? KT : 4;

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    const uint32_t rot = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_b = tt::CBIndex::c_0;
    constexpr uint32_t cb_bias = tt::CBIndex::c_1;
    constexpr uint32_t cb_A = tt::CBIndex::c_2;
    constexpr uint32_t cb_z = tt::CBIndex::c_3;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    const uint32_t b_tiles = R * JT;
    cb_wait_front(cb_b, b_tiles);
    cb_wait_front(cb_bias, KT);

    if (nu == 0) {
        cb_pop_front(cb_b, b_tiles);
        cb_pop_front(cb_bias, KT);
        return;
    }

    mm_init(cb_b, cb_A, cb_out);

    auto unit_i = [&](uint32_t k) -> uint32_t {
        const uint32_t kr = k + rot;
        const uint32_t u = u0 + (kr >= nu ? kr - nu : kr);
        return u / JT;
    };

    uint32_t prev_i = 0xFFFFFFFFu;
    for (uint32_t k = 0; k < nu; ++k) {
        const uint32_t kr = k + rot;
        const uint32_t u = u0 + (kr >= nu ? kr - nu : kr);
        const uint32_t i = u / JT;
        const uint32_t jt = u % JT;
        if (i != prev_i) {
            prev_i = i;
            cb_wait_front(cb_A, R * KT);
        }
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
            mm_init_short(cb_b, cb_A, 0);
            for (uint32_t s = 0; s < R; ++s) {
                const uint32_t b_idx = s * JT + jt;
                const uint32_t a_base = s * KT + k0;
                for (uint32_t c = 0; c < ck; ++c) {
                    matmul_tiles(cb_b, cb_A, b_idx, a_base + c, c);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_out, ck);
            tile_regs_release();
        }
        if constexpr (HAS_RESID) {
            cb_pop_front(cb_z, KT);
        }
        cb_push_back(cb_out, KT);
        const bool last_of_i = (k + 1 == nu) || (unit_i(k + 1) != i);
        if (last_of_i) {
            cb_pop_front(cb_A, R * KT);
        }
    }

    cb_pop_front(cb_b, b_tiles);
    cb_pop_front(cb_bias, KT);
}
