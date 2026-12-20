// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused parcae pair injection compute: znew = a * zt + LayerNorm(base + refined) @ b_t.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "../common/ln_prologue.hpp"

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t Nt = get_compile_time_arg_val(1);
constexpr uint32_t Mb = get_compile_time_arg_val(2);
constexpr uint32_t SBW = get_compile_time_arg_val(3);

constexpr uint32_t cb_w = tt::CBIndex::c_0;
constexpr uint32_t cb_b = tt::CBIndex::c_1;
constexpr uint32_t cb_out = tt::CBIndex::c_2;
constexpr uint32_t cb_ref = tt::CBIndex::c_3;
constexpr uint32_t cb_s = tt::CBIndex::c_4;
constexpr uint32_t cb_ln = tt::CBIndex::c_5;
constexpr uint32_t cb_p = tt::CBIndex::c_6;
constexpr uint32_t cb_z = tt::CBIndex::c_7;
constexpr uint32_t cb_gamma = tt::CBIndex::c_8;
constexpr uint32_t cb_beta = tt::CBIndex::c_9;
constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
constexpr uint32_t cb_eps = tt::CBIndex::c_11;
constexpr uint32_t cb_mean = tt::CBIndex::c_12;
constexpr uint32_t cb_var = tt::CBIndex::c_13;
constexpr uint32_t cb_rstd = tt::CBIndex::c_14;
constexpr uint32_t cb_xc = tt::CBIndex::c_16;
constexpr uint32_t cb_tmp = tt::CBIndex::c_17;
constexpr uint32_t cb_a = tt::CBIndex::c_18;

struct LnCbs {
    static constexpr uint32_t Kt = ::Kt, x = cb_s, gamma = cb_gamma, beta = cb_beta, scaler = cb_scaler,
        eps = cb_eps, mean = cb_mean, var = cb_var, rstd = cb_rstd, xc = cb_xc, tmp = cb_tmp;
};

void kernel_main() {
    const uint32_t nblocks = get_arg_val<uint32_t>(0);
    constexpr uint32_t MK = Mb * Kt;
    constexpr uint32_t MN = Mb * Nt;

    mm_init(cb_ln, cb_w, cb_p);
    cb_wait_front(cb_w, Kt * Nt);
    cb_wait_front(cb_gamma, Kt);
    cb_wait_front(cb_beta, Kt);
    cb_wait_front(cb_a, Nt);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t b = 0; b < nblocks; ++b) {
        // 1. s = base + refined (bf16, exact match to ttnn.add(b, refined)).
        cb_wait_front(cb_b, MK);
        cb_wait_front(cb_ref, MK);
        cb_reserve_back(cb_s, MK);
        reconfig_data_format(cb_b, cb_ref);
        pack_reconfig_data_format(cb_s);
        add_tiles_init(cb_b, cb_ref);
        for (uint32_t t0 = 0; t0 < MK; t0 += 4) {
            const uint32_t n = MK - t0 < 4 ? MK - t0 : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) add_tiles(cb_b, cb_ref, t0 + j, t0 + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_s);
            tile_regs_release();
        }
        cb_push_back(cb_s, MK);
        cb_pop_front(cb_b, MK);
        cb_pop_front(cb_ref, MK);

        // 2. LayerNorm(s) row tile by row tile -> cb_ln.
        for (uint32_t mi = 0; mi < Mb; ++mi) {
            cb_reserve_back(cb_ln, Kt);
            ln_prologue::layer_norm_row<LnCbs>(cb_ln, [](uint32_t) { pack_tile(0, cb_ln); });
            cb_push_back(cb_ln, Kt);
        }

        // 3. p = cb_ln @ b_t -> cb_p.
        cb_wait_front(cb_ln, MK);
        cb_reserve_back(cb_p, MN);
        mm_block_init_short(cb_ln, cb_w, false, SBW, 1, Kt);
        reconfig_data_format(cb_w, cb_ln);
        pack_reconfig_data_format(cb_p);
        for (uint32_t mi = 0; mi < Mb; ++mi) {
            for (uint32_t n0 = 0; n0 < Nt; n0 += SBW) {
                tile_regs_acquire();
                uint32_t i0 = mi * Kt;
                uint32_t i1 = n0;
                for (uint32_t k = 0; k < Kt; ++k) {
                    matmul_block(cb_ln, cb_w, i0, i1, 0, false, SBW, 1, Kt);
                    i0++;
                    i1 += Nt;
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < SBW; ++j) pack_tile(j, cb_p);
                tile_regs_release();
            }
        }
        cb_push_back(cb_p, MN);
        cb_pop_front(cb_ln, MK);

        // 4. out = a * zt + p -> cb_out (writer writes in place to zt).
        cb_wait_front(cb_z, MN);
        cb_wait_front(cb_p, MN);
        cb_reserve_back(cb_out, MN);
        reconfig_data_format(cb_z, cb_a);
        pack_reconfig_data_format(cb_out);
        for (uint32_t t0 = 0; t0 < MN; t0 += 4) {
            const uint32_t n = MN - t0 < 4 ? MN - t0 : 4;
            tile_regs_acquire();
            mul_bcast_rows_init_short(cb_z, cb_a);
            for (uint32_t j = 0; j < n; ++j) mul_tiles_bcast_rows(cb_z, cb_a, t0 + j, (t0 + j) % Nt, j);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_p);
            for (uint32_t j = 0; j < n; ++j)
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_p, t0 + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_out);
            tile_regs_release();
        }
        cb_push_back(cb_out, MN);
        cb_pop_front(cb_z, MN);
        cb_pop_front(cb_p, MN);
    }
}
