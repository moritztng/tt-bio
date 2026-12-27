// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#define LN_BLK 4
#define LN_FAST_MEAN 1
#define LN_FAST_VAR 1
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#include "../common/ln_prologue.hpp"

constexpr uint32_t KT = get_compile_time_arg_val(0); // 4
constexpr uint32_t W_TILES = KT * 4 * KT;            // 64
constexpr uint32_t NT_ALL = 4 * KT;                  // 16

constexpr uint32_t cb_w = tt::CBIndex::c_0;
constexpr uint32_t cb_qb = tt::CBIndex::c_1;
constexpr uint32_t cb_x = tt::CBIndex::c_2;
constexpr uint32_t cb_sc = tt::CBIndex::c_3;
constexpr uint32_t cb_sh = tt::CBIndex::c_4;
#if defined(DUAL_ADALN) && DUAL_ADALN
constexpr uint32_t cb_sck = tt::CBIndex::c_5;
constexpr uint32_t cb_shk = tt::CBIndex::c_6;
constexpr uint32_t cb_bink = tt::CBIndex::c_27;
constexpr uint32_t cb_xck = tt::CBIndex::c_28;
#endif
constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
constexpr uint32_t cb_eps = tt::CBIndex::c_11;
constexpr uint32_t cb_mean = tt::CBIndex::c_12;
constexpr uint32_t cb_var = tt::CBIndex::c_13;
constexpr uint32_t cb_rstd = tt::CBIndex::c_14;
constexpr uint32_t cb_xc = tt::CBIndex::c_15;
constexpr uint32_t cb_tmp = tt::CBIndex::c_24;
constexpr uint32_t cb_bin = tt::CBIndex::c_25;
constexpr uint32_t cb_qkv = tt::CBIndex::c_16;
constexpr uint32_t cb_g = tt::CBIndex::c_17;

struct LnCbs {
    static constexpr uint32_t Kt = KT, x = cb_x, gamma = cb_sc, beta = cb_sh,
        scaler = cb_scaler, eps = cb_eps, mean = cb_mean, var = cb_var,
        rstd = cb_rstd, xc = cb_xc, tmp = cb_tmp;
};

#if defined(SEQ_DUAL_ADALN) && SEQ_DUAL_ADALN
struct LnCbsK {
    static constexpr uint32_t Kt = KT, x = cb_bink, gamma = cb_sck, beta = cb_shk,
        scaler = cb_scaler, eps = cb_eps, mean = cb_mean, var = cb_var,
        rstd = cb_rstd, xc = cb_xck, tmp = cb_tmp;
};
#endif

void kernel_main() {
    const uint32_t nr = get_arg_val<uint32_t>(0);
    if (nr == 0) {
        cb_wait_front(cb_w, W_TILES);
        cb_wait_front(cb_qb, KT);
        cb_pop_front(cb_w, W_TILES);
        cb_pop_front(cb_qb, KT);
        return;
    }

    binary_op_init_common(cb_x, cb_scaler, cb_mean);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t r = 0; r < nr; ++r) {
        ln_prologue::row_stats<LnCbs, true>();
        ln_prologue::stage<LnCbs, ln_prologue::MUL_COL, 4>(cb_xc, cb_rstd, cb_tmp);
        cb_pop_front(cb_xc, KT);
        cb_pop_front(cb_rstd, 1);

#if defined(SEQ_DUAL_ADALN) && SEQ_DUAL_ADALN
        // Sequential dual AdaLN (Protenix AtomTransformer):
        //   q_norm  = round_bf16_rne(LN(x) * sc + sh)
        //   kv_norm = round_bf16_rne(LN(q_norm) * sck + shk)
        cb_wait_front(cb_tmp, KT);
        cb_wait_front(cb_sc, KT);
        ln_prologue::stage<LnCbs, ln_prologue::MUL, 4>(cb_tmp, cb_sc, cb_xc);
        cb_pop_front(cb_tmp, KT);
        cb_pop_front(cb_sc, KT);

        cb_wait_front(cb_xc, KT);
        cb_wait_front(cb_sh, KT);
        reconfig_data_format(cb_xc, cb_sh);
        pack_reconfig_data_format(cb_bin);
        add_tiles_init(cb_xc, cb_sh);
        cb_reserve_back(cb_bin, KT);
        cb_reserve_back(cb_bink, KT);
        tile_regs_acquire();
        for (uint32_t c = 0; c < KT; ++c) {
            add_tiles(cb_xc, cb_sh, c, c, c);
            round_bf16_rne_tile(c);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < KT; ++c) pack_tile(c, cb_bin);
        for (uint32_t c = 0; c < KT; ++c) pack_tile(c, cb_bink);
        tile_regs_release();
        cb_push_back(cb_bin, KT);
        cb_push_back(cb_bink, KT);
        cb_pop_front(cb_xc, KT);
        cb_pop_front(cb_sh, KT);

        ln_prologue::row_stats<LnCbsK, true>();
        ln_prologue::stage<LnCbsK, ln_prologue::MUL_COL, 4>(cb_xck, cb_rstd, cb_tmp);
        cb_pop_front(cb_xck, KT);
        cb_pop_front(cb_rstd, 1);

        cb_wait_front(cb_tmp, KT);
        cb_wait_front(cb_sck, KT);
        ln_prologue::stage<LnCbsK, ln_prologue::MUL, 4>(cb_tmp, cb_sck, cb_xck);
        cb_pop_front(cb_tmp, KT);
        cb_pop_front(cb_sck, KT);

        cb_wait_front(cb_xck, KT);
        cb_wait_front(cb_shk, KT);
        reconfig_data_format(cb_xck, cb_shk);
        pack_reconfig_data_format(cb_bink);
        add_tiles_init(cb_xck, cb_shk);
        cb_reserve_back(cb_bink, KT);
        tile_regs_acquire();
        for (uint32_t c = 0; c < KT; ++c) {
            add_tiles(cb_xck, cb_shk, c, c, c);
            round_bf16_rne_tile(c);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < KT; ++c) pack_tile(c, cb_bink);
        tile_regs_release();
        cb_push_back(cb_bink, KT);
        cb_pop_front(cb_xck, KT);
        cb_pop_front(cb_shk, KT);
#else
        cb_wait_front(cb_tmp, KT);
        cb_wait_front(cb_sc, KT);
        ln_prologue::stage<LnCbs, ln_prologue::MUL, 4>(cb_tmp, cb_sc, cb_xc);
#if !defined(DUAL_ADALN) || !DUAL_ADALN
        cb_pop_front(cb_tmp, KT);
#endif
        cb_pop_front(cb_sc, KT);

#if defined(DUAL_ADALN) && DUAL_ADALN
        // Run both MUL stages before either add+round_bf16 (avoids SFPU/reconfig state clash on even rows).
        cb_wait_front(cb_sck, KT);
        ln_prologue::stage<LnCbs, ln_prologue::MUL, 4>(cb_tmp, cb_sck, cb_xck);
        cb_pop_front(cb_tmp, KT);
        cb_pop_front(cb_sck, KT);

        cb_wait_front(cb_xc, KT);
        cb_wait_front(cb_sh, KT);
        reconfig_data_format(cb_xc, cb_sh);
        pack_reconfig_data_format(cb_bin);
        add_tiles_init(cb_xc, cb_sh);
        cb_reserve_back(cb_bin, KT);
        tile_regs_acquire();
        for (uint32_t c = 0; c < KT; ++c) {
            add_tiles(cb_xc, cb_sh, c, c, c);
            round_bf16_rne_tile(c);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < KT; ++c) pack_tile(c, cb_bin);
        tile_regs_release();
        cb_push_back(cb_bin, KT);
        cb_pop_front(cb_xc, KT);
        cb_pop_front(cb_sh, KT);

        cb_wait_front(cb_xck, KT);
        cb_wait_front(cb_shk, KT);
        reconfig_data_format(cb_xck, cb_shk);
        pack_reconfig_data_format(cb_bink);
        add_tiles_init(cb_xck, cb_shk);
        cb_reserve_back(cb_bink, KT);
        tile_regs_acquire();
        for (uint32_t c = 0; c < KT; ++c) {
            add_tiles(cb_xck, cb_shk, c, c, c);
            round_bf16_rne_tile(c);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < KT; ++c) pack_tile(c, cb_bink);
        tile_regs_release();
        cb_push_back(cb_bink, KT);
        cb_pop_front(cb_xck, KT);
        cb_pop_front(cb_shk, KT);
#else
        cb_wait_front(cb_xc, KT);
        cb_wait_front(cb_sh, KT);
        reconfig_data_format(cb_xc, cb_sh);
        pack_reconfig_data_format(cb_bin);
        add_tiles_init(cb_xc, cb_sh);
        cb_reserve_back(cb_bin, KT);
        tile_regs_acquire();
        for (uint32_t c = 0; c < KT; ++c) {
            add_tiles(cb_xc, cb_sh, c, c, c);
            round_bf16_rne_tile(c);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < KT; ++c) pack_tile(c, cb_bin);
        tile_regs_release();
        cb_push_back(cb_bin, KT);
        cb_pop_front(cb_xc, KT);
        cb_pop_front(cb_sh, KT);
#endif
#endif

        if (r == 0) {
            cb_wait_front(cb_w, W_TILES);
            cb_wait_front(cb_qb, KT);
        }

        cb_wait_front(cb_bin, KT);
        cb_reserve_back(cb_qkv, 3 * KT);
        reconfig_data_format_srca(cb_qb);
        pack_reconfig_data_format(cb_qkv);

        tile_regs_acquire();
        reconfig_data_format_srca(cb_qb);
        copy_tile_to_dst_init_short(cb_qb);
        for (uint32_t c = 0; c < KT; ++c) copy_tile(cb_qb, c, c);
        reconfig_data_format(cb_w, cb_bin);
        mm_init_short(cb_bin, cb_w, 0);
        for (uint32_t m = 0; m < KT; ++m) {
            for (uint32_t c = 0; c < KT; ++c) matmul_tiles(cb_bin, cb_w, m, m * NT_ALL + c, c);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile_block(0, cb_qkv, KT);
        tile_regs_release();

#if defined(DUAL_ADALN) && DUAL_ADALN
        cb_wait_front(cb_bink, KT);
        for (uint32_t blk = 1; blk < 3; ++blk) {
            const uint32_t col0 = blk * KT;
            tile_regs_acquire();
            for (uint32_t m = 0; m < KT; ++m) {
                for (uint32_t c = 0; c < KT; ++c) matmul_tiles(cb_bink, cb_w, m, m * NT_ALL + col0 + c, c);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_qkv, KT);
            tile_regs_release();
        }
        cb_push_back(cb_qkv, 3 * KT);
        cb_pop_front(cb_bink, KT);
#else
        for (uint32_t blk = 1; blk < 3; ++blk) {
            const uint32_t col0 = blk * KT;
            tile_regs_acquire();
            for (uint32_t m = 0; m < KT; ++m) {
                for (uint32_t c = 0; c < KT; ++c) matmul_tiles(cb_bin, cb_w, m, m * NT_ALL + col0 + c, c);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_qkv, KT);
            tile_regs_release();
        }
        cb_push_back(cb_qkv, 3 * KT);
#endif

        cb_reserve_back(cb_g, KT);
        tile_regs_acquire();
        for (uint32_t m = 0; m < KT; ++m) {
            for (uint32_t c = 0; c < KT; ++c) matmul_tiles(cb_bin, cb_w, m, m * NT_ALL + 3 * KT + c, c);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile_block(0, cb_g, KT);
        tile_regs_release();
        cb_push_back(cb_g, KT);

        cb_pop_front(cb_bin, KT);
    }

    cb_pop_front(cb_scaler, 1);
    cb_pop_front(cb_eps, 1);
    cb_pop_front(cb_w, W_TILES);
    cb_pop_front(cb_qb, KT);
}
