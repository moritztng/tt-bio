// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#define LN_BLK 4
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#include "../common/ln_prologue.hpp"
#include "../dit_ew_f32/dit_ew_sfpu.hpp"

constexpr uint32_t KT = get_compile_time_arg_val(0); // 4
constexpr uint32_t HT = 2 * KT;                      // 8
constexpr uint32_t WO_T = KT * KT;                   // 16
constexpr uint32_t W123_T = KT * 6 * KT;             // 96
constexpr uint32_t WB2A_T = HT * KT;                 // 32
constexpr uint32_t W123_N = 6 * KT;                  // 24

constexpr uint32_t cb_wo = tt::CBIndex::c_0;
constexpr uint32_t cb_w123 = tt::CBIndex::c_1;
constexpr uint32_t cb_wb2a = tt::CBIndex::c_2;
constexpr uint32_t cb_o = tt::CBIndex::c_3;
constexpr uint32_t cb_g = tt::CBIndex::c_4;
constexpr uint32_t cb_a = tt::CBIndex::c_5;
constexpr uint32_t cb_aso = tt::CBIndex::c_6;
constexpr uint32_t cb_tsc = tt::CBIndex::c_7;
constexpr uint32_t cb_tsh = tt::CBIndex::c_8;
constexpr uint32_t cb_tso = tt::CBIndex::c_9;
constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
constexpr uint32_t cb_eps = tt::CBIndex::c_11;
constexpr uint32_t cb_mean = tt::CBIndex::c_12;
constexpr uint32_t cb_var = tt::CBIndex::c_13;
constexpr uint32_t cb_rstd = tt::CBIndex::c_14;
constexpr uint32_t cb_xc = tt::CBIndex::c_15;
constexpr uint32_t cb_tmp = tt::CBIndex::c_24;
constexpr uint32_t cb_amid = tt::CBIndex::c_25;
constexpr uint32_t cb_act = tt::CBIndex::c_26;
constexpr uint32_t cb_sw = tt::CBIndex::c_27;
constexpr uint32_t cb_gt = tt::CBIndex::c_28;
constexpr uint32_t cb_ab = tt::CBIndex::c_29;
constexpr uint32_t cb_h = tt::CBIndex::c_30;
constexpr uint32_t cb_out = tt::CBIndex::c_16;

struct LnCbs {
    static constexpr uint32_t Kt = KT, x = cb_amid, gamma = cb_tsc, beta = cb_tsh,
        scaler = cb_scaler, eps = cb_eps, mean = cb_mean, var = cb_var,
        rstd = cb_rstd, xc = cb_xc, tmp = cb_tmp;
};

void kernel_main() {
    const uint32_t nr = get_arg_val<uint32_t>(0);

    cb_wait_front(cb_wo, WO_T);
    cb_wait_front(cb_w123, W123_T);
    cb_wait_front(cb_wb2a, WB2A_T);
    if (nr == 0) {
        cb_pop_front(cb_wo, WO_T);
        cb_pop_front(cb_w123, W123_T);
        cb_pop_front(cb_wb2a, WB2A_T);
        return;
    }

    binary_op_init_common(cb_o, cb_g, cb_out);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t r = 0; r < nr; ++r) {
        cb_wait_front(cb_o, KT);
        cb_wait_front(cb_g, KT);
        cb_reserve_back(cb_act, KT);
        reconfig_data_format_srca(cb_o);
        pack_reconfig_data_format(cb_act);
        init_sfpu(cb_o, cb_act);
        MATH((ckernel::sfpu::_dit_ew_sfpu_init_()));
        copy_tile_to_dst_init_short(cb_o);
        for (uint32_t j = 0; j < KT; j += 2) {
            tile_regs_acquire();
            copy_tile(cb_o, j, 0);
            copy_tile(cb_o, j + 1, 1);
            copy_tile(cb_g, j, 2);
            copy_tile(cb_g, j + 1, 3);
            dit_ew_f32_tile<1, 2, 1>(0);
            dit_ew_f32_tile<1, 2, 1>(1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_act);
            pack_tile(1, cb_act);
            tile_regs_release();
        }
        cb_push_back(cb_act, KT);
        cb_pop_front(cb_o, KT);
        cb_pop_front(cb_g, KT);

        cb_wait_front(cb_act, KT);
        cb_reserve_back(cb_sw, KT);
        reconfig_data_format(cb_act, cb_wo);
        pack_reconfig_data_format(cb_sw);
        mm_init_short(cb_act, cb_wo, 0);
        tile_regs_acquire();
        for (uint32_t m = 0; m < KT; ++m) {
            for (uint32_t c = 0; c < KT; ++c) matmul_tiles(cb_act, cb_wo, m, m * KT + c, c);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile_block(0, cb_sw, KT);
        tile_regs_release();
        cb_push_back(cb_sw, KT);
        cb_pop_front(cb_act, KT);

        cb_wait_front(cb_aso, KT);
        cb_wait_front(cb_sw, KT);
        ln_prologue::stage<LnCbs, ln_prologue::MUL, 4>(cb_aso, cb_sw, cb_xc);
        cb_pop_front(cb_aso, KT);
        cb_pop_front(cb_sw, KT);

        cb_wait_front(cb_a, KT);
        cb_wait_front(cb_xc, KT);
        reconfig_data_format(cb_xc, cb_a);
        pack_reconfig_data_format(cb_amid);
        add_tiles_init(cb_xc, cb_a);
        cb_reserve_back(cb_amid, KT);
        tile_regs_acquire();
        for (uint32_t c = 0; c < KT; ++c) {
            add_tiles(cb_xc, cb_a, c, c, c);
            round_bf16_rne_tile(c);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < KT; ++c) pack_tile(c, cb_amid);
        tile_regs_release();
        cb_push_back(cb_amid, KT);
        cb_pop_front(cb_a, KT);
        cb_pop_front(cb_xc, KT);

        ln_prologue::row_stats<LnCbs, false>();
        cb_pop_front(cb_mean, 1);
        ln_prologue::stage<LnCbs, ln_prologue::MUL_COL, 4>(cb_xc, cb_rstd, cb_tmp);
        cb_pop_front(cb_xc, KT);
        cb_pop_front(cb_rstd, 1);

        cb_wait_front(cb_tmp, KT);
        cb_wait_front(cb_tsc, KT);
        ln_prologue::stage<LnCbs, ln_prologue::MUL, 4>(cb_tmp, cb_tsc, cb_xc);
        cb_pop_front(cb_tmp, KT);
        cb_pop_front(cb_tsc, KT);

        cb_wait_front(cb_xc, KT);
        cb_wait_front(cb_tsh, KT);
        reconfig_data_format(cb_xc, cb_tsh);
        pack_reconfig_data_format(cb_act);
        add_tiles_init(cb_xc, cb_tsh);
        cb_reserve_back(cb_act, KT);
        tile_regs_acquire();
        for (uint32_t c = 0; c < KT; ++c) {
            add_tiles(cb_xc, cb_tsh, c, c, c);
            round_bf16_rne_tile(c);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < KT; ++c) pack_tile(c, cb_act);
        tile_regs_release();
        cb_push_back(cb_act, KT);
        cb_pop_front(cb_xc, KT);
        cb_pop_front(cb_tsh, KT);

        cb_wait_front(cb_act, KT);
        cb_reserve_back(cb_h, HT);
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t off = half * KT;
            reconfig_data_format(cb_act, cb_w123);
            pack_reconfig_data_format(cb_sw);
            mm_init_short(cb_act, cb_w123, 0);

            cb_reserve_back(cb_sw, KT);
            tile_regs_acquire();
            for (uint32_t m = 0; m < KT; ++m)
                for (uint32_t c = 0; c < KT; ++c)
                    matmul_tiles(cb_act, cb_w123, m, m * W123_N + off + c, c);
            tile_regs_commit(); tile_regs_wait();
            pack_tile_block(0, cb_sw, KT);
            tile_regs_release();
            cb_push_back(cb_sw, KT);

            cb_reserve_back(cb_gt, KT);
            tile_regs_acquire();
            for (uint32_t m = 0; m < KT; ++m)
                for (uint32_t c = 0; c < KT; ++c)
                    matmul_tiles(cb_act, cb_w123, m, m * W123_N + HT + off + c, c);
            tile_regs_commit(); tile_regs_wait();
            pack_tile_block(0, cb_gt, KT);
            tile_regs_release();
            cb_push_back(cb_gt, KT);

            cb_reserve_back(cb_ab, KT);
            tile_regs_acquire();
            for (uint32_t m = 0; m < KT; ++m)
                for (uint32_t c = 0; c < KT; ++c)
                    matmul_tiles(cb_act, cb_w123, m, m * W123_N + 2 * HT + off + c, c);
            tile_regs_commit(); tile_regs_wait();
            pack_tile_block(0, cb_ab, KT);
            tile_regs_release();
            cb_push_back(cb_ab, KT);

            cb_wait_front(cb_sw, KT);
            cb_wait_front(cb_ab, KT);
            cb_wait_front(cb_gt, KT);
            reconfig_data_format_srca(cb_sw);
            pack_reconfig_data_format(cb_h);
            init_sfpu(cb_sw, cb_h);
            MATH((ckernel::sfpu::_dit_ew_sfpu_init_()));
            copy_tile_to_dst_init_short(cb_sw);
            for (uint32_t j = 0; j < KT; ++j) {
                tile_regs_acquire();
                copy_tile(cb_sw, j, 0);
                copy_tile(cb_ab, j, 1);
                copy_tile(cb_gt, j, 2);
                dit_ew_f32_tile<3, 2, 1>(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_h);
                tile_regs_release();
            }
            cb_pop_front(cb_sw, KT);
            cb_pop_front(cb_ab, KT);
            cb_pop_front(cb_gt, KT);
        }
        cb_push_back(cb_h, HT);
        cb_pop_front(cb_act, KT);

        cb_wait_front(cb_h, HT);
        cb_reserve_back(cb_act, KT);
        reconfig_data_format(cb_h, cb_wb2a);
        pack_reconfig_data_format(cb_act);
        mm_init_short(cb_h, cb_wb2a, 0);
        tile_regs_acquire();
        for (uint32_t m = 0; m < HT; ++m) {
            for (uint32_t c = 0; c < KT; ++c) matmul_tiles(cb_h, cb_wb2a, m, m * KT + c, c);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile_block(0, cb_act, KT);
        tile_regs_release();
        cb_push_back(cb_act, KT);
        cb_pop_front(cb_h, HT);

        cb_wait_front(cb_tso, KT);
        cb_wait_front(cb_act, KT);
        ln_prologue::stage<LnCbs, ln_prologue::MUL, 4>(cb_tso, cb_act, cb_xc);
        cb_pop_front(cb_tso, KT);
        cb_pop_front(cb_act, KT);

        cb_wait_front(cb_xc, KT);
        reconfig_data_format(cb_xc, cb_amid);
        pack_reconfig_data_format(cb_out);
        add_tiles_init(cb_xc, cb_amid);
        cb_reserve_back(cb_out, KT);
        tile_regs_acquire();
        for (uint32_t c = 0; c < KT; ++c) {
            add_tiles(cb_xc, cb_amid, c, c, c);
            round_bf16_rne_tile(c);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < KT; ++c) pack_tile(c, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, KT);
        cb_pop_front(cb_xc, KT);
        cb_pop_front(cb_amid, KT);
    }

    cb_pop_front(cb_scaler, 1);
    cb_pop_front(cb_eps, 1);
    cb_pop_front(cb_wo, WO_T);
    cb_pop_front(cb_w123, W123_T);
    cb_pop_front(cb_wb2a, WB2A_T);
}
