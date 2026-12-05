// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Unified Blackhole 12x10 2D-parallel leading-axis sum compute (TRISC).
//
// Zero per-core runtime args: derives (num_out, n0, n1, is_leader) from logical core coordinates.
// Phase 1: Interleaves draining RED_BATCH=3 batches from cb_in0 (NOC 0) and cb_in1 (NOC 1) into
//          exact IEEE-754 fp32 DST[0] using SFPU add_binary_tile.
// Phase 2 (P > 1): Workers pack fp32 partial to cb_loc (c_17); leader folds P - 1 peer tiles
//          from cb_recv (c_2) directly into DST[0].
// Phase 3: Optional exact fp32 sfpu_reduce<REDUCE_COL> + optional exact RNE bf16 rounding.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

#include "../common/rne_bf16.hpp"

static_assert(DST_ACCUM_MODE == 1, "lead_sum_2d requires fp32_dest_acc_en=True");

constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t ROWS = get_compile_time_arg_val(1);
constexpr uint32_t P = get_compile_time_arg_val(2);
constexpr uint32_t GX = get_compile_time_arg_val(3);
constexpr uint32_t NCORES = get_compile_time_arg_val(4);
constexpr uint32_t DO_REDUCE_COL = get_compile_time_arg_val(5);
constexpr uint32_t IN_IS_FP32 = get_compile_time_arg_val(6);
constexpr uint32_t OUT_IS_BF16 = get_compile_time_arg_val(7);
constexpr uint32_t RED_BATCH = 3;

constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
constexpr uint32_t cb_recv = tt::CBIndex::c_2;
constexpr uint32_t cb_out = tt::CBIndex::c_16;
constexpr uint32_t cb_loc = tt::CBIndex::c_17;

static FORCE_INLINE void fold_batch(uint32_t cb, uint32_t cnt, bool& has_acc) {
    cb_wait_front(cb, RED_BATCH);
    copy_tile_to_dst_init_short(cb);
    if (!has_acc) {
        for (uint32_t c = 0; c < cnt; ++c) {
            copy_tile(cb, c, c);
        }
        cb_pop_front(cb, RED_BATCH);
        if (cnt > 1) {
            add_binary_tile_init();
            for (uint32_t c = 1; c < cnt; ++c) {
                add_binary_tile(0, c, 0);
            }
        }
        has_acc = true;
    } else {
        for (uint32_t c = 0; c < cnt; ++c) {
            copy_tile(cb, c, 1 + c);
        }
        cb_pop_front(cb, RED_BATCH);
        add_binary_tile_init();
        for (uint32_t c = 0; c < cnt; ++c) {
            add_binary_tile(0, 1 + c, 0);
        }
    }
}

void kernel_main() {
    const uint32_t cid = get_absolute_logical_y() * GX + get_absolute_logical_x();
    uint32_t num_out, n0, n1, is_leader;
    if constexpr (P > 1) {
        constexpr uint32_t BASE_R = ROWS / P;
        constexpr uint32_t REM_R = ROWS % P;
        const uint32_t p_idx = cid % P;
        const uint32_t n_rows = BASE_R + (p_idx < REM_R ? 1u : 0u);
        n0 = (n_rows + 1u) >> 1;
        n1 = n_rows - n0;
        num_out = 1;
        is_leader = (p_idx == 0) ? 1u : 0u;
    } else {
        constexpr uint32_t BASE_T = T / NCORES;
        constexpr uint32_t REM_T = T % NCORES;
        num_out = BASE_T + (cid < REM_T ? 1u : 0u);
        n0 = (ROWS + 1u) >> 1;
        n1 = ROWS - n0;
        is_leader = 1;
    }

    if (num_out == 0) {
        return;
    }

    binary_op_init_common(cb_in0, cb_in0, cb_out);
    reconfig_data_format_srca(cb_in0);

    for (uint32_t ot = 0; ot < num_out; ++ot) {
        tile_regs_acquire();

        bool has_acc = false;
        uint32_t rem0 = n0;
        uint32_t rem1 = n1;
        while (rem0 > 0 || rem1 > 0) {
            if (rem0 > 0) {
                const uint32_t cnt0 = (rem0 < RED_BATCH) ? rem0 : RED_BATCH;
                fold_batch(cb_in0, cnt0, has_acc);
                rem0 -= cnt0;
            }
            if (rem1 > 0) {
                const uint32_t cnt1 = (rem1 < RED_BATCH) ? rem1 : RED_BATCH;
                fold_batch(cb_in1, cnt1, has_acc);
                rem1 -= cnt1;
            }
        }

        if constexpr (P > 1) {
            if (!is_leader) {
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_loc, 1);
                if constexpr (OUT_IS_BF16) {
                    pack_reconfig_data_format(cb_loc);
                }
                pack_tile(0, cb_loc);
                tile_regs_release();
                cb_push_back(cb_loc, 1);
                return;
            }

            cb_wait_front(cb_recv, P - 1);
            for (uint32_t k0 = 0; k0 < P - 1; k0 += RED_BATCH) {
                const uint32_t rem = (P - 1) - k0;
                const uint32_t cnt = (rem < RED_BATCH) ? rem : RED_BATCH;
                if (k0 == 0 && !IN_IS_FP32) {
                    copy_tile_to_dst_init_short_with_dt(cb_in0, cb_recv);
                } else {
                    copy_tile_to_dst_init_short(cb_recv);
                }
                for (uint32_t c = 0; c < cnt; ++c) {
                    copy_tile(cb_recv, k0 + c, 1 + c);
                }
                add_binary_tile_init();
                for (uint32_t c = 0; c < cnt; ++c) {
                    add_binary_tile(0, 1 + c, 0);
                }
            }
            cb_pop_front(cb_recv, P - 1);
        }

        if constexpr (DO_REDUCE_COL) {
            sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(0);
        }

        if constexpr (OUT_IS_BF16) {
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                ckernel::sfpu::rne_bf16_in_place<false>, 0, static_cast<int>(VectorMode::RC))));
        }

        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
}
