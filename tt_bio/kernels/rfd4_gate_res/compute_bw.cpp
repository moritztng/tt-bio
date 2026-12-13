// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_gate_res backward compute (v2):
// Replaces 9 serial SFPU passes + 7 SFPU program switches with 1 fused 23-bit minimax-exp+NR
// SFPU pass (gate_res_sfpu.hpp) for both BCAST_G=0 and BCAST_G=1.
#include <cstdint>

#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

#include "../common/rne_bf16.hpp"
#include "../genq/genq_split.h"
#include "gate_res_sfpu.hpp"

static_assert(DST_ACCUM_MODE == 1, "rfd4_gate_res backward requires 32-bit DEST (fp32_dest_acc_en)");

static inline void rne_bf16_init() {
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
}

static inline void rne_bf16_dst(uint32_t dst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        ckernel::sfpu::rne_bf16_in_place<false>, dst, static_cast<int>(VectorMode::RC))));
}

void kernel_main() {
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t DUAL_IN = get_compile_time_arg_val(1);
    constexpr uint32_t WRITE_DX = get_compile_time_arg_val(2);
    constexpr uint32_t USE_SIGMOID = get_compile_time_arg_val(3);
    constexpr uint32_t MASKED = get_compile_time_arg_val(4);
    constexpr uint32_t BCAST_G = get_compile_time_arg_val(5);
    constexpr uint32_t Wt = get_compile_time_arg_val(6);
    constexpr uint32_t Nt = get_compile_time_arg_val(7);

    constexpr uint32_t G = 8;
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    uint32_t first_unit = 0, num_units = 0;
    if constexpr (COMPACT) {
        const auto s = genq::slice<get_compile_time_arg_val(G + 1), get_compile_time_arg_val(G + 2),
                                   get_compile_time_arg_val(G + 3), get_compile_time_arg_val(G + 4),
                                   get_compile_time_arg_val(G + 5), get_compile_time_arg_val(G + 6),
                                   get_compile_time_arg_val(G + 7)>(
            get_absolute_logical_x(), get_absolute_logical_y());
        first_unit = s.first;
        num_units = s.num;
    } else {
        first_unit = get_arg_val<uint32_t>(0);
        num_units = get_arg_val<uint32_t>(1);
    }

    constexpr uint32_t cb_gy = 0;
    constexpr uint32_t cb_h = 1;
    constexpr uint32_t cb_g = 2;
    constexpr uint32_t cb_glo = 3;
    constexpr uint32_t cb_m = 4;
    constexpr uint32_t cb_ones = 5;
    constexpr uint32_t cb_dg_acc = 7;  // L1 fp32 running sum (BCAST_G, UnpackToDestFp32)
    constexpr uint32_t cb_dg_red = 8;  // L1 bf16 hi+lo pair (BCAST_G, Default unpack for REDUCE_COL)
    constexpr uint32_t cb_dh = 16;
    constexpr uint32_t cb_dg = 17;
    constexpr uint32_t cb_dx = 18;

    binary_op_init_common(cb_gy, cb_g, cb_dh);
    if constexpr (USE_SIGMOID) {
        gr_sfpu_init();
    }
    if constexpr (MASKED || BCAST_G) {
        cb_wait_front(cb_ones, 1);
    }

    if constexpr (BCAST_G) {
        for (uint32_t c = 0; c < num_units; ++c) {
            cb_wait_front(cb_g, 1);
            for (uint32_t nt = 0; nt < Nt; ++nt) {
                cb_wait_front(cb_gy, 1);
                cb_wait_front(cb_h, 1);
                if constexpr (DUAL_IN) {
                    cb_wait_front(cb_glo, 1);
                }
                if constexpr (MASKED) {
                    cb_wait_front(cb_m, 1);
                }
                if (nt > 0) {
                    cb_wait_front(cb_dg_acc, 1);
                }
                cb_reserve_back(cb_dh, 1);
                cb_reserve_back(cb_dg_acc, 1);
                if constexpr (WRITE_DX) {
                    cb_reserve_back(cb_dx, 1);
                }

                tile_regs_acquire();
                reconfig_data_format_srca(cb_gy);
                copy_tile_to_dst_init_short(cb_gy);
                copy_tile(cb_gy, 0, 0);  // DST 0 = gy
                if constexpr (DUAL_IN) {
                    reconfig_data_format_srca(cb_glo);
                    copy_tile_to_dst_init_short(cb_glo);
                    copy_tile(cb_glo, 0, 1);  // DST 1 = glo
                    gr_add_tile<1, false>(0);  // DST 0 = d = gy + glo (exact fp32!)
                }
                if constexpr (MASKED) {
                    reconfig_data_format(cb_ones, cb_m);
                    mul_bcast_cols_init_short(cb_ones, cb_m);
                    mul_tiles_bcast_cols(cb_ones, cb_m, 0, 0, 2);
                    gr_mul_to_c_tile<2, 1>(0);  // DST 1 = dm = d * mask
                }
                reconfig_data_format(cb_ones, cb_g);
                mul_bcast_rows_init_short(cb_ones, cb_g);
                mul_tiles_bcast_rows(cb_ones, cb_g, 0, 0, 3);  // DST 3 = row0(g)
                reconfig_data_format_srca(cb_h);
                copy_tile_to_dst_init_short(cb_h);
                copy_tile(cb_h, 0, 2);  // DST 2 = h

                constexpr uint32_t DM_DST = MASKED ? 1 : 0;
                gr_bw_tile<USE_SIGMOID != 0, DM_DST, false>(0);  // DST 1 = dh (RNE bf16), DST 2 = dg (fp32)

                if (nt > 0) {
                    reconfig_data_format_srca(cb_dg_acc);
                    copy_tile_to_dst_init_short(cb_dg_acc);
                    copy_tile(cb_dg_acc, 0, 3);
                    gr_add_tile<1, false>(2);  // DST 2 += DST 3 (running fp32 sum)
                }
                tile_regs_commit();

                tile_regs_wait();
                if constexpr (WRITE_DX) {
                    pack_reconfig_data_format(cb_dx);
                    pack_tile(0, cb_dx);
                }
                pack_reconfig_data_format(cb_dh);
                pack_tile(1, cb_dh);
                pack_reconfig_data_format(cb_dg_acc);
                pack_tile(2, cb_dg_acc);
                tile_regs_release();

                if (nt > 0) {
                    cb_pop_front(cb_dg_acc, 1);
                }
                cb_push_back(cb_dg_acc, 1);
                cb_pop_front(cb_gy, 1);
                cb_pop_front(cb_h, 1);
                if constexpr (DUAL_IN) {
                    cb_pop_front(cb_glo, 1);
                }
                if constexpr (MASKED) {
                    cb_pop_front(cb_m, 1);
                }
                if constexpr (WRITE_DX) {
                    cb_push_back(cb_dx, 1);
                }
                cb_push_back(cb_dh, 1);
            }
            cb_pop_front(cb_g, 1);

            // Split exact fp32 cb_dg_acc into hi + lo bf16 tiles (~16-bit mantissa) for REDUCE_COL.
            cb_wait_front(cb_dg_acc, 1);
            cb_reserve_back(cb_dg_red, 2);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_dg_acc);
            copy_tile_to_dst_init_short(cb_dg_acc);
            copy_tile(cb_dg_acc, 0, 0);
            copy_tile(cb_dg_acc, 0, 1);
            rne_bf16_init();
            rne_bf16_dst(1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            rne_bf16_init();
            rne_bf16_dst(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_dg_red);
            pack_tile(1, cb_dg_red);
            pack_tile(0, cb_dg_red);
            tile_regs_release();
            cb_pop_front(cb_dg_acc, 1);
            cb_push_back(cb_dg_red, 2);

            // Reduce 32 rows of (hi + lo) into row 0 -> cb_dg
            cb_wait_front(cb_dg_red, 2);
            cb_reserve_back(cb_dg, 1);
            reconfig_data_format(cb_dg_red, cb_ones);
            pack_reconfig_data_format(cb_dg);
            tile_regs_acquire();
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_dg_red, cb_ones, cb_dg);
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_dg_red, cb_ones, 0, 0, 0);
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_dg_red, cb_ones, 1, 0, 0);
            reduce_uninit<true>();
            rne_bf16_init();
            rne_bf16_dst(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_dg);
            tile_regs_release();
            cb_pop_front(cb_dg_red, 2);
            cb_push_back(cb_dg, 1);
            if constexpr (USE_SIGMOID) {
                gr_sfpu_init();  // restore prgm consts after reduce/rne
            }
        }
    } else {
        uint32_t col = MASKED ? (first_unit % Wt) : 0;
        uint32_t cb_pos = 0;
        bool need_mask = (MASKED != 0);

        for (uint32_t i = 0; i < num_units; ) {
            uint32_t n = (num_units - i < GRAN) ? (num_units - i) : GRAN;
            if constexpr (MASKED) {
                const uint32_t row_rem = Wt - col;
                if (n > row_rem) {
                    n = row_rem;
                }
                const uint32_t ring_rem = (2 * GRAN) - cb_pos;
                if (n > ring_rem) {
                    n = ring_rem;
                }
                if (need_mask) {
                    cb_wait_front(cb_m, 1);
                    need_mask = false;
                }
            }
            cb_wait_front(cb_gy, n);
            cb_wait_front(cb_h, n);
            cb_wait_front(cb_g, n);
            if constexpr (DUAL_IN) {
                cb_wait_front(cb_glo, n);
            }

            cb_reserve_back(cb_dh, n);
            cb_reserve_back(cb_dg, n);
            if constexpr (WRITE_DX) {
                cb_reserve_back(cb_dx, n);
            }

            for (uint32_t j = 0; j < n; ++j) {
                tile_regs_acquire();
                reconfig_data_format_srca(cb_gy);
                copy_tile_to_dst_init_short(cb_gy);
                copy_tile(cb_gy, j, 0);  // DST 0 = gy
                if constexpr (DUAL_IN) {
                    reconfig_data_format_srca(cb_glo);
                    copy_tile_to_dst_init_short(cb_glo);
                    copy_tile(cb_glo, j, 1);  // DST 1 = glo
                    gr_add_tile<1, false>(0);  // DST 0 = dx = gy + glo (exact fp32!)
                }
                if constexpr (MASKED) {
                    reconfig_data_format(cb_ones, cb_m);
                    mul_bcast_cols_init_short(cb_ones, cb_m);
                    mul_tiles_bcast_cols(cb_ones, cb_m, 0, 0, 3);  // fresh zeroed DST 3 = mask
                    gr_mul_to_c_tile<3, 1>(0);  // DST 1 = dm = d * mask (DST 0 = dx preserved!)
                }
                reconfig_data_format_srca(cb_h);
                copy_tile_to_dst_init_short(cb_h);
                copy_tile(cb_h, j, 2);  // DST 2 = h
                // cb_h and cb_g are both bf16 -> skip redundant reconfig/init!
                copy_tile(cb_g, j, 3);  // DST 3 = g (overwrites mask cleanly)

                constexpr uint32_t DM_DST = MASKED ? 1 : 0;
                gr_bw_tile<USE_SIGMOID != 0, DM_DST, true>(0);  // DST 1 = dh (RNE bf16), DST 2 = dg (RNE bf16)
                tile_regs_commit();

                tile_regs_wait();
                if constexpr (WRITE_DX) {
                    pack_reconfig_data_format(cb_dx);
                    pack_tile(0, cb_dx);
                }
                pack_reconfig_data_format(cb_dh);
                pack_tile(1, cb_dh);
                // cb_dh and cb_dg are both bf16 -> skip redundant pack_reconfig!
                pack_tile(2, cb_dg);
                tile_regs_release();
            }

            cb_pop_front(cb_gy, n);
            cb_pop_front(cb_h, n);
            cb_pop_front(cb_g, n);
            if constexpr (DUAL_IN) {
                cb_pop_front(cb_glo, n);
            }
            if constexpr (WRITE_DX) {
                cb_push_back(cb_dx, n);
            }
            cb_push_back(cb_dh, n);
            cb_push_back(cb_dg, n);

            i += n;
            if constexpr (MASKED) {
                cb_pos += n;
                if (cb_pos == 2 * GRAN) {
                    cb_pos = 0;
                }
                col += n;
                if (col == Wt || i == num_units) {
                    cb_pop_front(cb_m, 1);
                    need_mask = true;
                    if (col == Wt) {
                        col = 0;
                    }
                }
            }
        }
    }

    if constexpr (MASKED || BCAST_G) {
        cb_pop_front(cb_ones, 1);
    }
}
