// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_gate_res forward compute (tt_bio/rfd4/gate_res_fused.py):
// Computes in fp32 DEST:
//   u  = h * (USE_SIGMOID ? sigmoid(g) : g) * (MASKED ? col0(mask) : 1)
//   y  = HAS_RES ? (x + u) : u       (with exact SFPU RNE when RNE_Y=1)
//   lo = round_rne_bf16(y)           (when DUAL=1, i.e. fp32 residual + bf16 copy)
// Uses 2-tile DEST batching when DUAL=0, 1-tile when DUAL=1 (3 DEST slots/tile).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#include "../common/rne_bf16.hpp"
#include "../genq/genq_split.h"

static_assert(DST_ACCUM_MODE == 1, "rfd4_gate_res forward requires 32-bit DEST (fp32_dest_acc_en)");

void kernel_main() {
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_RES = get_compile_time_arg_val(1);
    constexpr uint32_t DUAL = get_compile_time_arg_val(2);
    constexpr uint32_t USE_SIGMOID = get_compile_time_arg_val(3);
    constexpr uint32_t MASKED = get_compile_time_arg_val(4);
    constexpr uint32_t BCAST_G = get_compile_time_arg_val(5);
    constexpr uint32_t RNE_Y = get_compile_time_arg_val(6);
    constexpr uint32_t Wt = get_compile_time_arg_val(7);

    constexpr uint32_t G = 8;
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    uint32_t first_tile = 0, num_tiles = 0;
    if constexpr (COMPACT) {
        const auto s = genq::slice<get_compile_time_arg_val(G + 1), get_compile_time_arg_val(G + 2),
                                   get_compile_time_arg_val(G + 3), get_compile_time_arg_val(G + 4),
                                   get_compile_time_arg_val(G + 5), get_compile_time_arg_val(G + 6),
                                   get_compile_time_arg_val(G + 7)>(
            get_absolute_logical_x(), get_absolute_logical_y());
        first_tile = s.first;
        num_tiles = s.num;
    } else {
        first_tile = get_arg_val<uint32_t>(0);
        num_tiles = get_arg_val<uint32_t>(1);
    }

    constexpr uint32_t cb_h = 0;
    constexpr uint32_t cb_g = 1;
    constexpr uint32_t cb_x = 2;
    constexpr uint32_t cb_m = 3;
    constexpr uint32_t cb_ones = 4;
    constexpr uint32_t cb_y = 16;
    constexpr uint32_t cb_lo = 17;

    binary_op_init_common(cb_h, cb_g, cb_y);
    if constexpr (BCAST_G) {
        cb_wait_front(cb_ones, 1);
    }

    uint32_t col = (MASKED || BCAST_G) ? (first_tile % Wt) : 0;
    bool need_mask = (MASKED != 0);

    for (uint32_t i = 0; i < num_tiles; ) {
        uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        if constexpr (MASKED || BCAST_G) {
            const uint32_t row_rem = Wt - col;
            if (n > row_rem) {
                n = row_rem;
            }
        }

        if constexpr (MASKED) {
            if (need_mask) {
                cb_wait_front(cb_m, 1);
                need_mask = false;
            }
        }
        cb_wait_front(cb_h, n);
        cb_wait_front(cb_g, n);
        if constexpr (HAS_RES) {
            cb_wait_front(cb_x, n);
        }
        cb_reserve_back(cb_y, n);
        if constexpr (DUAL) {
            cb_reserve_back(cb_lo, n);
        }

        if constexpr (DUAL) {
            for (uint32_t j = 0; j < n; ++j) {
                tile_regs_acquire();
                if constexpr (BCAST_G) {
                    reconfig_data_format(cb_ones, cb_g);
                    mul_bcast_rows_init_short(cb_ones, cb_g);
                    mul_tiles_bcast_rows(cb_ones, cb_g, 0, j, 0);
                } else {
                    reconfig_data_format_srca(cb_g);
                    copy_tile_to_dst_init_short(cb_g);
                    copy_tile(cb_g, j, 0);
                }
                if constexpr (USE_SIGMOID) {
                    sigmoid_tile_init();
                    sigmoid_tile(0);
                }
                if constexpr (MASKED) {
                    reconfig_data_format(cb_h, cb_m);
                    mul_bcast_cols_init_short(cb_h, cb_m);
                    mul_tiles_bcast_cols(cb_h, cb_m, j, 0, 1);
                } else {
                    reconfig_data_format_srca(cb_h);
                    copy_tile_to_dst_init_short(cb_h);
                    copy_tile(cb_h, j, 1);
                }
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);  // DST 0 = u
                reconfig_data_format_srca(cb_x);
                copy_tile_to_dst_init_short(cb_x);
                copy_tile(cb_x, j, 1);  // DST 1 = x (fp32 exact)
                add_binary_tile_init();
                add_binary_tile(1, 0, 2);  // DST 2 = y (fp32 exact)
                add_binary_tile(1, 0, 0);  // DST 0 = y -> rounded to RNE bf16 below
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                    ckernel::sfpu::rne_bf16_in_place<false>, 0,
                    static_cast<int>(VectorMode::RC))));
                tile_regs_commit();

                tile_regs_wait();
                pack_reconfig_data_format(cb_y);
                pack_tile(2, cb_y);
                pack_reconfig_data_format(cb_lo);
                pack_tile(0, cb_lo);
                tile_regs_release();
            }
        } else {
            // 2-tile DEST batching: DST[0..m-1] holds g -> u -> y, DST[2..2+m-1] holds h(*m) then x.
            for (uint32_t j = 0; j < n; j += 2) {
                const uint32_t m = (n - j >= 2) ? 2 : 1;
                tile_regs_acquire();
                if constexpr (BCAST_G) {
                    reconfig_data_format(cb_ones, cb_g);
                    mul_bcast_rows_init_short(cb_ones, cb_g);
                    for (uint32_t t = 0; t < m; ++t) {
                        mul_tiles_bcast_rows(cb_ones, cb_g, 0, j + t, t);
                    }
                } else {
                    reconfig_data_format_srca(cb_g);
                    copy_tile_to_dst_init_short(cb_g);
                    for (uint32_t t = 0; t < m; ++t) {
                        copy_tile(cb_g, j + t, t);
                    }
                }
                if constexpr (USE_SIGMOID) {
                    sigmoid_tile_init();
                    for (uint32_t t = 0; t < m; ++t) {
                        sigmoid_tile(t);
                    }
                }
                if constexpr (MASKED) {
                    reconfig_data_format(cb_h, cb_m);
                    mul_bcast_cols_init_short(cb_h, cb_m);
                    for (uint32_t t = 0; t < m; ++t) {
                        mul_tiles_bcast_cols(cb_h, cb_m, j + t, 0, 2 + t);
                    }
                } else {
                    reconfig_data_format_srca(cb_h);
                    copy_tile_to_dst_init_short(cb_h);
                    for (uint32_t t = 0; t < m; ++t) {
                        copy_tile(cb_h, j + t, 2 + t);
                    }
                }
                mul_binary_tile_init();
                for (uint32_t t = 0; t < m; ++t) {
                    mul_binary_tile(t, 2 + t, t);
                }
                if constexpr (HAS_RES) {
                    reconfig_data_format_srca(cb_x);
                    copy_tile_to_dst_init_short(cb_x);
                    for (uint32_t t = 0; t < m; ++t) {
                        copy_tile(cb_x, j + t, 2 + t);
                    }
                    add_binary_tile_init();
                    for (uint32_t t = 0; t < m; ++t) {
                        add_binary_tile(2 + t, t, t);
                    }
                }
                if constexpr (RNE_Y) {
                    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
                    for (uint32_t t = 0; t < m; ++t) {
                        MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                            ckernel::sfpu::rne_bf16_in_place<false>, t,
                            static_cast<int>(VectorMode::RC))));
                    }
                }
                tile_regs_commit();

                tile_regs_wait();
                pack_reconfig_data_format(cb_y);
                for (uint32_t t = 0; t < m; ++t) {
                    pack_tile(t, cb_y);
                }
                tile_regs_release();
            }
        }

        cb_pop_front(cb_h, n);
        cb_pop_front(cb_g, n);
        if constexpr (HAS_RES) {
            cb_pop_front(cb_x, n);
        }
        cb_push_back(cb_y, n);
        if constexpr (DUAL) {
            cb_push_back(cb_lo, n);
        }

        i += n;
        if constexpr (MASKED || BCAST_G) {
            col += n;
            if (col == Wt || i == num_tiles) {
                if constexpr (MASKED) {
                    cb_pop_front(cb_m, 1);
                    need_mask = true;
                }
                if (col == Wt) {
                    col = 0;
                }
            }
        }
    }
    if constexpr (BCAST_G) {
        cb_pop_front(cb_ones, 1);
    }
}
