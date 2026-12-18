// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_gate_res forward compute (v2):
// Single-pass fused 23-bit minimax-exp+NR SFPU (gate_res_sfpu.hpp) replaces 5 serial SFPU passes
// (stock sigmoid_tile + mul + 2x add + RNE) with 1 pass for DUAL=1 and fused gate*h for DUAL=0.
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#include "../genq/genq_split.h"
#include "gate_res_sfpu.hpp"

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
    if constexpr (USE_SIGMOID) {
        gr_sfpu_init();
    }
    if constexpr (BCAST_G) {
        cb_wait_front(cb_ones, 1);
    }

    uint32_t col = (MASKED || BCAST_G) ? (first_tile % Wt) : 0;
    uint32_t cb_pos = 0;
    bool need_mask = (MASKED != 0);

    for (uint32_t i = 0; i < num_tiles; ) {
        uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        if constexpr (MASKED || BCAST_G) {
            const uint32_t row_rem = Wt - col;
            if (n > row_rem) {
                n = row_rem;
            }
            const uint32_t ring_rem = (2 * GRAN) - cb_pos;
            if (n > ring_rem) {
                n = ring_rem;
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
            if constexpr (!USE_SIGMOID && !MASKED && !BCAST_G) {
                // Fast 2-tile FPU h*g + 2-row-pipelined SFPU add+RNE (bit-exact with fp32 mul+add).
                for (uint32_t j = 0; j < n; j += 2) {
                    const uint32_t m = (n - j >= 2) ? 2 : 1;
                    tile_regs_acquire();
                    reconfig_data_format(cb_h, cb_g);
                    mul_tiles_init(cb_h, cb_g);
                    for (uint32_t t = 0; t < m; ++t) {
                        mul_tiles(cb_h, cb_g, j + t, j + t, t);
                    }
                    reconfig_data_format_srca(cb_x);
                    copy_tile_to_dst_init_short(cb_x);
                    for (uint32_t t = 0; t < m; ++t) {
                        copy_tile(cb_x, j + t, 2 + t);
                    }
                    for (uint32_t t = 0; t < m; ++t) {
                        gr_add_dual_tile<2>(t);
                    }
                    tile_regs_commit();

                    tile_regs_wait();
                    pack_reconfig_data_format(cb_y);
                    for (uint32_t t = 0; t < m; ++t) {
                        pack_tile(2 + t, cb_y);
                    }
                    pack_reconfig_data_format(cb_lo);
                    for (uint32_t t = 0; t < m; ++t) {
                        pack_tile(t, cb_lo);
                    }
                    tile_regs_release();
                }
            } else {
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
                    if constexpr (MASKED) {
                        reconfig_data_format(cb_h, cb_m);
                        mul_bcast_cols_init_short(cb_h, cb_m);
                        mul_tiles_bcast_cols(cb_h, cb_m, j, 0, 1);
                    } else {
                        reconfig_data_format_srca(cb_h);
                        copy_tile_to_dst_init_short(cb_h);
                        copy_tile(cb_h, j, 1);
                    }
                    reconfig_data_format_srca(cb_x);
                    copy_tile_to_dst_init_short(cb_x);
                    copy_tile(cb_x, j, 2);  // DST 2 = x (fp32 exact)

                    // Single fused SFPU pass: y = x + h * phi(g) -> DST 2 (fp32), DST 0 (RNE bf16)
                    gr_fwd_dual_tile<USE_SIGMOID != 0>(0);
                    tile_regs_commit();

                    tile_regs_wait();
                    pack_reconfig_data_format(cb_y);
                    pack_tile(2, cb_y);
                    pack_reconfig_data_format(cb_lo);
                    pack_tile(0, cb_lo);
                    tile_regs_release();
                }
            }
        } else {
            // 2-tile DEST batching: DST[0..m-1] holds g -> u -> y, DST[2..2+m-1] holds h(*m) then x.
            pack_reconfig_data_format(cb_y);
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
                for (uint32_t t = 0; t < m; ++t) {
                    gr_fwd_gate_mul_tile<USE_SIGMOID != 0, 2, (!HAS_RES && RNE_Y), (HAS_RES != 0)>(t);
                }
                if constexpr (HAS_RES) {
                    reconfig_data_format_srca(cb_x);
                    copy_tile_to_dst_init_short(cb_x);
                    for (uint32_t t = 0; t < m; ++t) {
                        copy_tile(cb_x, j + t, 2 + t);
                    }
                    for (uint32_t t = 0; t < m; ++t) {
                        gr_add_tile<2, RNE_Y != 0>(t);
                    }
                }
                tile_regs_commit();

                tile_regs_wait();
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
            cb_pos += n;
            if (cb_pos == 2 * GRAN) {
                cb_pos = 0;
            }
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
