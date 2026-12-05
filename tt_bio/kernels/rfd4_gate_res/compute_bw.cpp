// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_gate_res backward compute (tt_bio/rfd4/gate_res_fused.py):
// Single-pass fp32-DEST backward (no L1 scratch pass):
//   d  = DUAL_IN ? (f32(gy) + f32(glo)) : f32(gy)
//   dx = d  (packed directly to cb_dx when WRITE_DX=1; host aliases dx = gy otherwise)
//   dm = MASKED ? (d * col0(mask)) : d
//   USE_SIGMOID=1: s = sigmoid(g); dh = dm * s; dg = dm * h * s * (1 - s)
//                  with s*(1-s) = 0.25 - (s - 0.5)^2 computed in-place in DST 3!
//   USE_SIGMOID=0: dh = dm * g;    dg = dm * h
// When BCAST_G=1 (g is [B, 1, D]), accumulates dg across Nt vertical tiles in fp32 L1,
// splits into hi+lo bf16 tiles (~16-bit mantissa), and reduces 32 rows into row 0 via REDUCE_COL.
#include <cstdint>

#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

#include "../common/rne_bf16.hpp"
#include "../genq/genq_split.h"

static_assert(DST_ACCUM_MODE == 1, "rfd4_gate_res backward requires 32-bit DEST (fp32_dest_acc_en)");

static constexpr uint32_t NEG_HALF_BITS = 0xBF000000u;  // -0.5f
static constexpr uint32_t QUARTER_BITS = 0x3E800000u;   // +0.25f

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

                // Single-pass DST layout:
                //   DST 0 = dx (exact fp32, never overwritten when WRITE_DX=1!)
                //   DST 1 = dm (when MASKED) -> dh (RNE bf16)
                //   DST 2 = h -> h*dm -> dg_tile -> dg_acc (exact fp32)
                //   DST 3 = mask (fresh zero) / row0(g) (fresh zero) -> s -> s*(1-s)
                tile_regs_acquire();
                reconfig_data_format_srca(cb_gy);
                copy_tile_to_dst_init_short(cb_gy);
                copy_tile(cb_gy, 0, 0);  // DST 0 = gy
                if constexpr (DUAL_IN) {
                    reconfig_data_format_srca(cb_glo);
                    copy_tile_to_dst_init_short(cb_glo);
                    copy_tile(cb_glo, 0, 1);  // DST 1 = glo
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);  // DST 0 = d = gy + glo (exact fp32!)
                }
                if constexpr (MASKED) {
                    // Fresh zeroed DST 2 holds mask (never collides with DST 3 for row0(g)!).
                    reconfig_data_format(cb_ones, cb_m);
                    mul_bcast_cols_init_short(cb_ones, cb_m);
                    mul_tiles_bcast_cols(cb_ones, cb_m, 0, 0, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 2, 1);  // DST 1 = dm = d * mask
                }
                // Fresh zeroed DST 3 holds row0(g).
                reconfig_data_format(cb_ones, cb_g);
                mul_bcast_rows_init_short(cb_ones, cb_g);
                mul_tiles_bcast_rows(cb_ones, cb_g, 0, 0, 3);  // DST 3 = row0(g)
                reconfig_data_format_srca(cb_h);
                copy_tile_to_dst_init_short(cb_h);
                copy_tile(cb_h, 0, 2);  // DST 2 = h (overwrites mask cleanly)

                constexpr uint32_t DM_DST = MASKED ? 1 : 0;
                if constexpr (USE_SIGMOID) {
                    sigmoid_tile_init();
                    sigmoid_tile(3);  // DST 3 = s
                    mul_binary_tile_init();
                    mul_binary_tile(2, DM_DST, 2);  // DST 2 = h * dm
                    mul_binary_tile(DM_DST, 3, 1);  // DST 1 = dh = dm * s
                    binop_with_scalar_tile_init();
                    add_unary_tile(3, NEG_HALF_BITS);  // DST 3 = s - 0.5
                    mul_binary_tile_init();
                    mul_binary_tile(3, 3, 3);          // DST 3 = (s - 0.5)^2
                    binop_with_scalar_tile_init();
                    rsub_unary_tile(3, QUARTER_BITS);  // DST 3 = 0.25 - (s - 0.5)^2 = s*(1-s)
                    mul_binary_tile_init();
                    mul_binary_tile(2, 3, 2);          // DST 2 = dg_tile
                } else {
                    mul_binary_tile_init();
                    mul_binary_tile(2, DM_DST, 2);  // DST 2 = dg_tile = h * dm
                    mul_binary_tile(DM_DST, 3, 1);  // DST 1 = dh = dm * g
                }

                rne_bf16_init();
                rne_bf16_dst(1);  // exact RNE bf16 for dh

                if (nt > 0) {
                    // Use DST 3 (now free!) to load running fp32 sum without clobbering DST 0 (dx)!
                    reconfig_data_format_srca(cb_dg_acc);
                    copy_tile_to_dst_init_short(cb_dg_acc);
                    copy_tile(cb_dg_acc, 0, 3);
                    add_binary_tile_init();
                    add_binary_tile(2, 3, 2);  // DST 2 = running fp32 sum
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

            // Split exact fp32 cb_dg_acc into hi + lo bf16 tiles (~16-bit mantissa) so REDUCE_COL
            // accumulates both into fp32 DEST without bf16 SrcA truncation loss!
            cb_wait_front(cb_dg_acc, 1);
            cb_reserve_back(cb_dg_red, 2);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_dg_acc);
            copy_tile_to_dst_init_short(cb_dg_acc);
            copy_tile(cb_dg_acc, 0, 0);  // DST 0 = exact fp32 S
            copy_tile(cb_dg_acc, 0, 1);  // DST 1 = exact fp32 S -> hi
            rne_bf16_init();
            rne_bf16_dst(1);             // DST 1 = hi = rne_bf16(S)
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);    // DST 0 = lo = S - hi
            rne_bf16_init();
            rne_bf16_dst(0);             // DST 0 = rne_bf16(lo)
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_dg_red);
            pack_tile(1, cb_dg_red);     // tile 0 = hi
            pack_tile(0, cb_dg_red);     // tile 1 = lo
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
        }
    } else {
        uint32_t col = MASKED ? (first_unit % Wt) : 0;
        bool need_mask = (MASKED != 0);

        for (uint32_t i = 0; i < num_units; ) {
            uint32_t n = (num_units - i < GRAN) ? (num_units - i) : GRAN;
            if constexpr (MASKED) {
                const uint32_t row_rem = Wt - col;
                if (n > row_rem) {
                    n = row_rem;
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

            // Single-pass per-tile loop: computes dx (DST 0), dh (DST 1), dg (DST 2) in ONE acquire!
            for (uint32_t j = 0; j < n; ++j) {
                tile_regs_acquire();
                reconfig_data_format_srca(cb_gy);
                copy_tile_to_dst_init_short(cb_gy);
                copy_tile(cb_gy, j, 0);  // DST 0 = gy
                if constexpr (DUAL_IN) {
                    reconfig_data_format_srca(cb_glo);
                    copy_tile_to_dst_init_short(cb_glo);
                    copy_tile(cb_glo, j, 1);  // DST 1 = glo
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);  // DST 0 = dx = gy + glo (exact fp32!)
                }
                if constexpr (MASKED) {
                    reconfig_data_format(cb_ones, cb_m);
                    mul_bcast_cols_init_short(cb_ones, cb_m);
                    mul_tiles_bcast_cols(cb_ones, cb_m, 0, 0, 3);  // fresh zeroed DST 3 = mask
                    mul_binary_tile_init();
                    mul_binary_tile(0, 3, 1);  // DST 1 = dm = d * mask (DST 0 = dx preserved!)
                }
                reconfig_data_format_srca(cb_h);
                copy_tile_to_dst_init_short(cb_h);
                copy_tile(cb_h, j, 2);  // DST 2 = h
                reconfig_data_format_srca(cb_g);
                copy_tile_to_dst_init_short(cb_g);
                copy_tile(cb_g, j, 3);  // DST 3 = g (overwrites mask cleanly)

                constexpr uint32_t DM_DST = MASKED ? 1 : 0;
                if constexpr (USE_SIGMOID) {
                    sigmoid_tile_init();
                    sigmoid_tile(3);  // DST 3 = s
                    mul_binary_tile_init();
                    mul_binary_tile(2, DM_DST, 2);  // DST 2 = h * dm
                    mul_binary_tile(DM_DST, 3, 1);  // DST 1 = dh = dm * s
                    binop_with_scalar_tile_init();
                    add_unary_tile(3, NEG_HALF_BITS);  // DST 3 = s - 0.5
                    mul_binary_tile_init();
                    mul_binary_tile(3, 3, 3);          // DST 3 = (s - 0.5)^2
                    binop_with_scalar_tile_init();
                    rsub_unary_tile(3, QUARTER_BITS);  // DST 3 = 0.25 - (s - 0.5)^2 = s*(1-s)
                    mul_binary_tile_init();
                    mul_binary_tile(2, 3, 2);          // DST 2 = dg = h * dm * s * (1 - s)
                } else {
                    mul_binary_tile_init();
                    mul_binary_tile(2, DM_DST, 2);  // DST 2 = dg = h * dm
                    mul_binary_tile(DM_DST, 3, 1);  // DST 1 = dh = dm * g
                }

                rne_bf16_init();
                rne_bf16_dst(1);
                rne_bf16_dst(2);
                tile_regs_commit();

                tile_regs_wait();
                if constexpr (WRITE_DX) {
                    pack_reconfig_data_format(cb_dx);
                    pack_tile(0, cb_dx);
                }
                pack_reconfig_data_format(cb_dh);
                pack_tile(1, cb_dh);
                pack_reconfig_data_format(cb_dg);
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
