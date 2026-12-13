// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_recycle: a recycle's pair input in one pass over the pair tensor,
//   out[b, i, j, :] = rne_bf16(init[b, i, j, :] + (z[b, i, j, :] @ W') * rsqrt(mean_c z[b, i, j, c]^2 + eps)),
// W' = diag(norm weight) @ projection, folded by the host. It replaces rms_norm, the projection and rne_add, which
// each cross DRAM with a pair-sized tensor. The norm is a per-(i, j) scale, so it follows the projection
// (pair_bias_rms does the same). Per unit (one row i, 32 columns j; a tile is [j x c]):
//   1. sq = z^2, packed bf16; S = sq @ ONES accumulated over the KT tiles, so every column of row j holds
//      sum_c z[j, c]^2; s = rsqrt(S / C + eps) packed once as a float32 tile (c_5, unpacked straight to DEST).
//   2. Out tiles two at a time in the float32 DEST: P = sum_c z[c] @ W'[c, co] in slots 0 and 1, s copied to slot 2,
//      P *= s on the SFPU, init copied to slots 2 and 3, the SFPU add (exact in float32, as rne_add's ADD_MODE 1),
//      then rounded to even in place so the pack to bfloat16 has no tie left to break.
// z, init and the output are each bfloat16 or bfloat8_b (the `pair_bfp8z` stream), read from their CBs' formats. A
// bfloat8_b output (PR_RNE 0) takes the float32 sum straight to the packer, which rounds it into its 16-value
// blocks: no bfloat16 rounding first, as outer_residual's OR_BFP8.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"

#include "../common/rne_bf16.hpp"

#ifndef PR_RNE
#define PR_RNE 1
#endif

static_assert(DST_ACCUM_MODE == 1, "pair_recycle needs a 32-bit DEST (fp32_dest_acc_en)");

constexpr uint32_t KT = get_compile_time_arg_val(0);
constexpr uint32_t INV_C = get_compile_time_arg_val(1);     // fp32 bits of 1 / C
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(2);  // fp32 bits of eps (EPS is an LLK macro)
constexpr uint32_t G = 2;                                   // out tiles per DEST acquire: P in 0..1, s / init in 2..3
constexpr uint32_t cb_w = 0, cb_z = 1, cb_one = 2, cb_i = 3, cb_sq = 4, cb_s = 5, cb_out = 16;

void kernel_main() {
    const uint32_t nunits = get_arg_val<uint32_t>(1);
    mm_init(cb_z, cb_w, cb_out, 0);
    cb_wait_front(cb_w, KT * KT);
    cb_wait_front(cb_one, 1);
    for (uint32_t u = 0; u < nunits; ++u) {
        cb_wait_front(cb_z, KT);
        cb_wait_front(cb_i, KT);
        // 1. squares, then the norm's scale
        reconfig_data_format(cb_z, cb_z);
        pack_reconfig_data_format(cb_out, cb_sq);
        mul_tiles_init(cb_z, cb_z);
        cb_reserve_back(cb_sq, KT);
        for (uint32_t t0 = 0; t0 < KT; t0 += 4) {
            const uint32_t m = KT - t0 < 4 ? KT - t0 : 4;
            tile_regs_acquire();
            for (uint32_t k = 0; k < m; ++k) {
                mul_tiles(cb_z, cb_z, t0 + k, t0 + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < m; ++k) {
                pack_tile(k, cb_sq);
            }
            tile_regs_release();
        }
        cb_push_back(cb_sq, KT);
        cb_wait_front(cb_sq, KT);
        tile_regs_acquire();
        reconfig_data_format(cb_one, cb_sq);
        mm_init_short(cb_sq, cb_one, 0);
        for (uint32_t c = 0; c < KT; ++c) {
            matmul_tiles(cb_sq, cb_one, c, 0, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_C);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_s, 1);
        pack_reconfig_data_format(cb_sq, cb_s);
        pack_tile(0, cb_s);
        pack_reconfig_data_format(cb_s, cb_out);
        tile_regs_release();
        cb_push_back(cb_s, 1);
        cb_wait_front(cb_s, 1);
        cb_pop_front(cb_sq, KT);
        // 2. projection, scale, residual, round
        cb_reserve_back(cb_out, KT);
        for (uint32_t co = 0; co < KT; co += G) {
            const uint32_t m = KT - co < G ? KT - co : G;
            tile_regs_acquire();
            reconfig_data_format(cb_w, cb_z);   // a matmul reads its second operand through srcA
            mm_init_short(cb_z, cb_w, 0);
            for (uint32_t t = 0; t < m; ++t) {
                for (uint32_t c = 0; c < KT; ++c) {
                    matmul_tiles(cb_z, cb_w, c, c * KT + co + t, t);
                }
            }
            copy_tile_to_dst_init_short_with_dt(cb_w, cb_s);   // srcA held W'
            copy_tile(cb_s, 0, G);
            mul_binary_tile_init();
            for (uint32_t t = 0; t < m; ++t) {
                mul_binary_tile(t, G, t);
            }
            copy_tile_to_dst_init_short_with_dt(cb_s, cb_i);
            for (uint32_t t = 0; t < m; ++t) {
                copy_tile(cb_i, co + t, G + t);
            }
            add_binary_tile_init();
            for (uint32_t t = 0; t < m; ++t) {
                add_binary_tile(t, G + t, t);
            }
#if PR_RNE
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
            for (uint32_t t = 0; t < m; ++t) {
                MATH((_llk_math_eltwise_unary_sfpu_params_<false>(ckernel::sfpu::rne_bf16_in_place<false>, t,
                                                                  static_cast<int>(VectorMode::RC))));
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < m; ++t) {
                pack_tile(t, cb_out);
            }
            tile_regs_release();
        }
        cb_push_back(cb_out, KT);
        cb_pop_front(cb_s, 1);
        cb_pop_front(cb_z, KT);
        cb_pop_front(cb_i, KT);
    }
}
