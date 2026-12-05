// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// group_biases_bw single-pass compute:
//   For each row i in each unit (b, ib, jb, sr):
//     1. R[j,:] = rsqrt(mean_c(Z[j,c]^2) + eps),  R2C[j,:] = R^2 / C   (exact fp32)
//     2. GT = G_hj^T;  GR = GT * R;  GRT = GR^T
//     3. P = Z @ W;  beta[j,:] = R2C * sum_h(GR[j,h] * P[j,h])         (exact fp32 via hi+lo)
//     4. If NEED_DZ: dzb[:, c] = rne_bf16((GR @ W^T)[:, c] - beta * Z[:, c]) -> cb_dz
//     5. If NEED_DW: dW^T[:, c] += (GR^T @ Z)[:, c]                    (fp32 L1 accumulator)
//   After all units:
//     If NEED_DW: 2-level in-kernel L1 reduction of dW^T -> RNE bf16 -> transpose_wh ONCE -> cb_dw_out.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_wh.h"
#include "rne_helper.hpp"

static_assert(DST_ACCUM_MODE == 1, "group_biases_bw requires fp32_dest_acc_en");

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t INV_C = get_compile_time_arg_val(1);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(2);
    constexpr uint32_t SPLIT_R = get_compile_time_arg_val(3);
    constexpr uint32_t R_PER = 32 / SPLIT_R;

    const uint32_t nunits = get_arg_val<uint32_t>(1);
    const uint32_t l1_count = get_arg_val<uint32_t>(2);   // >0 if this core reduces L1
    const uint32_t l2_count = get_arg_val<uint32_t>(3);   // >0 if this core reduces L2 and writes dW[c]

    constexpr uint32_t cb_w = 0;         // KT bf16 tiles (W)
    constexpr uint32_t cb_z = 1;         // 2*KT bf16 tiles (Z stream)
    constexpr uint32_t cb_one = 2;       // 1 bf16 tile (1.0f)
    constexpr uint32_t cb_ghj = 3;       // 2 bf16 tiles (G_hj stream)
    constexpr uint32_t cb_wt = 5;        // KT bf16 tiles (W^T)
    constexpr uint32_t cb_sq = 6;        // KT bf16 tiles (Z^2)
    constexpr uint32_t cb_r = 7;         // 1 fp32 tile (R)
    constexpr uint32_t cb_r2c = 8;       // 1 fp32 tile (R^2 / C)
    constexpr uint32_t cb_gr_f32 = 9;    // 1 fp32 tile (GR)
    constexpr uint32_t cb_gr = 10;       // 1 bf16 tile (GR)
    constexpr uint32_t cb_grt = 11;      // 1 bf16 tile (GR^T)
    constexpr uint32_t cb_gp_hl = 12;    // 2 bf16 tiles (hi+lo of GR*P)
    constexpr uint32_t cb_beta = 13;     // 1 fp32 tile (beta)
    constexpr uint32_t cb_dwt = 14;      // KT + 1 fp32 tiles (FIFO running dW^T)
    constexpr uint32_t cb_dw_bf = 15;    // 1 bf16 tile (pre-transpose dW^T[c])
    constexpr uint32_t cb_dz = 16;       // 2*KT bf16 tiles (output dzb)
    constexpr uint32_t cb_dwt_out = 17;  // KT fp32 tiles (final local dW^T -> writer)
    constexpr uint32_t cb_recv1 = 18;    // max_grp fp32 tiles (L1 peer recv -> compute)
    constexpr uint32_t cb_l1_out = 19;   // 1 fp32 tile (L1 reduced tile -> writer)
    constexpr uint32_t cb_recv2 = 20;    // n_grp fp32 tiles (L2 peer recv -> compute)
    constexpr uint32_t cb_dw_out = 21;   // 1 bf16 tile (final transposed dW[c] -> writer)

    mm_init(cb_z, cb_w, cb_dz, 0);
    cb_wait_front(cb_w, KT);
    cb_wait_front(cb_one, 1);

#if NEED_DZ
    // Pre-transpose W [C, H_tot] -> W^T [32, C] ONCE.
    cb_reserve_back(cb_wt, KT);
    reconfig_data_format_srca(cb_w);
    transpose_wh_init_short(cb_w);
    pack_reconfig_data_format(cb_wt);
    for (uint32_t c = 0; c < KT; c += 4) {
        const uint32_t m = (KT - c < 4) ? (KT - c) : 4;
        tile_regs_acquire();
        for (uint32_t k = 0; k < m; ++k) {
            transpose_wh_tile(cb_w, c + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < m; ++k) {
            pack_tile(k, cb_wt);
        }
        tile_regs_release();
    }
    cb_push_back(cb_wt, KT);
    cb_wait_front(cb_wt, KT);
#endif

    const uint32_t total_rows = nunits * R_PER;

    for (uint32_t row_idx = 0; row_idx < total_rows; ++row_idx) {
        cb_wait_front(cb_ghj, 1);
        cb_wait_front(cb_z, KT);

        // --- 1. sq = Z^2, then R = rsqrt(mean(sq) + eps) and R2C = R^2 / C ---
        cb_reserve_back(cb_sq, KT);
        reconfig_data_format(cb_z, cb_z);
        mul_tiles_init(cb_z, cb_z);
        pack_reconfig_data_format(cb_sq);
        for (uint32_t c = 0; c < KT; c += 4) {
            const uint32_t m = (KT - c < 4) ? (KT - c) : 4;
            tile_regs_acquire();
            for (uint32_t k = 0; k < m; ++k) {
                mul_tiles(cb_z, cb_z, c + k, c + k, k);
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

        cb_reserve_back(cb_r, 1);
#if NEED_DZ
        cb_reserve_back(cb_r2c, 1);
#endif
        tile_regs_acquire();
        reconfig_data_format(cb_one, cb_sq);
        mm_init_short(cb_sq, cb_one, 0);
        for (uint32_t c = 0; c < KT; ++c) {
            matmul_tiles(cb_sq, cb_one, c, 0, 0);  // DST 0 = sum_c Z[j,c]^2 broadcast across cols
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_C);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);  // DST 0 = R[j, :]
#if NEED_DZ
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 1);  // DST 1 = R^2
        binop_with_scalar_tile_init();
        mul_unary_tile(1, INV_C);  // DST 1 = R^2 / C
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_r);
        pack_tile(0, cb_r);
#if NEED_DZ
        pack_reconfig_data_format(cb_r2c);
        pack_tile(1, cb_r2c);
#endif
        tile_regs_release();
        cb_pop_front(cb_sq, KT);
        cb_push_back(cb_r, 1);
#if NEED_DZ
        cb_push_back(cb_r2c, 1);
#endif

        // --- 2. GT = G_hj^T, GR = GT * R (fp32 + bf16), GRT = GR^T (bf16) ---
        cb_wait_front(cb_r, 1);
#if NEED_DZ
        cb_reserve_back(cb_gr_f32, 1);
#endif
        cb_reserve_back(cb_gr, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_ghj);
        transpose_wh_init_short(cb_ghj);
        transpose_wh_tile(cb_ghj, 0, 0);  // DST 0 = GT [J, H]
        reconfig_data_format_srca(cb_r);
        copy_tile_to_dst_init_short(cb_r);
        copy_tile(cb_r, 0, 1);            // DST 1 = R [J, :] (exact fp32)
        mul_binary_tile_init();
#if NEED_DZ
        mul_binary_tile(0, 1, 2);         // DST 2 = GR (exact fp32)
#endif
        mul_binary_tile(0, 1, 0);         // DST 0 = GR -> RNE bf16
        rne_bf16_init();
        rne_bf16_dst(0);
        tile_regs_commit();
        tile_regs_wait();
#if NEED_DZ
        pack_reconfig_data_format(cb_gr_f32);
        pack_tile(2, cb_gr_f32);
#endif
        pack_reconfig_data_format(cb_gr);
        pack_tile(0, cb_gr);
        tile_regs_release();
        cb_pop_front(cb_ghj, 1);
        cb_pop_front(cb_r, 1);
#if NEED_DZ
        cb_push_back(cb_gr_f32, 1);
#endif
        cb_push_back(cb_gr, 1);
        cb_wait_front(cb_gr, 1);

#if NEED_DW
        cb_reserve_back(cb_grt, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_gr);
        transpose_wh_init_short(cb_gr);
        transpose_wh_tile(cb_gr, 0, 0);  // DST 0 = GR^T [H, J]
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_grt);
        pack_tile(0, cb_grt);
        tile_regs_release();
        cb_push_back(cb_grt, 1);
        cb_wait_front(cb_grt, 1);
#endif

#if NEED_DZ
        // --- 3. P = Z @ W, GP = GR * P, beta = R2C * sum_h(GP) (exact fp32 via hi+lo) ---
        cb_wait_front(cb_gr_f32, 1);
        cb_reserve_back(cb_gp_hl, 2);
        tile_regs_acquire();
        reconfig_data_format(cb_w, cb_z);
        mm_init_short(cb_z, cb_w, 0);
        for (uint32_t c = 0; c < KT; ++c) {
            matmul_tiles(cb_z, cb_w, c, c, 0);  // DST 0 = P = Z @ W (exact fp32)
        }
        reconfig_data_format_srca(cb_gr_f32);
        copy_tile_to_dst_init_short(cb_gr_f32);
        copy_tile(cb_gr_f32, 0, 1);  // DST 1 = GR (exact fp32)
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 2);    // DST 2 = GP = GR * P (exact fp32)
        mul_binary_tile(0, 1, 0);    // DST 0 = GP -> hi
        rne_bf16_init();
        rne_bf16_dst(0);             // DST 0 = hi = rne_bf16(GP)
        sub_binary_tile_init();
        sub_binary_tile(2, 0, 2);    // DST 2 = lo = GP - hi
        rne_bf16_init();
        rne_bf16_dst(2);             // DST 2 = rne_bf16(lo)
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_gp_hl);
        pack_tile(0, cb_gp_hl);      // tile 0 = hi
        pack_tile(2, cb_gp_hl);      // tile 1 = lo
        tile_regs_release();
        cb_pop_front(cb_gr_f32, 1);
        cb_push_back(cb_gp_hl, 2);

        cb_wait_front(cb_gp_hl, 2);
        cb_wait_front(cb_r2c, 1);
        cb_reserve_back(cb_beta, 1);
        tile_regs_acquire();
        reconfig_data_format(cb_one, cb_gp_hl);
        mm_init_short(cb_gp_hl, cb_one, 0);
        matmul_tiles(cb_gp_hl, cb_one, 0, 0, 0);  // DST 0 = hi @ ONES
        matmul_tiles(cb_gp_hl, cb_one, 1, 0, 0);  // DST 0 += lo @ ONES = exact sum_h(GP)
        reconfig_data_format_srca(cb_r2c);
        copy_tile_to_dst_init_short(cb_r2c);
        copy_tile(cb_r2c, 0, 1);                  // DST 1 = R^2 / C
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);                 // DST 0 = beta[j, :]
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_beta);
        pack_tile(0, cb_beta);
        tile_regs_release();
        cb_pop_front(cb_gp_hl, 2);
        cb_pop_front(cb_r2c, 1);
        cb_push_back(cb_beta, 1);

        // --- 4. dzb[:, c] = rne_bf16((GR @ W^T)[:, c] - beta * Z[:, c]) (2 tiles per acquire) ---
        cb_wait_front(cb_beta, 1);
        cb_reserve_back(cb_dz, KT);
        for (uint32_t c = 0; c < KT; ) {
            const uint32_t m = (KT - c >= 2) ? 2 : 1;
            tile_regs_acquire();
            reconfig_data_format(cb_wt, cb_gr);
            mm_init_short(cb_gr, cb_wt, 0);
            for (uint32_t k = 0; k < m; ++k) {
                matmul_tiles(cb_gr, cb_wt, 0, c + k, k);  // DST k = (GR @ W^T)[:, c+k]
            }
            reconfig_data_format_srca(cb_beta);
            copy_tile_to_dst_init_short(cb_beta);
            copy_tile(cb_beta, 0, 2);                     // DST 2 = beta (shared across 2 tiles)
            reconfig_data_format_srca(cb_z);
            for (uint32_t k = 0; k < m; ++k) {
                copy_tile_to_dst_init_short(cb_z);
                copy_tile(cb_z, c + k, 3);                // DST 3 = Z[:, c+k]
                mul_binary_tile_init();
                mul_binary_tile(3, 2, 3);                 // DST 3 = beta * Z[:, c+k]
                sub_binary_tile_init();
                sub_binary_tile(k, 3, k);                 // DST k = dzb[:, c+k]
            }
            rne_bf16_init();
            for (uint32_t k = 0; k < m; ++k) {
                rne_bf16_dst(k);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_dz);
            for (uint32_t k = 0; k < m; ++k) {
                pack_tile(k, cb_dz);
            }
            tile_regs_release();
            c += m;
        }
        cb_pop_front(cb_beta, 1);
        cb_push_back(cb_dz, KT);
#endif

#if NEED_DW
        // --- 5. dW^T[:, c] += (GR^T @ Z)[:, c] (exact fp32 FIFO accumulator, 2 tiles per acquire) ---
        const uint32_t dwt_dst = (row_idx + 1 == total_rows) ? cb_dwt_out : cb_dwt;
        for (uint32_t c = 0; c < KT; ) {
            const uint32_t m = (KT - c >= 2) ? 2 : 1;
            if (row_idx > 0) {
                cb_wait_front(cb_dwt, m);
            }
            cb_reserve_back(dwt_dst, m);
            tile_regs_acquire();
            reconfig_data_format(cb_z, cb_grt);
            mm_init_short(cb_grt, cb_z, 0);
            for (uint32_t k = 0; k < m; ++k) {
                matmul_tiles(cb_grt, cb_z, 0, c + k, k);
            }
            if (row_idx > 0) {
                reconfig_data_format_srca(cb_dwt);
                copy_tile_to_dst_init_short(cb_dwt);
                for (uint32_t k = 0; k < m; ++k) {
                    copy_tile(cb_dwt, k, 2 + k);
                }
                add_binary_tile_init();
                for (uint32_t k = 0; k < m; ++k) {
                    add_binary_tile(k, 2 + k, k);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(dwt_dst);
            for (uint32_t k = 0; k < m; ++k) {
                pack_tile(k, dwt_dst);
            }
            tile_regs_release();
            if (row_idx > 0) {
                cb_pop_front(cb_dwt, m);
            }
            cb_push_back(dwt_dst, m);
            c += m;
        }
        cb_pop_front(cb_grt, 1);
#endif

        cb_pop_front(cb_gr, 1);
        cb_pop_front(cb_z, KT);
    }

#if NEED_DZ
    cb_pop_front(cb_wt, KT);
#endif
    cb_pop_front(cb_w, KT);
    cb_pop_front(cb_one, 1);

#if NEED_DW
    // Phase 2 (Level 1 reduction): sum l1_count fp32 tiles from cb_recv1 -> cb_l1_out (1 fp32 tile).
    if (l1_count > 0) {
        cb_wait_front(cb_recv1, l1_count);
        cb_reserve_back(cb_l1_out, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_recv1);
        copy_tile_to_dst_init_short(cb_recv1);
        copy_tile(cb_recv1, 0, 0);
        for (uint32_t p = 1; p < l1_count; ++p) {
            reconfig_data_format_srca(cb_recv1);
            copy_tile_to_dst_init_short(cb_recv1);
            copy_tile(cb_recv1, p, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_l1_out);
        pack_tile(0, cb_l1_out);
        tile_regs_release();
        cb_pop_front(cb_recv1, l1_count);
        cb_push_back(cb_l1_out, 1);
    }

    // Phase 3 (Level 2 reduction): sum l2_count fp32 tiles from cb_recv2 -> RNE bf16 -> transpose_wh -> cb_dw_out.
    if (l2_count > 0) {
        cb_wait_front(cb_recv2, l2_count);
        cb_reserve_back(cb_dw_bf, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_recv2);
        copy_tile_to_dst_init_short(cb_recv2);
        copy_tile(cb_recv2, 0, 0);
        for (uint32_t p = 1; p < l2_count; ++p) {
            reconfig_data_format_srca(cb_recv2);
            copy_tile_to_dst_init_short(cb_recv2);
            copy_tile(cb_recv2, p, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        rne_bf16_init();
        rne_bf16_dst(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_dw_bf);
        pack_tile(0, cb_dw_bf);
        tile_regs_release();
        cb_pop_front(cb_recv2, l2_count);
        cb_push_back(cb_dw_bf, 1);

        // Transpose ONCE (dW^T[:, c] -> dW[c, :]) in bf16 (exact: transpose(rne(x)) == rne(transpose(x))).
        cb_wait_front(cb_dw_bf, 1);
        cb_reserve_back(cb_dw_out, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_dw_bf);
        transpose_wh_init_short(cb_dw_bf);
        transpose_wh_tile(cb_dw_bf, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_dw_out);
        pack_tile(0, cb_dw_out);
        tile_regs_release();
        cb_pop_front(cb_dw_bf, 1);
        cb_push_back(cb_dw_out, 1);
    }
#endif
}
