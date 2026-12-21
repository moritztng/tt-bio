// SPDX-License-Identifier: Apache-2.0
// Fused 120-core Atom RMS-AdaLN + QKV matmul + QK-RMSNorm + 3D RoPE compute (TRISC).
// h = rms_norm(x, eps_a) * ca + sa;  qkv = h @ w_qkv;
// q, k = rope(rms_norm(q, eps_q), cos, sin), rope(rms_norm(k, eps_q), cos, sin);  v = v.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW

#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    const uint32_t r_count = get_arg_val<uint32_t>(0);
    if (r_count == 0) {
        return;
    }
    constexpr uint32_t DT = H;       // 4
    constexpr uint32_t QK = 2 * H;   // 8
    constexpr uint32_t RS = 3 * H;   // 12
    constexpr uint32_t WT = DT * RS; // 48

    constexpr uint32_t cb_w = 0;
    constexpr uint32_t cb_x = 1, cb_ca = 2, cb_sa = 3;
    constexpr uint32_t cb_cos = 4, cb_sin = 5;
    constexpr uint32_t cb_scaler_a = 6, cb_eps_a = 7;
    constexpr uint32_t cb_scaler_q = 8, cb_eps_q = 9;
    constexpr uint32_t cb_attn_out = 16, cb_v = 17, cb_out = 18;
    constexpr uint32_t cb_qk_raw = 19, cb_rot = 20, cb_x_qk = 21, cb_h = 22;
    constexpr uint32_t cb_x2 = 23, cb_var = 24, cb_rstd = 25, cb_tmp = 26;

    mm_init(cb_h, cb_w, cb_qk_raw);
    cb_wait_front(cb_scaler_a, 1);
    cb_wait_front(cb_eps_a, 1);
    cb_wait_front(cb_scaler_q, 1);
    cb_wait_front(cb_eps_q, 1);
    cb_wait_front(cb_w, WT);

    for (uint32_t i = 0; i < r_count; ++i) {
        cb_wait_front(cb_x, DT);
        cb_wait_front(cb_ca, DT);
        cb_wait_front(cb_sa, DT);

        // 1. x^2 -> cb_x2 (fp32)
        reconfig_data_format(cb_x, cb_x);
        pack_reconfig_data_format(cb_x2);
        mul_tiles_init(cb_x, cb_x);
        cb_reserve_back(cb_x2, QK);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) mul_tiles(cb_x, cb_x, t, t, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < DT; ++t) pack_tile(t, cb_x2, t);
        tile_regs_release();
        cb_push_back(cb_x2, QK);

        // 2. sum_t reduce_row(x^2[t], 1/128) -> cb_var (fp32, tile 0)
        cb_wait_front(cb_x2, QK);
        reconfig_data_format(cb_x2, cb_scaler_a);
        pack_reconfig_data_format(cb_var);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2, cb_scaler_a, cb_var);
        cb_reserve_back(cb_var, QK);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) reduce_tile(cb_x2, cb_scaler_a, t, 0, t);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(0, 2, 0);
        add_binary_tile(0, 3, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_var, 0);
        tile_regs_release();
        cb_push_back(cb_var, QK);
        reduce_uninit();
        cb_pop_front(cb_x2, QK);

        // 3. rstd = rsqrt(sum + eps_a) -> cb_rstd (fp32, tile 0)
        cb_wait_front(cb_var, QK);
        reconfig_data_format(cb_var, cb_eps_a);
        pack_reconfig_data_format(cb_rstd);
        add_tiles_init(cb_var, cb_eps_a);
        rsqrt_tile_init();
        cb_reserve_back(cb_rstd, QK);
        tile_regs_acquire();
        add_tiles(cb_var, cb_eps_a, 0, 0, 0);
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rstd, 0);
        tile_regs_release();
        cb_push_back(cb_rstd, QK);
        cb_pop_front(cb_var, QK);

        // 4a. xn = x * bcast_cols(rstd) -> cb_x2 (fp32)
        cb_wait_front(cb_rstd, QK);
        reconfig_data_format(cb_x, cb_rstd);
        pack_reconfig_data_format(cb_x2);
        mul_bcast_cols_init_short(cb_x, cb_rstd);
        cb_reserve_back(cb_x2, QK);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) mul_tiles_bcast_cols(cb_x, cb_rstd, t, 0, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < DT; ++t) pack_tile(t, cb_x2, t);
        tile_regs_release();
        cb_push_back(cb_x2, QK);
        cb_pop_front(cb_rstd, QK);
        cb_pop_front(cb_x, DT);

        // 4b. xn * ca -> cb_var (fp32)
        cb_wait_front(cb_x2, QK);
        reconfig_data_format(cb_x2, cb_ca);
        pack_reconfig_data_format(cb_var);
        mul_tiles_init(cb_x2, cb_ca);
        cb_reserve_back(cb_var, QK);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) mul_tiles(cb_x2, cb_ca, t, t, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < DT; ++t) pack_tile(t, cb_var, t);
        tile_regs_release();
        cb_push_back(cb_var, QK);
        cb_pop_front(cb_x2, QK);
        cb_pop_front(cb_ca, DT);

        // 4c. h = xn*ca + sa -> cb_h (bf16) AND cb_attn_out (bf16)
        cb_wait_front(cb_var, QK);
        reconfig_data_format(cb_var, cb_sa);
        pack_reconfig_data_format(cb_h);
        add_tiles_init(cb_var, cb_sa);
        cb_reserve_back(cb_h, DT);
        cb_reserve_back(cb_attn_out, DT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) add_tiles(cb_var, cb_sa, t, t, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < DT; ++t) {
            pack_tile(t, cb_h, t);
            pack_tile(t, cb_attn_out, t);
        }
        tile_regs_release();
        cb_push_back(cb_attn_out, DT);
        cb_push_back(cb_h, DT);
        cb_pop_front(cb_var, QK);
        cb_pop_front(cb_sa, DT);

        // 5a. q, k = h @ w_qkv[:, 0:8] -> cb_qk_raw (for reader rot_half) + cb_x_qk (for compute)
        cb_wait_front(cb_h, DT);
        reconfig_data_format(cb_w, cb_h);
        pack_reconfig_data_format(cb_qk_raw);
        mm_init_short(cb_h, cb_w, 0);
        cb_reserve_back(cb_qk_raw, QK);
        cb_reserve_back(cb_x_qk, QK);
        for (uint32_t nb = 0; nb < QK; nb += 4) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < DT; ++k) {
                const uint32_t kb = k * RS + nb;
                for (uint32_t n = 0; n < 4; ++n) matmul_tiles(cb_h, cb_w, k, kb + n, n);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t n = 0; n < 4; ++n) {
                pack_tile(n, cb_qk_raw, nb + n);
                pack_tile(n, cb_x_qk, nb + n);
            }
            tile_regs_release();
        }
        cb_push_back(cb_qk_raw, QK);  // wakes reader make_rot_half_bf16 immediately!
        cb_push_back(cb_x_qk, QK);

        // 5b. v = h @ w_qkv[:, 8:12] -> cb_v (bf16), runs overlapped with reader rot_half!
        cb_reserve_back(cb_v, H);
        tile_regs_acquire();
        for (uint32_t k = 0; k < DT; ++k) {
            const uint32_t kb = k * RS + QK;
            for (uint32_t n = 0; n < H; ++n) matmul_tiles(cb_h, cb_w, k, kb + n, n);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t n = 0; n < H; ++n) pack_tile(n, cb_v, n);
        tile_regs_release();
        cb_push_back(cb_v, H);
        cb_pop_front(cb_h, DT);

        // 6. QK-RMSNorm + 3D RoPE (exact same sequence as atom_qknorm_rope/compute.cpp)
        cb_wait_front(cb_x_qk, QK);

        // 6a. qk^2 -> cb_x2 (fp32)
        reconfig_data_format(cb_x_qk, cb_x_qk);
        pack_reconfig_data_format(cb_x2);
        mul_tiles_init(cb_x_qk, cb_x_qk);
        cb_reserve_back(cb_x2, QK);
        for (uint32_t t = 0; t < QK; t += 4) {
            const uint32_t n = (QK - t < 4) ? (QK - t) : 4;
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) mul_tiles(cb_x_qk, cb_x_qk, t + k, t + k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k, cb_x2, t + k);
            tile_regs_release();
        }
        cb_push_back(cb_x2, QK);

        // 6b. mean(qk^2) -> cb_var (fp32)
        cb_wait_front(cb_x2, QK);
        reconfig_data_format(cb_x2, cb_scaler_q);
        pack_reconfig_data_format(cb_var);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2, cb_scaler_q, cb_var);
        cb_reserve_back(cb_var, QK);
        for (uint32_t t = 0; t < QK; t += 4) {
            const uint32_t n = (QK - t < 4) ? (QK - t) : 4;
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) reduce_tile(cb_x2, cb_scaler_q, t + k, 0, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k, cb_var, t + k);
            tile_regs_release();
        }
        cb_push_back(cb_var, QK);
        reduce_uninit();
        cb_pop_front(cb_x2, QK);

        // 6c. rsqrt(var + eps_q) -> cb_rstd (fp32)
        cb_wait_front(cb_var, QK);
        reconfig_data_format(cb_var, cb_eps_q);
        pack_reconfig_data_format(cb_rstd);
        add_tiles_init(cb_var, cb_eps_q);
        rsqrt_tile_init();
        cb_reserve_back(cb_rstd, QK);
        for (uint32_t t = 0; t < QK; t += 4) {
            const uint32_t n = (QK - t < 4) ? (QK - t) : 4;
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) {
                add_tiles(cb_var, cb_eps_q, t + k, 0, k);
                rsqrt_tile(k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k, cb_rstd, t + k);
            tile_regs_release();
        }
        cb_push_back(cb_rstd, QK);
        cb_pop_front(cb_var, QK);

        // 6d. rope(qk) = qk * cos + rot * sin -> cb_tmp (fp32)
        cb_wait_front(cb_rot, QK);
        cb_wait_front(cb_cos, 1);
        cb_wait_front(cb_sin, 1);
        reconfig_data_format(cb_x_qk, cb_cos);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_x_qk, cb_cos);
        add_binary_tile_init();
        cb_reserve_back(cb_tmp, QK);
        for (uint32_t t = 0; t < QK; t += 2) {
            const uint32_t n = (QK - t < 2) ? (QK - t) : 2;
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) {
                mul_tiles(cb_x_qk, cb_cos, t + k, 0, k * 2);
                mul_tiles(cb_rot, cb_sin, t + k, 0, k * 2 + 1);
                add_binary_tile(k * 2, k * 2 + 1, k * 2);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k * 2, cb_tmp, t + k);
            tile_regs_release();
        }
        cb_push_back(cb_tmp, QK);
        cb_pop_front(cb_x_qk, QK);
        cb_pop_front(cb_rot, QK);
        cb_pop_front(cb_cos, 1);
        cb_pop_front(cb_sin, 1);

        // 6e. rope(qk) * rstd -> cb_out (bf16)
        cb_wait_front(cb_tmp, QK);
        cb_wait_front(cb_rstd, QK);
        reconfig_data_format(cb_tmp, cb_rstd);
        pack_reconfig_data_format(cb_out);
        mul_bcast_cols_init_short(cb_tmp, cb_rstd);
        cb_reserve_back(cb_out, QK);
        for (uint32_t t = 0; t < QK; t += 4) {
            const uint32_t n = (QK - t < 4) ? (QK - t) : 4;
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) mul_tiles_bcast_cols(cb_tmp, cb_rstd, t + k, t + k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k, cb_out, t + k);
            tile_regs_release();
        }
        cb_push_back(cb_out, QK);
        cb_pop_front(cb_tmp, QK);
        cb_pop_front(cb_rstd, QK);
    }
}
