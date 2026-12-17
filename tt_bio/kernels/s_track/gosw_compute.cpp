// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// s_gate_o_swiglu_resid compute (tt_bio/s_track_fused.py):
//   Batched across B <= B_MAX (=2) row tiles per pass (1x L1 weight reads, batched LN, single peer barriers):
//     1. og[0..B*HPT-1] = o * sigmoid_poly<1>(g) (starts immediately while weights load)
//     2. s_mid[0..B-1, cx] = s_in + og @ W_o[:, cx] (1 DST acquire for B rows)
//     3. layer_norm_batch(B, cb_xn) on all-gathered cb_smid_row[B, CT]
//     4. SwiGLU chunk (M=B, N=sw matmul_blocks): fc1+silu, fc2*gate, fc3 fp32 -> cb_part[CT, B]
//     5. Exact fp32 peer reduce + s_mid residual in 1 DST acquire -> cb_out[B]
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#include "ln_batch.hpp"

constexpr uint32_t CT = get_compile_time_arg_val(0);
constexpr uint32_t HPT = get_compile_time_arg_val(1);
constexpr uint32_t HC = get_compile_time_arg_val(2);
constexpr uint32_t B_MAX = get_compile_time_arg_val(3);

constexpr uint32_t cb_wo = tt::CBIndex::c_0;
constexpr uint32_t cb_w1 = tt::CBIndex::c_1;
constexpr uint32_t cb_w2 = tt::CBIndex::c_2;
constexpr uint32_t cb_w3 = tt::CBIndex::c_3;
constexpr uint32_t cb_o = tt::CBIndex::c_4;
constexpr uint32_t cb_g = tt::CBIndex::c_5;
constexpr uint32_t cb_s_in = tt::CBIndex::c_6;
constexpr uint32_t cb_smid_row = tt::CBIndex::c_7;
constexpr uint32_t cb_gamma = tt::CBIndex::c_8;
constexpr uint32_t cb_beta = tt::CBIndex::c_9;
constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
constexpr uint32_t cb_eps = tt::CBIndex::c_11;
constexpr uint32_t cb_mean = tt::CBIndex::c_12;
constexpr uint32_t cb_var = tt::CBIndex::c_13;
constexpr uint32_t cb_rstd = tt::CBIndex::c_14;
constexpr uint32_t cb_og = tt::CBIndex::c_15;
constexpr uint32_t cb_xc = tt::CBIndex::c_16;
constexpr uint32_t cb_tmp = tt::CBIndex::c_17;
constexpr uint32_t cb_xn = tt::CBIndex::c_18;
constexpr uint32_t cb_gate = tt::CBIndex::c_19;
constexpr uint32_t cb_peer_part = tt::CBIndex::c_20;
constexpr uint32_t cb_hid = tt::CBIndex::c_21;
constexpr uint32_t cb_part = tt::CBIndex::c_22;
constexpr uint32_t cb_smid_own = tt::CBIndex::c_23;
constexpr uint32_t cb_smid_save = tt::CBIndex::c_24;
constexpr uint32_t cb_out = tt::CBIndex::c_25;

struct LnCbs {
    static constexpr uint32_t Kt = CT, x = cb_smid_row, gamma = cb_gamma, beta = cb_beta, scaler = cb_scaler,
        eps = cb_eps, mean = cb_mean, var = cb_var, rstd = cb_rstd, xc = cb_xc, tmp = cb_tmp;
};

void kernel_main() {
    const uint32_t nr = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_o, cb_out);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t r = 0; r < nr; r += B_MAX) {
        const uint32_t B = (nr - r < B_MAX) ? (nr - r) : B_MAX;
        const uint32_t n_og = B * HPT;

        // --- Stage 1: og[0..B*HPT-1] = o * sigmoid(g) (both bf16, no format reconfig inside loop) ---
        cb_wait_front(cb_o, n_og);
        cb_wait_front(cb_g, n_og);
        cb_reserve_back(cb_og, n_og);
        reconfig_data_format_srca(cb_g);
        pack_reconfig_data_format(cb_og);
        for (uint32_t k0 = 0; k0 < n_og; k0 += 4) {
            const uint32_t n = (n_og - k0 < 4) ? (n_og - k0) : 4;
            copy_tile_to_dst_init_short(cb_g);
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) copy_tile(cb_g, k0 + j, j);
            sigmoid_poly_init<1>();
            for (uint32_t j = 0; j < n; ++j) sigmoid_poly_tile_noinit<1>(j);
            UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                false, false, cb_o)));
            MATH((llk_math_eltwise_binary_init<ELWMUL, NONE, MathFidelity::HiFi4, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                false)));
            for (uint32_t j = 0; j < n; ++j) {
                UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_o, k0 + j)));
                MATH((llk_math_eltwise_binary<ELWMUL, NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
                                              EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_o, cb_o, j, true)));
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile<true>(j, cb_og, k0 + j);
            tile_regs_release();
        }
        cb_push_back(cb_og, n_og);
        cb_pop_front(cb_o, n_og);
        cb_pop_front(cb_g, n_og);

        // --- Stage 2: s_mid[0..B-1, cx] = s_in[0..B-1] + og[B, HPT] @ W_o[HPT, 1] ---
        if (r == 0) cb_wait_front(cb_wo, HPT);
        cb_wait_front(cb_s_in, B);
        cb_wait_front(cb_og, n_og);
        cb_reserve_back(cb_smid_own, B);
        cb_reserve_back(cb_smid_save, B);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_s_in);
        copy_tile_to_dst_init_short(cb_s_in);
        for (uint32_t b = 0; b < B; ++b) copy_tile(cb_s_in, b, b);
        mm_block_init_short(cb_og, cb_wo, false, 1, B, HPT);
        reconfig_data_format(cb_wo, cb_og);
        for (uint32_t k = 0; k < HPT; ++k) matmul_block(cb_og, cb_wo, k, k, 0, false, 1, B, HPT);
        tile_regs_commit();
        pack_reconfig_data_format(cb_smid_own);
        tile_regs_wait();
        for (uint32_t b = 0; b < B; ++b) {
            pack_tile<true>(b, cb_smid_own, b);
            pack_tile<true>(b, cb_smid_save, b);
        }
        tile_regs_release();
        cb_push_back(cb_smid_own, B);
        cb_push_back(cb_smid_save, B);
        cb_pop_front(cb_s_in, B);
        cb_pop_front(cb_og, n_og);

        // --- Stage 3: batched LN(s_mid[B, CT]) -> cb_xn[B, CT] ---
        if (r == 0) {
            cb_wait_front(cb_gamma, CT);
            cb_wait_front(cb_beta, CT);
        }
        s_track::layer_norm_batch<LnCbs>(B, cb_xn);

        // --- Stage 4: SwiGLU chunk [B, HC] -> cb_part[CT, B] fp32 ---
        static_assert(HC <= 4 && HC % 2 == 0, "HC must be 2 or 4");
        const uint32_t sw12 = (B == 1) ? HC : 2;
        cb_wait_front(cb_xn, B * CT);

        // 4a. fc1 + silu -> cb_gate[B, HC]
        if (r == 0) cb_wait_front(cb_w1, CT * HC);
        cb_reserve_back(cb_gate, B * HC);
        mm_block_init_short(cb_xn, cb_w1, false, sw12, B, CT);
        reconfig_data_format(cb_w1, cb_xn);
        pack_reconfig_data_format(cb_gate);
        for (uint32_t j0 = 0; j0 < HC; j0 += sw12) {
            if (j0 > 0) mm_block_init_short(cb_xn, cb_w1, false, sw12, B, CT);
            tile_regs_acquire();
            for (uint32_t k = 0; k < CT; ++k) matmul_block(cb_xn, cb_w1, k, k * HC + j0, 0, false, sw12, B, CT);
            sigmoid_poly_init<1>();
            for (uint32_t d = 0; d < B * sw12; ++d) silu_poly_tile(d);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t j = 0; j < sw12; ++j) pack_tile<true>(b * sw12 + j, cb_gate, b * HC + j0 + j);
            }
            tile_regs_release();
        }
        cb_push_back(cb_gate, B * HC);

        // 4b. fc2 * cb_gate -> cb_hid[B, HC]
        if (r == 0) cb_wait_front(cb_w2, CT * HC);
        cb_wait_front(cb_gate, B * HC);
        cb_reserve_back(cb_hid, B * HC);
        pack_reconfig_data_format(cb_hid);
        for (uint32_t j0 = 0; j0 < HC; j0 += sw12) {
            mm_block_init_short(cb_xn, cb_w2, false, sw12, B, CT);
            reconfig_data_format(cb_w2, cb_xn);
            tile_regs_acquire();
            for (uint32_t k = 0; k < CT; ++k) matmul_block(cb_xn, cb_w2, k, k * HC + j0, 0, false, sw12, B, CT);
            reconfig_data_format_srca(cb_w2, cb_gate);
            UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                false, false, cb_gate)));
            MATH((llk_math_eltwise_binary_init<ELWMUL, NONE, MathFidelity::HiFi4, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                false)));
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t j = 0; j < sw12; ++j) {
                    UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                        cb_gate, b * HC + j0 + j)));
                    MATH((llk_math_eltwise_binary<ELWMUL, NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
                                                  EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                        cb_gate, cb_gate, b * sw12 + j, true)));
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t j = 0; j < sw12; ++j) pack_tile<true>(b * sw12 + j, cb_hid, b * HC + j0 + j);
            }
            tile_regs_release();
        }
        cb_push_back(cb_hid, B * HC);
        cb_pop_front(cb_gate, B * HC);
        cb_pop_front(cb_xn, B * CT);

        // 4c. fc3: cb_hid[B, HC] @ cb_w3[HC, CT] -> cb_part[CT, B] fp32 (peer-major so each peer's B tiles are contiguous!)
        if (r == 0) cb_wait_front(cb_w3, HC * CT);
        cb_wait_front(cb_hid, B * HC);
        cb_reserve_back(cb_part, B * CT);
        const uint32_t sw3 = (B == 1) ? 4 : 2;
        mm_block_init_short(cb_hid, cb_w3, false, sw3, B, HC);
        reconfig_data_format(cb_w3, cb_hid);
        pack_reconfig_data_format(cb_part);
        for (uint32_t c0 = 0; c0 < CT; c0 += sw3) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < HC; ++k) matmul_block(cb_hid, cb_w3, k, k * CT + c0, 0, false, sw3, B, HC);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t j = 0; j < sw3; ++j) pack_tile<true>(b * sw3 + j, cb_part, (c0 + j) * B + b);
            }
            tile_regs_release();
        }
        cb_push_back(cb_part, B * CT);
        cb_pop_front(cb_hid, B * HC);

        // --- Stage 5: exact fp32 peer reduce + s_mid residual -> cb_out[B] (1 DST acquire for B <= 2 rows) ---
        cb_wait_front(cb_smid_save, B);
        cb_wait_front(cb_peer_part, B * CT);
        cb_reserve_back(cb_out, B);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_smid_save);
        copy_tile_to_dst_init_short(cb_smid_save);
        for (uint32_t b = 0; b < B; ++b) copy_tile(cb_smid_save, b, b);
        copy_tile_to_dst_init_short_with_dt(cb_smid_save, cb_peer_part);
        add_binary_tile_init();
        for (uint32_t p = 0; p < CT; ++p) {
            for (uint32_t b = 0; b < B; ++b) {
                copy_tile(cb_peer_part, p * B + b, B);
                add_binary_tile(b, B, b);
            }
        }
        tile_regs_commit();
        pack_reconfig_data_format(cb_out);
        tile_regs_wait();
        for (uint32_t b = 0; b < B; ++b) pack_tile<true>(b, cb_out, b);
        tile_regs_release();
        cb_push_back(cb_out, B);
        cb_pop_front(cb_smid_save, B);
        cb_pop_front(cb_peer_part, B * CT);
    }
}
