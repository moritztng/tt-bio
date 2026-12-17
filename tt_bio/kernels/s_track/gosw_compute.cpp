// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// s_gate_o_swiglu_resid compute (tt_bio/s_track_fused.py):
//   Per row tile on core (cx, cy) (CT=12 cores per row, HC=4 hidden tiles per core):
//     1. og[0..HPT-1] = o * sigmoid_poly<1>(g)
//     2. s_mid[cx] = s_in + og @ W_o[:, cx] -> packed to cb_smid_own (for all-gather) & cb_smid_save (for residual)
//     3. Wait on all-gathered cb_smid_row[0..CT-1], compute xn = LN(s_mid) via ln_prologue (LN_BLK=4), pop cb_smid_row
//     4. h1 = silu_poly<1>(xn @ w1_cx), h = h1 * (xn @ w2_cx), partial[0..CT-1] = h @ w3_cx (fp32 -> cb_part)
//     5. Wait on reduce-scattered cb_peer_part[0..CT-1] (fp32, UnpackToDestFp32), sum with cb_smid_save in fp32 DST,
//        pack final s_out[cx] (bf16 -> cb_out).
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#define LN_BLK 4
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
#include "../common/ln_prologue.hpp"

constexpr uint32_t CT = get_compile_time_arg_val(0);
constexpr uint32_t HPT = get_compile_time_arg_val(1);
constexpr uint32_t HC = get_compile_time_arg_val(2);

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
    cb_wait_front(cb_wo, HPT);
    cb_wait_front(cb_gamma, CT);
    cb_wait_front(cb_beta, CT);
    cb_wait_front(cb_w1, CT * HC);
    cb_wait_front(cb_w2, CT * HC);
    cb_wait_front(cb_w3, HC * CT);

    for (uint32_t r = 0; r < nr; ++r) {
        // --- Stage 1: og[0..HPT-1] = o * sigmoid(g) ---
        cb_wait_front(cb_o, HPT);
        cb_wait_front(cb_g, HPT);
        cb_reserve_back(cb_og, HPT);
        pack_reconfig_data_format(cb_og);
        for (uint32_t k0 = 0; k0 < HPT; k0 += 4) {
            const uint32_t n = (HPT - k0 < 4) ? (HPT - k0) : 4;
            reconfig_data_format_srca(cb_g);
            copy_tile_to_dst_init_short(cb_g);
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) copy_tile(cb_g, k0 + j, j);
            sigmoid_poly_init<1>();
            for (uint32_t j = 0; j < n; ++j) sigmoid_poly_tile_noinit<1>(j);
            reconfig_data_format_srca(cb_o);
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
        cb_push_back(cb_og, HPT);
        cb_pop_front(cb_o, HPT);
        cb_pop_front(cb_g, HPT);

        // --- Stage 2: s_mid[cx] = s_in + og @ W_o[:, cx] ---
        cb_wait_front(cb_s_in, 1);
        cb_wait_front(cb_og, HPT);
        cb_reserve_back(cb_smid_own, 1);
        cb_reserve_back(cb_smid_save, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_s_in);
        copy_tile_to_dst_init_short(cb_s_in);
        copy_tile(cb_s_in, 0, 0);
        mm_block_init_short(cb_og, cb_wo, false, 1, 1, HPT);
        reconfig_data_format(cb_wo, cb_og);
        for (uint32_t k = 0; k < HPT; ++k) matmul_block(cb_og, cb_wo, k, k, 0, false, 1, 1, HPT);
        tile_regs_commit();
        pack_reconfig_data_format(cb_smid_own);
        tile_regs_wait();
        pack_tile(0, cb_smid_own);
        pack_tile(0, cb_smid_save);
        tile_regs_release();
        cb_push_back(cb_smid_own, 1);
        cb_push_back(cb_smid_save, 1);
        cb_pop_front(cb_s_in, 1);
        cb_pop_front(cb_og, HPT);

        // --- Stage 3: LN(s_mid[0..CT-1]) -> cb_xn ---
        cb_reserve_back(cb_xn, CT);
        ln_prologue::layer_norm_row<LnCbs>(cb_xn, [](uint32_t i) { pack_tile<true>(0, cb_xn, i); });
        cb_push_back(cb_xn, CT);

        // --- Stage 4: SwiGLU chunk [HC hidden tiles] -> partial[0..CT-1] fp32 ---
        cb_wait_front(cb_xn, CT);
        // 4a. fc1 + silu -> cb_gate (HC <= 4 tiles)
        static_assert(HC <= 4, "HC must fit in one fp32 half-sync DST");
        mm_block_init_short(cb_xn, cb_w1, false, HC, 1, CT);
        reconfig_data_format(cb_w1, cb_xn);
        tile_regs_acquire();
        for (uint32_t k = 0; k < CT; ++k) matmul_block(cb_xn, cb_w1, k, k * HC, 0, false, HC, 1, CT);
        sigmoid_poly_init<1>();
        for (uint32_t j = 0; j < HC; ++j) silu_poly_tile(j);
        tile_regs_commit();
        cb_reserve_back(cb_gate, HC);
        pack_reconfig_data_format(cb_gate);
        tile_regs_wait();
        for (uint32_t j = 0; j < HC; ++j) pack_tile(j, cb_gate);
        tile_regs_release();
        cb_push_back(cb_gate, HC);

        // 4b. fc2 * cb_gate -> cb_hid (HC tiles)
        mm_block_init_short(cb_xn, cb_w2, false, HC, 1, CT);
        reconfig_data_format(cb_w2, cb_xn);
        tile_regs_acquire();
        for (uint32_t k = 0; k < CT; ++k) matmul_block(cb_xn, cb_w2, k, k * HC, 0, false, HC, 1, CT);
        cb_wait_front(cb_gate, HC);
        reconfig_data_format_srca(cb_w2, cb_gate);
        UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
            false, false, cb_gate)));
        MATH((llk_math_eltwise_binary_init<ELWMUL, NONE, MathFidelity::HiFi4, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
            false)));
        for (uint32_t j = 0; j < HC; ++j) {
            UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gate, j)));
            MATH((llk_math_eltwise_binary<ELWMUL, NONE, DST_ACCUM_MODE, MathFidelity::HiFi4,
                                          EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gate, cb_gate, j, true)));
        }
        cb_pop_front(cb_gate, HC);
        tile_regs_commit();
        cb_reserve_back(cb_hid, HC);
        pack_reconfig_data_format(cb_hid);
        tile_regs_wait();
        for (uint32_t j = 0; j < HC; ++j) pack_tile(j, cb_hid);
        tile_regs_release();
        cb_push_back(cb_hid, HC);
        cb_pop_front(cb_xn, CT);

        // 4c. fc3: cb_hid [1, HC] @ cb_w3 [HC, CT] -> cb_part (CT fp32 tiles, 4 at a time)
        cb_wait_front(cb_hid, HC);
        cb_reserve_back(cb_part, CT);
        mm_block_init_short(cb_hid, cb_w3, false, 4, 1, HC);
        reconfig_data_format(cb_w3, cb_hid);
        pack_reconfig_data_format(cb_part);
        for (uint32_t c0 = 0; c0 < CT; c0 += 4) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < HC; ++k) matmul_block(cb_hid, cb_w3, k, k * CT + c0, 0, false, 4, 1, HC);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) pack_tile<true>(j, cb_part, c0 + j);
            tile_regs_release();
        }
        cb_push_back(cb_part, CT);
        cb_pop_front(cb_hid, HC);

        // --- Stage 5: exact fp32 peer reduce + s_mid residual -> cb_out (1 bf16 tile) ---
        cb_wait_front(cb_smid_save, 1);
        cb_wait_front(cb_peer_part, CT);
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_smid_save);
        copy_tile_to_dst_init_short(cb_smid_save);
        copy_tile(cb_smid_save, 0, 0);
        copy_tile_to_dst_init_short_with_dt(cb_smid_save, cb_peer_part);
        add_binary_tile_init();
        for (uint32_t p = 0; p < CT; ++p) {
            copy_tile(cb_peer_part, p, 1);
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        pack_reconfig_data_format(cb_out);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_smid_save, 1);
        cb_pop_front(cb_peer_part, CT);
    }
}
