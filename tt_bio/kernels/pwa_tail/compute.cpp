// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pwa_tail compute (tt_bio/pwa_tail.py): for one (MSA row, token tile) unit,
//   x[h] = o[h] * sigmoid(sum_k wg[h, k] @ m[k])      HT tiles, G to a dest pass, packed bf16 to c_4
//   out[c] = sum_h wo[c, h] @ x[h]                     KM tiles to c_16
// The gate's K sum and the output's head sum each run in one fp32 dest pass, the order ttnn.matmul gives them.
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"

// metal's sigmoid as a bf16 dest runs it (exp_21f, one reciprocal step), which is what the stock gate multiply uses.
ALWI void sigmoid_bf16_tile(uint32_t idst) {
    MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(idst, (int)VectorMode::RC)));
}

#include "../trimul_gin_moved/sigmoid_poly.hpp"

void kernel_main() {
    constexpr uint32_t KM = get_compile_time_arg_val(0);
    constexpr uint32_t HT = get_compile_time_arg_val(1);
    constexpr uint32_t G = get_compile_time_arg_val(2);  // gate tiles per dest pass, divides HT
    // 0: metal's bf16 sigmoid, 1 / 2: sigmoid_poly.hpp's degree-8 / degree-6 polynomial, 3: metal's fp32 sigmoid,
    // 4: none (time attribution only).
    constexpr uint32_t SIG = get_compile_time_arg_val(3);
    const uint32_t count = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_m = 0, cb_o = 1, cb_wg = 2, cb_wo = 3, cb_x = 4, cb_out = 16;
    constexpr auto MUL = EltwiseBinaryType::ELWMUL;
    constexpr auto TO_A = EltwiseBinaryReuseDestType::DEST_TO_SRCA;
    if (count == 0) {
        return;
    }
    mm_block_init(cb_wg, cb_m, cb_out, 0, 1, 1, KM);
    cb_wait_front(cb_wg, HT * KM);
    cb_wait_front(cb_wo, HT * KM);
    for (uint32_t u = 0; u < count; ++u) {
        cb_wait_front(cb_m, KM);
        cb_wait_front(cb_o, HT);
        cb_reserve_back(cb_x, HT);
        for (uint32_t h0 = 0; h0 < HT; h0 += G) {
            tile_regs_acquire();
            mm_block_init_short(cb_wg, cb_m, 0, 1, 1, KM);
            for (uint32_t j = 0; j < G; ++j) {
                for (uint32_t k = 0; k < KM; ++k) {
                    matmul_block(cb_wg, cb_m, (h0 + j) * KM + k, k, j, 0, 1, 1, KM);
                }
            }
            if constexpr (SIG == 0 || SIG == 3) {
                sigmoid_tile_init();
            }
            for (uint32_t j = 0; j < G; ++j) {
                if constexpr (SIG == 0) {
                    sigmoid_bf16_tile(j);
                } else if constexpr (SIG == 1 || SIG == 2) {
                    sigmoid_poly_tile<SIG>(j);
                } else if constexpr (SIG == 3) {
                    sigmoid_tile(j);
                }
            }
            binary_dest_reuse_tiles_init<MUL, TO_A>(cb_o);
            for (uint32_t j = 0; j < G; ++j) {
                binary_dest_reuse_tiles<MUL, TO_A>(cb_o, h0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < G; ++j) {
                pack_tile(j, cb_x);
            }
            tile_regs_release();
        }
        cb_push_back(cb_x, HT);
        cb_pop_front(cb_m, KM);
        cb_pop_front(cb_o, HT);

        cb_wait_front(cb_x, HT);
        tile_regs_acquire();
        mm_block_init_short(cb_wo, cb_x, 0, 1, 1, HT);
        for (uint32_t c = 0; c < KM; ++c) {
            for (uint32_t h = 0; h < HT; ++h) {
                matmul_block(cb_wo, cb_x, c * HT + h, h, c, 0, 1, 1, HT);
            }
        }
        tile_regs_commit();
        cb_reserve_back(cb_out, KM);
        tile_regs_wait();
        for (uint32_t c = 0; c < KM; ++c) {
            pack_tile(c, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, KM);
        cb_pop_front(cb_x, HT);
    }
}
