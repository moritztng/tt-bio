// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pwa_heads compute (tt_bio/pwa_heads.py). Per (row group, token tile) unit, m's RK tiles in c_0 (token x channel,
// transposed by the matmul unpacker) and the weight w0 [HT, RK] tiles resident in c_2:
//   head:  v[h] = sum_e w0[h, e] @ m[e]^T                          HT tiles to c_16
//   tail:  x[h] = o[h] * sigmoid(sum_e w0[h, e] @ m[e]^T)          HT tiles, packed bf16 to c_4
//          out[n] = sum_h w1[n, h] @ x[h]                           RK tiles to c_16
// G tiles to a dest pass. Each sum runs in one fp32 dest pass, in the order ttnn.matmul sums its K.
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
    constexpr uint32_t RK = get_compile_time_arg_val(0);
    constexpr uint32_t HT = get_compile_time_arg_val(1);
    constexpr uint32_t G = get_compile_time_arg_val(2);  // tiles per dest pass, divides HT and RK
    constexpr bool TAIL = get_compile_time_arg_val(3);
    // 0: metal's bf16 sigmoid, 1 / 2: sigmoid_poly.hpp's degree-8 / degree-6 polynomial, 3: metal's fp32 sigmoid,
    // 4: none (time attribution only).
    constexpr uint32_t SIG = get_compile_time_arg_val(4);
    // Round DST to bf16, nearest even: bit 0 the output and bit 1 x before their packs, bit 2 the sigmoid before the
    // multiply (the FPU reads its DST operand through SrcA, which keeps bf16's mantissa and drops the rest).
    constexpr uint32_t RNE = get_compile_time_arg_val(5);
    const uint32_t count = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_m = 0, cb_o = 1, cb_w0 = 2, cb_w1 = 3, cb_x = 4, cb_out = 16;
    constexpr uint32_t cb_v = TAIL ? cb_x : cb_out;
    constexpr auto MUL = EltwiseBinaryType::ELWMUL;
    constexpr auto TO_A = EltwiseBinaryReuseDestType::DEST_TO_SRCA;
    if (count == 0) {
        return;
    }
    mm_block_init(cb_w0, cb_m, cb_out, 1, 1, 1, 1);
    cb_wait_front(cb_w0, HT * RK);
    if constexpr (TAIL) {
        cb_wait_front(cb_w1, HT * RK);
    }
    for (uint32_t u = 0; u < count; ++u) {
        cb_wait_front(cb_m, RK);
        if constexpr (TAIL) {
            cb_wait_front(cb_o, HT);
            cb_reserve_back(cb_x, HT);
        }
        for (uint32_t h0 = 0; h0 < HT; h0 += G) {
            tile_regs_acquire();
            if constexpr (TAIL) {
                mm_block_init_short(cb_w0, cb_m, 1, 1, 1, 1);
            }
            for (uint32_t j = 0; j < G; ++j) {
                for (uint32_t e = 0; e < RK; ++e) {
                    matmul_block(cb_w0, cb_m, (h0 + j) * RK + e, e, j, 1, 1, 1, 1);
                }
            }
            if constexpr (TAIL) {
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
                if constexpr (RNE & 4) {
                    for (uint32_t j = 0; j < G; ++j) {
                        round_bf16_rne_tile(j);
                    }
                }
                binary_dest_reuse_tiles_init<MUL, TO_A>(cb_o);
                for (uint32_t j = 0; j < G; ++j) {
                    binary_dest_reuse_tiles<MUL, TO_A>(cb_o, h0 + j, j);
                }
            }
            if constexpr ((TAIL && (RNE & 2)) || (!TAIL && (RNE & 1))) {
                for (uint32_t j = 0; j < G; ++j) {
                    round_bf16_rne_tile(j);
                }
            }
            tile_regs_commit();
            if constexpr (!TAIL) {
                cb_reserve_back(cb_out, G);
            }
            tile_regs_wait();
            for (uint32_t j = 0; j < G; ++j) {
                pack_tile(j, cb_v);
            }
            tile_regs_release();
            if constexpr (!TAIL) {
                cb_push_back(cb_out, G);
            }
        }
        cb_pop_front(cb_m, RK);
        if constexpr (TAIL) {
            cb_push_back(cb_x, HT);
            cb_pop_front(cb_o, HT);
            cb_wait_front(cb_x, HT);
            mm_block_init_short(cb_w1, cb_x, 0, 1, 1, 1);
            for (uint32_t n0 = 0; n0 < RK; n0 += G) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < G; ++j) {
                    for (uint32_t h = 0; h < HT; ++h) {
                        matmul_block(cb_w1, cb_x, (n0 + j) * HT + h, h, j, 0, 1, 1, 1);
                    }
                }
                if constexpr (RNE & 1) {
                    for (uint32_t j = 0; j < G; ++j) {
                        round_bf16_rne_tile(j);
                    }
                }
                tile_regs_commit();
                cb_reserve_back(cb_out, G);
                tile_regs_wait();
                for (uint32_t j = 0; j < G; ++j) {
                    pack_tile(j, cb_out);
                }
                tile_regs_release();
                cb_push_back(cb_out, G);
            }
            cb_pop_front(cb_x, HT);
        }
    }
}
