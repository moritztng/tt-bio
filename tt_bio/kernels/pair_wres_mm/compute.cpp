// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Weight-resident 2D-multicast pair GEMM compute: full-K fp32 DST accumulation, zero L1 spills.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/relu.h"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t pn = get_compile_time_arg_val(1);
    constexpr uint32_t M_blk = get_compile_time_arg_val(2);
    constexpr uint32_t sub_h = get_compile_time_arg_val(3);
    constexpr uint32_t sub_w = get_compile_time_arg_val(4);
    constexpr uint32_t transpose_b = get_compile_time_arg_val(5);
    constexpr uint32_t push_per_sub = get_compile_time_arg_val(6);
    constexpr uint32_t has_bias = get_compile_time_arg_val(7);
    constexpr uint32_t fuse_relu = get_compile_time_arg_val(8);

    const uint32_t num_m_blks = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_in0 = 0;
    constexpr uint32_t cb_in1 = 1;
    constexpr uint32_t cb_bias = 2;
    constexpr uint32_t cb_out = 16;

    constexpr uint32_t in0_tiles = M_blk * Kt;
    constexpr uint32_t w_tiles = Kt * pn;
    constexpr uint32_t out_tiles = M_blk * pn;
    constexpr uint32_t sub_tiles = sub_h * sub_w;
    constexpr uint32_t num_sub_m = M_blk / sub_h;
    constexpr uint32_t num_sub_n = pn / sub_w;
    constexpr bool tr_b = (transpose_b != 0);

    mm_block_init(cb_in0, cb_in1, cb_out, tr_b, sub_w, sub_h, Kt);
    if constexpr (fuse_relu != 0) {
        relu_tile_init();
    }
    if constexpr (has_bias != 0) {
        cb_wait_front(cb_bias, pn);
    }
    cb_wait_front(cb_in1, w_tiles);

    for (uint32_t mb = 0; mb < num_m_blks; ++mb) {
        cb_wait_front(cb_in0, in0_tiles);
        if constexpr (push_per_sub == 0) {
            cb_reserve_back(cb_out, out_tiles);
        }
        uint32_t in0_sub = 0;
        for (uint32_t sm = 0; sm < num_sub_m; ++sm) {
            uint32_t in1_sub = 0;
            for (uint32_t sn = 0; sn < num_sub_n; ++sn) {
                tile_regs_acquire();
                uint32_t i0 = in0_sub;
                uint32_t i1 = in1_sub;
                for (uint32_t k = 0; k < Kt; ++k) {
                    matmul_block(cb_in0, cb_in1, i0, i1, 0, tr_b, sub_w, sub_h, Kt);
                    i0 += 1;
                    i1 += pn;
                }
                if constexpr (has_bias != 0) {
                    binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_bias);
                    uint32_t d = 0;
                    for (uint32_t sh = 0; sh < sub_h; ++sh) {
                        for (uint32_t sw = 0; sw < sub_w; ++sw) {
                            binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                                cb_bias, in1_sub + sw, d);
                            ++d;
                        }
                    }
                    mm_block_init_short(cb_in0, cb_in1, tr_b, sub_w, sub_h, Kt);
                }
                if constexpr (fuse_relu != 0) {
                    for (uint32_t d = 0; d < sub_tiles; ++d) {
                        relu_tile(d);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (push_per_sub != 0) {
                    cb_reserve_back(cb_out, sub_tiles);
                    pack_tile_block(0, cb_out, sub_tiles);
                    cb_push_back(cb_out, sub_tiles);
                } else {
                    pack_tile_block(0, cb_out, sub_tiles);
                }
                tile_regs_release();
                in1_sub += sub_w;
            }
            in0_sub += sub_h * Kt;
        }
        if constexpr (push_per_sub == 0) {
            cb_push_back(cb_out, out_tiles);
        }
        cb_pop_front(cb_in0, in0_tiles);
    }

    if constexpr (has_bias != 0) {
        cb_pop_front(cb_bias, pn);
    }
    cb_pop_front(cb_in1, w_tiles);
}
