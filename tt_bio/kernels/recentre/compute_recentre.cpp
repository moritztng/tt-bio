// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// recentre compute: per (row tile, head), out_t = o_t + c_t * v_t with c = (1 - o[:, d]) over the head's first d lanes,
// `AttentionPairBias._recentre` as one program. Three DEST passes a unit:
//   1. the o tile holding the ones lane d into DEST at fp32, 1 - x on the SFPU (ttnn.rsub's op), packed to c_24
//   2. that complement times PT selector tiles on the FPU (sel_t[dc, j] = 1 where 32 t + j < d), packed to c_25: the
//      host's two ones-lane matmuls, the same operand rounding (only the complement is rounded) and exact sums of zeros
//   3. o_t, c_t, v_t into DEST at fp32 (a bf16 v through SrcA, exact), multiply then add on the SFPU, as
//      ttnn's fp32 multiply and add; with GATE the gate tile too, sigmoid_tile on it (ttnn's default SIGMOID, the
//      b activation of the shipped gate multiply) and one more fp32 SFPU multiply
// OUT16: the output CB is bf16 (apb_qkvg: the gated output the out projection reads, packed once as the shipped
// multiply's bf16 output is); the packer is reconfigured around that pack and back for the fp32 c_24 / c_25.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t num_units = get_arg_val<uint32_t>(0);
    constexpr uint32_t PT = get_compile_time_arg_val(0);
    constexpr uint32_t DT = get_compile_time_arg_val(1);  // the o tile of the head that holds lane d
    constexpr bool GATE = get_compile_time_arg_val(2) != 0;
    constexpr bool OUT16 = get_compile_time_arg_val(3) != 0;
    constexpr uint32_t cb_o = 0, cb_s = 1, cb_v = 2, cb_g = 3, cb_d = 24, cb_c = 25, cb_out = 16;
    constexpr uint32_t ONE = 0x3f800000u;

    mm_init(cb_d, cb_s, cb_c);
    cb_wait_front(cb_s, PT);
    uint32_t last_a = cb_s;  // the CB SrcA was last configured for
    for (uint32_t u = 0; u < num_units; ++u) {
        cb_wait_front(cb_o, PT);
        cb_wait_front(cb_v, PT);
        if constexpr (GATE) cb_wait_front(cb_g, PT);

        cb_reserve_back(cb_d, 1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short_with_dt(last_a, cb_o);
        copy_tile(cb_o, DT, 0);
        binop_with_scalar_tile_init();
        rsub_unary_tile(0, ONE);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_d);
        tile_regs_release();
        cb_push_back(cb_d, 1);

        cb_wait_front(cb_d, 1);
        cb_reserve_back(cb_c, PT);
        tile_regs_acquire();
        mm_init_short_with_dt(cb_d, cb_s, cb_o);
        for (uint32_t t = 0; t < PT; ++t) matmul_tiles(cb_d, cb_s, 0, t, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < PT; ++t) pack_tile(t, cb_c);
        tile_regs_release();
        cb_pop_front(cb_d, 1);
        cb_push_back(cb_c, PT);
        last_a = cb_s;

        cb_wait_front(cb_c, PT);
        cb_reserve_back(cb_out, PT);
        if constexpr (OUT16) pack_reconfig_data_format(cb_c, cb_out);
        for (uint32_t t = 0; t < PT; ++t) {
            tile_regs_acquire();
            copy_tile_to_dst_init_short_with_dt(last_a, cb_o);
            copy_tile(cb_o, t, 0);
            copy_tile_to_dst_init_short_with_dt(cb_o, cb_c);
            copy_tile(cb_c, t, 1);
            copy_tile_to_dst_init_short_with_dt(cb_c, cb_v);
            copy_tile(cb_v, t, 2);
            last_a = cb_v;
            if constexpr (GATE) {
                copy_tile_to_dst_init_short_with_dt(cb_v, cb_g);
                copy_tile(cb_g, t, 3);
                last_a = cb_g;
            }
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if constexpr (GATE) {
                sigmoid_tile_init();
                sigmoid_tile(3);
                mul_binary_tile_init();
                mul_binary_tile(0, 3, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        }
        cb_pop_front(cb_c, PT);
        cb_pop_front(cb_o, PT);
        cb_pop_front(cb_v, PT);
        if constexpr (GATE) cb_pop_front(cb_g, PT);
        cb_push_back(cb_out, PT);
        if constexpr (OUT16) pack_reconfig_data_format(cb_out, cb_d);
    }
}
