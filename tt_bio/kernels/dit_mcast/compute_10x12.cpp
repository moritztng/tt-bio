// SPDX-License-Identifier: Apache-2.0
// TRISC: 10x12 (120-core) L1-resident-weight fp32-dest 2x2 matmul_block + fused gated residual.
// Zero cb_f32 L1-acc round-trips: accumulates the entire K dimension inside FP32 DST0..3.
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_api.h"
#if defined(MM_GRES_SIG) && defined(MM_GRES_SIG_BF16)
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#endif
#if (defined(MM_GRES_SIG) && !defined(MM_GRES_SIG_BF16)) || (defined(MM_GRES_IN_GATE) && !defined(MM_GRES_IN_GATE_PRESIG))
#include "../dit_ew_f32/dit_ew_sfpu.hpp"
#endif

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KB = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t MY_PAIRS = get_compile_time_arg_val(3);
    if constexpr (MY_PAIRS == 0) return;

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_gate = tt::CBIndex::c_2;
    constexpr uint32_t cb_resid = tt::CBIndex::c_3;
    constexpr uint32_t cb_out = tt::CBIndex::c_4;
    constexpr uint32_t cb_sig = tt::CBIndex::c_6;
#ifdef MM_GRES_IN_GATE
    constexpr uint32_t cb_o_raw = tt::CBIndex::c_7;
    constexpr uint32_t cb_g_raw = tt::CBIndex::c_8;
    constexpr uint32_t cb_xg = tt::CBIndex::c_9;
#endif
    constexpr uint32_t blk_tiles = 2 * KB;
    constexpr uint32_t w_tiles = 2 * KT;

    mm_block_init(cb_in0, cb_in1, cb_out, false, 2, 2, KB);
#ifdef MM_GRES_SIG
#ifdef MM_GRES_SIG_BF16
#ifdef MM_GRES_SIG_POLY
    sigmoid_poly_init<2>();
#else
    MATH((llk_math_eltwise_unary_sfpu_sigmoid_init<false>()));
#endif
#else
    MATH((ckernel::sfpu::_dit_ew_sfpu_init_()));
#endif
#endif

    cb_wait_front(cb_in1, w_tiles);

    for (uint32_t mc = 0; mc < MY_PAIRS; ++mc) {
#ifdef MM_GRES_SIG
        cb_wait_front(cb_gate, 4);
        cb_reserve_back(cb_sig, 4);
        reconfig_data_format_srca(cb_gate);
        pack_reconfig_data_format(cb_sig);
        copy_tile_to_dst_init_short(cb_gate);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) copy_tile(cb_gate, i, i);
#ifdef MM_GRES_SIG_BF16
#if defined(MM_GRES_IN_GATE) && !defined(MM_GRES_IN_GATE_PRESIG)
        MATH((llk_math_eltwise_unary_sfpu_sigmoid_init<false>()));
#endif
#ifdef MM_GRES_SIG_POLY
        sigmoid_poly_init<2>();
        for (uint32_t i = 0; i < 4; ++i)
            sigmoid_poly_tile_noinit<2>(i);
#else
        for (uint32_t i = 0; i < 4; ++i)
            MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(i, VectorMode::RC)));
#endif
#else
        for (uint32_t i = 0; i < 4; ++i) dit_ew_f32_tile<0, 0, 2>(i);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile_block(0, cb_sig, 4);
        tile_regs_release();
        cb_pop_front(cb_gate, 4);
        cb_push_back(cb_sig, 4);
        pack_reconfig_data_format(cb_out);
#endif
#ifdef MM_GRES_IN_GATE
        cb_wait_front(cb_o_raw, blk_tiles);
        cb_wait_front(cb_g_raw, blk_tiles);
        cb_reserve_back(cb_xg, blk_tiles);
#ifdef MM_GRES_IN_GATE_PRESIG
        reconfig_data_format(cb_o_raw, cb_g_raw);
        pack_reconfig_data_format(cb_xg);
        mul_tiles_init(cb_o_raw, cb_g_raw);
        for (uint32_t j = 0; j < blk_tiles; j += 4) {
            const uint32_t n = (blk_tiles - j < 4) ? (blk_tiles - j) : 4;
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) mul_tiles(cb_o_raw, cb_g_raw, j + k, j + k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k, cb_xg);
            tile_regs_release();
        }
#else
        reconfig_data_format_srca(cb_o_raw);
        pack_reconfig_data_format(cb_xg);
        copy_tile_to_dst_init_short(cb_o_raw);
        MATH((ckernel::sfpu::_dit_ew_sfpu_init_()));
        for (uint32_t j = 0; j < blk_tiles; j += 2) {
            tile_regs_acquire();
            copy_tile(cb_o_raw, j, 0);
            copy_tile(cb_o_raw, j + 1, 1);
            copy_tile(cb_g_raw, j, 2);
            copy_tile(cb_g_raw, j + 1, 3);
            dit_ew_f32_tile<1, 2, 1>(0);
            dit_ew_f32_tile<1, 2, 1>(1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_xg);
            pack_tile(1, cb_xg);
            tile_regs_release();
        }
#endif
        cb_pop_front(cb_o_raw, blk_tiles);
        cb_pop_front(cb_g_raw, blk_tiles);
        cb_push_back(cb_xg, blk_tiles);
        pack_reconfig_data_format(cb_out);
#endif
        reconfig_data_format(cb_in1, cb_in0);
        mm_block_init_short(cb_in0, cb_in1, false, 2, 2, KB);

        tile_regs_acquire();
        for (uint32_t b = 0; b < NB; ++b) {
            cb_wait_front(cb_in0, blk_tiles);
            const uint32_t w_off = b * blk_tiles;
            for (uint32_t k = 0; k < KB; ++k) {
                matmul_block(cb_in0, cb_in1, k, w_off + k * 2, 0, false, 2, 2, KB);
            }
            cb_pop_front(cb_in0, blk_tiles);
        }

#ifdef MM_GRES_SIG
        constexpr uint32_t g_cb = cb_sig;
#else
        constexpr uint32_t g_cb = cb_gate;
#endif
        cb_wait_front(g_cb, 4);
        reconfig_data_format_srcb(g_cb);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(g_cb);
        for (uint32_t i = 0; i < 4; ++i) {
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(g_cb, i, i);
        }
        cb_pop_front(g_cb, 4);

        cb_wait_front(cb_resid, 4);
        reconfig_data_format_srcb(cb_resid);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid);
        for (uint32_t i = 0; i < 4; ++i) {
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid, i, i);
        }
        cb_pop_front(cb_resid, 4);

        tile_regs_commit();
        cb_reserve_back(cb_out, 4);
        tile_regs_wait();
        pack_tile_block(0, cb_out, 4);
        tile_regs_release();
        cb_push_back(cb_out, 4);
    }
    cb_pop_front(cb_in1, w_tiles);
}
