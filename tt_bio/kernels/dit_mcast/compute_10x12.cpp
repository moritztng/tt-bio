// SPDX-License-Identifier: Apache-2.0
// TRISC: 10x12 (120-core) L1-resident-weight fp32-dest 2x2 matmul_block + fused gated residual.
// Zero cb_f32 L1-acc round-trips: accumulates the entire K dimension inside FP32 DST0..3.
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_api.h"
#ifdef MM_GRES_SIG
#ifdef MM_GRES_SIG_BF16
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#else
#include "../dit_ew_f32/dit_ew_sfpu.hpp"
#endif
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
    constexpr uint32_t blk_tiles = 2 * KB;
    constexpr uint32_t w_tiles = 2 * KT;

    mm_block_init(cb_in0, cb_in1, cb_out, false, 2, 2, KB);
#ifdef MM_GRES_SIG
#ifdef MM_GRES_SIG_BF16
    MATH((llk_math_eltwise_unary_sfpu_sigmoid_init<false>()));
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
        for (uint32_t i = 0; i < 4; ++i)
            MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(i, VectorMode::RC)));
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
