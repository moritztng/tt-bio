// SPDX-License-Identifier: Apache-2.0
// TRISC: Zero-RTA 8x12 (96-core) fused o * sigmoid(g) @ W_o (+ resid) for [1, 512, 512] -> [1, 512, 384].
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#ifdef SIG_BF16
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#else
#include "../dit_ew_f32/dit_ew_sfpu.hpp"
#endif

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);    // 16
    constexpr uint32_t HAS_K = get_compile_time_arg_val(1); // 1 on c=0..7, 0 on c=8..11

    constexpr uint32_t cb_a     = tt::CBIndex::c_0;
    constexpr uint32_t cb_w     = tt::CBIndex::c_1;
    constexpr uint32_t cb_o_in  = tt::CBIndex::c_2;
    constexpr uint32_t cb_g_in  = tt::CBIndex::c_3;
    constexpr uint32_t cb_a_loc = tt::CBIndex::c_4;
    constexpr uint32_t cb_resid = tt::CBIndex::c_5;
    constexpr uint32_t cb_out   = tt::CBIndex::c_6;

    mm_block_init(cb_a, cb_w, cb_out, false, 1, 2, KT);
    if constexpr (HAS_K) {
        cb_wait_front(cb_o_in, 4);
        cb_wait_front(cb_g_in, 4);
        cb_reserve_back(cb_a_loc, 4);
        reconfig_data_format_srca(cb_g_in);
        pack_reconfig_data_format(cb_a_loc);
#ifdef SIG_BF16
        MATH((llk_math_eltwise_unary_sfpu_sigmoid_init<false>()));
#else
        MATH((ckernel::sfpu::_dit_ew_sfpu_init_()));
#endif
        // Compute o * sigmoid(g) in fp32 DST across 4 tiles
        copy_tile_to_dst_init_short(cb_g_in);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) copy_tile(cb_g_in, i, i);
#ifdef SIG_BF16
        for (uint32_t i = 0; i < 4; ++i)
            MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(i, VectorMode::RC)));
#else
        for (uint32_t i = 0; i < 4; ++i) dit_ew_f32_tile<0, 0, 2>(i);
#endif
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_o_in);
        reconfig_data_format_srcb(cb_o_in);
        for (uint32_t i = 0; i < 4; ++i)
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_o_in, i, i);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_a_loc);
        pack_tile_block(0, cb_a_loc, 4);
        tile_regs_release();
        cb_pop_front(cb_o_in, 4);
        cb_pop_front(cb_g_in, 4);
        cb_push_back(cb_a_loc, 4);

        reconfig_data_format(cb_w, cb_a);
        pack_reconfig_data_format(cb_out);
        mm_block_init_short(cb_a, cb_w, false, 1, 2, KT);
    }

    cb_wait_front(cb_a, 2 * KT);
    cb_wait_front(cb_w, KT);
    tile_regs_acquire();
    for (uint32_t k = 0; k < KT; ++k) {
        matmul_block(cb_a, cb_w, k, k, 0, false, 1, 2, KT);
    }
#ifdef HAS_RESID
    cb_wait_front(cb_resid, 2);
    binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid);
    reconfig_data_format_srcb(cb_resid);
    binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid, 0, 0);
    binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid, 1, 1);
    cb_pop_front(cb_resid, 2);
#endif
    tile_regs_commit();
    cb_reserve_back(cb_out, 2);
    tile_regs_wait();
    pack_tile_block(0, cb_out, 2);
    tile_regs_release();
    cb_push_back(cb_out, 2);
    cb_pop_front(cb_a, 2 * KT);
    cb_pop_front(cb_w, KT);
}
