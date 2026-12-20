// SPDX-License-Identifier: Apache-2.0
// TRISC: 8x12 (96-core) fp32-dest 2x2 matmul_block with K_block=4 L1 partial accumulation + fused gated residual
// (bit-exact with mm_gres: identical K_block=4 l1_acc fp32 reduction order and TF32 srcA multiply; optional MM_GRES_SIG).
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
    constexpr uint32_t KB = get_compile_time_arg_val(0);
    constexpr uint32_t NB = get_compile_time_arg_val(1);
    constexpr uint32_t M_CHUNKS = get_compile_time_arg_val(2);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_gate = tt::CBIndex::c_2;
    constexpr uint32_t cb_resid = tt::CBIndex::c_3;
    constexpr uint32_t cb_out = tt::CBIndex::c_4;
    constexpr uint32_t cb_f32 = tt::CBIndex::c_5;
    constexpr uint32_t cb_sig = tt::CBIndex::c_6;
    constexpr uint32_t blk_tiles = 2 * KB;

    mm_block_init(cb_in0, cb_in1, cb_f32, false, 2, 2, KB);
#ifdef MM_GRES_SIG
#ifdef MM_GRES_SIG_BF16
    MATH((llk_math_eltwise_unary_sfpu_sigmoid_init<false>()));
#else
    MATH((ckernel::sfpu::_dit_ew_sfpu_init_()));
#endif
#endif

    for (uint32_t mc = 0; mc < M_CHUNKS; ++mc) {
#ifdef MM_GRES_SIG
        // Compute exact fp32-DST sigmoid on preloaded gate while block-0 DRAM weights arrive!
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
#endif
        reconfig_data_format(cb_in1, cb_in0);
        pack_reconfig_data_format(cb_f32);
        mm_block_init_short(cb_in0, cb_in1, false, 2, 2, KB);

        cb_reserve_back(cb_f32, 4);
        for (uint32_t b = 0; b < NB; ++b) {
            cb_wait_front(cb_in0, blk_tiles);
            cb_wait_front(cb_in1, blk_tiles);
            tile_regs_acquire();
            for (uint32_t k = 0; k < KB; ++k) {
                matmul_block(cb_in0, cb_in1, k, k * 2, 0, false, 2, 2, KB);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 4; ++i) {
                pack_tile<true>(i, cb_f32, i);
            }
            tile_regs_release();
            cb_pop_front(cb_in0, blk_tiles);
            cb_pop_front(cb_in1, blk_tiles);
            if (b == 0 && NB > 1) {
                PACK((llk_pack_reconfig_l1_acc(1)));
            }
        }
        cb_push_back(cb_f32, 4);
        if (NB > 1) {
            PACK((llk_pack_reconfig_l1_acc(0)));
        }

#ifdef MM_GRES_SIG
        constexpr uint32_t g_cb = cb_sig;
#else
        constexpr uint32_t g_cb = cb_gate;
#endif
        cb_wait_front(cb_f32, 4);
        cb_wait_front(g_cb, 4);
        pack_reconfig_data_format(cb_out);
        reconfig_data_format(cb_f32, g_cb);
        mul_tiles_init(cb_f32, g_cb);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) {
            mul_tiles(cb_f32, g_cb, i, i, i);
        }
        cb_pop_front(cb_f32, 4);
        cb_pop_front(g_cb, 4);

        cb_wait_front(cb_resid, 4);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid);
        reconfig_data_format_srcb(cb_resid);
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
}
