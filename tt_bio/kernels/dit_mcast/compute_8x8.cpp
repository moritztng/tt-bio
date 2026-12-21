// SPDX-License-Identifier: Apache-2.0
// TRISC: 8x8 (64-core) Wormhole fp32-dest 2x3 matmul_block (as two 1x3 rows) with K_block L1 partial accumulation
// + fused gated residual (optional MM_GRES_SIG). Half-sync fp32 safe (max 3 DST tiles live).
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
    constexpr uint32_t in0_blk = 2 * KB;
    constexpr uint32_t in1_blk = 3 * KB;

    // ct_dim = 3, rt_dim = 1 (one row of 3 N-tiles per tile_regs_acquire -> fits half-sync fp32 DST[0..2])
    mm_block_init(cb_in0, cb_in1, cb_f32, false, 3, 1, KB);
#ifdef MM_GRES_SIG
#ifdef MM_GRES_SIG_BF16
    MATH((llk_math_eltwise_unary_sfpu_sigmoid_init<false>()));
#else
    MATH((ckernel::sfpu::_dit_ew_sfpu_init_()));
#endif
#endif

    for (uint32_t mc = 0; mc < M_CHUNKS; ++mc) {
#ifdef MM_GRES_SIG
        cb_wait_front(cb_gate, 6);
        reconfig_data_format_srca(cb_gate);
        pack_reconfig_data_format(cb_sig);
        copy_tile_to_dst_init_short(cb_gate);
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t base = h * 3;
            cb_reserve_back(cb_sig, 3);
            tile_regs_acquire();
            for (uint32_t i = 0; i < 3; ++i) copy_tile(cb_gate, base + i, i);
#ifdef MM_GRES_SIG_BF16
            for (uint32_t i = 0; i < 3; ++i)
                MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(i, VectorMode::RC)));
#else
            for (uint32_t i = 0; i < 3; ++i) dit_ew_f32_tile<0, 0, 2>(i);
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_sig, 3);
            tile_regs_release();
            cb_push_back(cb_sig, 3);
        }
        cb_pop_front(cb_gate, 6);
#endif
        reconfig_data_format(cb_in1, cb_in0);
        pack_reconfig_data_format(cb_f32);
        mm_block_init_short(cb_in0, cb_in1, false, 3, 1, KB);

        cb_reserve_back(cb_f32, 6);
        for (uint32_t b = 0; b < NB; ++b) {
            cb_wait_front(cb_in0, in0_blk);
            cb_wait_front(cb_in1, in1_blk);
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t a_off = h * KB;
                const uint32_t o_off = h * 3;
                tile_regs_acquire();
                for (uint32_t k = 0; k < KB; ++k) {
                    matmul_block(cb_in0, cb_in1, a_off + k, k * 3, 0, false, 3, 1, KB);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < 3; ++i) {
                    pack_tile<true>(i, cb_f32, o_off + i);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_in0, in0_blk);
            cb_pop_front(cb_in1, in1_blk);
            if (b == 0 && NB > 1) {
                PACK((llk_pack_reconfig_l1_acc(1)));
            }
        }
        cb_push_back(cb_f32, 6);
        if (NB > 1) {
            PACK((llk_pack_reconfig_l1_acc(0)));
        }

#ifdef MM_GRES_SIG
        constexpr uint32_t g_cb = cb_sig;
#else
        constexpr uint32_t g_cb = cb_gate;
#endif
        cb_wait_front(cb_f32, 6);
        cb_wait_front(g_cb, 6);
        cb_wait_front(cb_resid, 6);
        pack_reconfig_data_format(cb_out);

        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t base = h * 3;
            reconfig_data_format(cb_f32, g_cb);
            mul_tiles_init(cb_f32, g_cb);
            tile_regs_acquire();
            for (uint32_t i = 0; i < 3; ++i) {
                mul_tiles(cb_f32, g_cb, base + i, base + i, i);
            }
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid);
            reconfig_data_format_srcb(cb_resid);
            for (uint32_t i = 0; i < 3; ++i) {
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_resid, base + i, i);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, 3);
            tile_regs_wait();
            pack_tile_block(0, cb_out, 3);
            tile_regs_release();
            cb_push_back(cb_out, 3);
        }
        cb_pop_front(cb_f32, 6);
        cb_pop_front(g_cb, 6);
        cb_pop_front(cb_resid, 6);
    }
}
