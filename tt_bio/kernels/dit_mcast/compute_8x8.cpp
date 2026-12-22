// SPDX-License-Identifier: Apache-2.0
// TRISC: 8x8 (64-core) Wormhole/Blackhole fp32-dest 2xCW matmul_block (2 subblocks of 1xCW so half-sync fp32 Dest
// holds up to CW=4 tiles/subblock) with K_block=KB L1 partial accumulation + fused gated residual.
// Bit-exact with mm_gres (2, 4, 3, 1, 3) when CW=3, KB=4. Optional MM_GRES_SIG computes sigmoid during blk-0 DRAM read.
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
    constexpr uint32_t KB = get_compile_time_arg_val(0);
    constexpr uint32_t NB = get_compile_time_arg_val(1);
    constexpr uint32_t M_CHUNKS = get_compile_time_arg_val(2);
    constexpr uint32_t CW = get_compile_time_arg_val(3);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_gate = tt::CBIndex::c_2;
    constexpr uint32_t cb_resid = tt::CBIndex::c_3;
    constexpr uint32_t cb_out = tt::CBIndex::c_4;
    constexpr uint32_t cb_f32 = tt::CBIndex::c_5;
    constexpr uint32_t cb_sig = tt::CBIndex::c_6;
#ifdef MM_GRES_IN_GATE
    constexpr uint32_t cb_o_raw = tt::CBIndex::c_7;
    constexpr uint32_t cb_g_raw = tt::CBIndex::c_8;
    constexpr uint32_t cb_xg = tt::CBIndex::c_9;
#endif
    constexpr uint32_t in0_blk_tiles = 2 * KB;
    constexpr uint32_t in1_blk_tiles = CW * KB;
    constexpr uint32_t out_tiles = 2 * CW;

    mm_block_init(cb_in0, cb_in1, cb_f32, false, CW, 1, KB);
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

    for (uint32_t mc = 0; mc < M_CHUNKS; ++mc) {
#ifdef MM_GRES_SIG
        // Compute sigmoid on preloaded 2xCW gate tiles in two 1xCW Dest batches while block-0 DRAM weights arrive.
        cb_wait_front(cb_gate, out_tiles);
        cb_reserve_back(cb_sig, out_tiles);
        reconfig_data_format_srca(cb_gate);
        pack_reconfig_data_format(cb_sig);
        copy_tile_to_dst_init_short(cb_gate);
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t base = h * CW;
            tile_regs_acquire();
            for (uint32_t c = 0; c < CW; ++c) copy_tile(cb_gate, base + c, c);
#ifdef MM_GRES_SIG_BF16
#ifdef MM_GRES_SIG_POLY
            sigmoid_poly_init<2>();
            for (uint32_t c = 0; c < CW; ++c)
                sigmoid_poly_tile_noinit<2>(c);
#else
            for (uint32_t c = 0; c < CW; ++c)
                MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(c, VectorMode::RC)));
#endif
#else
            for (uint32_t c = 0; c < CW; ++c) dit_ew_f32_tile<0, 0, 2>(c);
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < CW; ++c) pack_tile<true>(c, cb_sig, base + c);
            tile_regs_release();
        }
        cb_pop_front(cb_gate, out_tiles);
        cb_push_back(cb_sig, out_tiles);
#endif
#ifdef MM_GRES_IN_GATE
        cb_wait_front(cb_o_raw, in0_blk_tiles);
        cb_wait_front(cb_g_raw, in0_blk_tiles);
        cb_reserve_back(cb_xg, in0_blk_tiles);
#ifdef MM_GRES_IN_GATE_PRESIG
        reconfig_data_format(cb_o_raw, cb_g_raw);
        pack_reconfig_data_format(cb_xg);
        mul_tiles_init(cb_o_raw, cb_g_raw);
        for (uint32_t j = 0; j < in0_blk_tiles; j += 4) {
            const uint32_t n = (in0_blk_tiles - j < 4) ? (in0_blk_tiles - j) : 4;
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
        for (uint32_t j = 0; j < in0_blk_tiles; j += 2) {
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
        cb_pop_front(cb_o_raw, in0_blk_tiles);
        cb_pop_front(cb_g_raw, in0_blk_tiles);
        cb_push_back(cb_xg, in0_blk_tiles);
#endif
        reconfig_data_format(cb_in1, cb_in0);
        pack_reconfig_data_format(cb_f32);
        mm_block_init_short(cb_in0, cb_in1, false, CW, 1, KB);

        cb_reserve_back(cb_f32, out_tiles);
        for (uint32_t b = 0; b < NB; ++b) {
            cb_wait_front(cb_in0, in0_blk_tiles);
            cb_wait_front(cb_in1, in1_blk_tiles);
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t a_off = h * KB;
                const uint32_t o_off = h * CW;
                tile_regs_acquire();
                for (uint32_t k = 0; k < KB; ++k) {
                    matmul_block(cb_in0, cb_in1, a_off + k, k * CW, 0, false, CW, 1, KB);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < CW; ++c) {
                    pack_tile<true>(c, cb_f32, o_off + c);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_in0, in0_blk_tiles);
            cb_pop_front(cb_in1, in1_blk_tiles);
            if (b == 0 && NB > 1) {
                PACK((llk_pack_reconfig_l1_acc(1)));
            }
        }
        cb_push_back(cb_f32, out_tiles);
        if (NB > 1) {
            PACK((llk_pack_reconfig_l1_acc(0)));
        }

#ifdef MM_GRES_SIG
        constexpr uint32_t g_cb = cb_sig;
#else
        constexpr uint32_t g_cb = cb_gate;
#endif
        cb_wait_front(cb_f32, out_tiles);
        cb_wait_front(g_cb, out_tiles);
        cb_wait_front(cb_resid, out_tiles);
        cb_reserve_back(cb_out, out_tiles);
        pack_reconfig_data_format(cb_out);

        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t base = h * CW;
            reconfig_data_format(cb_f32, g_cb);
            mul_tiles_init(cb_f32, g_cb);
            tile_regs_acquire();
            for (uint32_t c = 0; c < CW; ++c) {
                mul_tiles(cb_f32, g_cb, base + c, base + c, c);
            }

            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid);
            reconfig_data_format_srcb(cb_resid);
            for (uint32_t c = 0; c < CW; ++c) {
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid, base + c, c);
            }

            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < CW; ++c) {
                pack_tile<true>(c, cb_out, base + c);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_f32, out_tiles);
        cb_pop_front(g_cb, out_tiles);
        cb_pop_front(cb_resid, out_tiles);
        cb_push_back(cb_out, out_tiles);
    }
}
