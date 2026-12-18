// SPDX-License-Identifier: Apache-2.0
// TRISC: 8x12 (96-core) direct fp32-dest 2x2 matmul_block + fused gated residual epilogue
// (srcA set to fp32 via c_5 format descriptor for exact mm_gres bit-parity).
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_api.h"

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
    constexpr uint32_t blk_tiles = 2 * KB;

    mm_block_init(cb_in0, cb_in1, cb_out, false, 2, 2, KB);

    for (uint32_t mc = 0; mc < M_CHUNKS; ++mc) {
        if (mc > 0) {
            mm_block_init_short_with_dt(cb_in0, cb_in1, cb_resid, false, 2, 2, KB);
        }

        tile_regs_acquire();
        for (uint32_t b = 0; b < NB; ++b) {
            cb_wait_front(cb_in0, blk_tiles);
            cb_wait_front(cb_in1, blk_tiles);
            for (uint32_t k = 0; k < KB; ++k) {
                matmul_block(cb_in0, cb_in1, k, k * 2, 0, false, 2, 2, KB);
            }
            cb_pop_front(cb_in0, blk_tiles);
            cb_pop_front(cb_in1, blk_tiles);
        }

        cb_wait_front(cb_gate, 4);
        reconfig_data_format(cb_f32, cb_gate);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gate);
        for (uint32_t i = 0; i < 4; ++i) {
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gate, i, i);
        }
        cb_pop_front(cb_gate, 4);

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
