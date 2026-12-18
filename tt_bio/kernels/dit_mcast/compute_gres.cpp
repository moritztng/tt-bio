// SPDX-License-Identifier: Apache-2.0
// TRISC: Direct fp32-dest full-K matmul (pm <= 4, pn = 1) + fused gated residual epilogue.
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_api.h"

void kernel_main() {
    constexpr uint32_t KB = get_compile_time_arg_val(0);
    constexpr uint32_t NB = get_compile_time_arg_val(1);
    constexpr uint32_t PM_CHUNK = get_compile_time_arg_val(2);

    const uint32_t pm = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_gate = tt::CBIndex::c_2;
    constexpr uint32_t cb_resid = tt::CBIndex::c_3;
    constexpr uint32_t cb_out = tt::CBIndex::c_4;

    const uint32_t init_ch = pm < PM_CHUNK ? pm : PM_CHUNK;
    mm_block_init(cb_in0, cb_in1, cb_out, false, /*ct_dim=*/1, /*rt_dim=*/init_ch, /*kt_dim=*/KB);

    for (uint32_t mo = 0; mo < pm; mo += PM_CHUNK) {
        const uint32_t ch = (pm - mo) < PM_CHUNK ? (pm - mo) : PM_CHUNK;
        const uint32_t blk_tiles = ch * KB;

        if (mo > 0) {
            mm_block_init_short(cb_in0, cb_in1, false, /*ct_dim=*/1, /*rt_dim=*/ch, /*kt_dim=*/KB);
            reconfig_data_format(cb_in1, cb_in0);
        }

        tile_regs_acquire();
        for (uint32_t b = 0; b < NB; ++b) {
            cb_wait_front(cb_in0, blk_tiles);
            cb_wait_front(cb_in1, KB);
            for (uint32_t k = 0; k < KB; ++k) {
                matmul_block(cb_in0, cb_in1, k, k, 0, false, /*ct_dim=*/1, /*rt_dim=*/ch, /*kt_dim=*/KB);
            }
            cb_pop_front(cb_in0, blk_tiles);
            cb_pop_front(cb_in1, KB);
        }

        cb_wait_front(cb_gate, ch);
        // Set BOTH srcA and srcB data format to bf16 (cb_in1 was bfp8_b on srcA!)
        reconfig_data_format(cb_gate, cb_gate);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gate);
        for (uint32_t m = 0; m < ch; ++m) {
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gate, m, m);
        }
        cb_pop_front(cb_gate, ch);

        cb_wait_front(cb_resid, ch);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid);
        reconfig_data_format_srcb(cb_resid);
        for (uint32_t m = 0; m < ch; ++m) {
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_resid, m, m);
        }
        cb_pop_front(cb_resid, ch);

        tile_regs_commit();
        cb_reserve_back(cb_out, ch);
        tile_regs_wait();
        pack_tile_block(0, cb_out, ch);
        tile_regs_release();
        cb_push_back(cb_out, ch);
    }
}
