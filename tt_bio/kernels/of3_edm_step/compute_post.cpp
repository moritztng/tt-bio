// SPDX-License-Identifier: Apache-2.0
// FPU of3_edm_post compute (TRISC, fp32_dest_acc_en=True, HiFi4):
//   ALG_UPD == 1: xo = xnm * alpha + (ru * m) * beta
//   ALG_UPD == 0: xd = (xnm * c_skip + ru * c_out) * m; xo = xn + (xn - xd) * (h * inv_t)
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t tr_count = get_arg_val<uint32_t>(0);
    constexpr uint32_t ALG_UPD = get_compile_time_arg_val(0);
    if (tr_count == 0) return;

    constexpr uint32_t cb_ru  = tt::CBIndex::c_0;
    constexpr uint32_t cb_xnm = tt::CBIndex::c_1;
    constexpr uint32_t cb_m   = tt::CBIndex::c_2;
    constexpr uint32_t cb_xn  = tt::CBIndex::c_3;
    constexpr uint32_t cb_c0  = tt::CBIndex::c_4;
    constexpr uint32_t cb_c1  = tt::CBIndex::c_5;
    constexpr uint32_t cb_c2  = tt::CBIndex::c_6;
    constexpr uint32_t cb_xo  = tt::CBIndex::c_8;

    binary_op_init_common(cb_xnm, cb_m, cb_xo);
    pack_reconfig_data_format(cb_xo);
    cb_wait_front(cb_ru, tr_count);
    cb_wait_front(cb_xnm, tr_count);
    cb_wait_front(cb_m, tr_count);
    cb_wait_front(cb_c0, 1);
    cb_wait_front(cb_c1, 1);
    if constexpr (ALG_UPD == 0) {
        cb_wait_front(cb_xn, tr_count);
        cb_wait_front(cb_c2, 1);
    }

    for (uint32_t i = 0; i < tr_count; ++i) {
        cb_reserve_back(cb_xo, 1);
        tile_regs_acquire();
        if constexpr (ALG_UPD == 1) {
            // DST 0 = ru * m * beta
            reconfig_data_format_srca(cb_ru);
            copy_tile_to_dst_init_short(cb_ru);
            copy_tile(cb_ru, i, 0);
            reconfig_data_format_srcb(cb_m);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_m);
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_m, i, 0);
            reconfig_data_format_srcb(cb_c1);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_c1);
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_c1, 0, 0);
            // DST 1 = xnm * alpha
            reconfig_data_format_srca(cb_xnm);
            copy_tile_to_dst_init_short(cb_xnm);
            copy_tile(cb_xnm, i, 1);
            reconfig_data_format_srcb(cb_c0);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_c0);
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_c0, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        } else {
            // DST 0 = ru * c_out
            reconfig_data_format_srca(cb_ru);
            copy_tile_to_dst_init_short(cb_ru);
            copy_tile(cb_ru, i, 0);
            reconfig_data_format_srcb(cb_c1);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_c1);
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_c1, 0, 0);
            // DST 1 = xnm * c_skip
            reconfig_data_format_srca(cb_xnm);
            copy_tile_to_dst_init_short(cb_xnm);
            copy_tile(cb_xnm, i, 1);
            reconfig_data_format_srcb(cb_c0);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_c0);
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_c0, 0, 1);
            // DST 0 = xd = (DST0 + DST1) * m
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            reconfig_data_format_srcb(cb_m);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_m);
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_m, i, 0);
            // DST 1 = xn; DST 0 = (xn - xd) * (h * inv_t) + xn
            reconfig_data_format_srca(cb_xn);
            copy_tile_to_dst_init_short(cb_xn);
            copy_tile(cb_xn, i, 1);
            sub_binary_tile_init();
            sub_binary_tile(1, 0, 0);
            reconfig_data_format_srcb(cb_c2);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_c2);
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_c2, 0, 0);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_xo);
        tile_regs_release();
        cb_push_back(cb_xo, 1);
    }
    cb_pop_front(cb_ru, tr_count);
    cb_pop_front(cb_xnm, tr_count);
    cb_pop_front(cb_m, tr_count);
    cb_pop_front(cb_c0, 1);
    cb_pop_front(cb_c1, 1);
    if constexpr (ALG_UPD == 0) {
        cb_pop_front(cb_xn, tr_count);
        cb_pop_front(cb_c2, 1);
    }
}
