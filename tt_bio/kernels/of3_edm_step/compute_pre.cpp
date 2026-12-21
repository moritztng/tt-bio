// SPDX-License-Identifier: Apache-2.0
// FPU of3_edm_pre compute (TRISC, fp32_dest_acc_en=True, HiFi4):
// Pass 1: partial mean = reduce_col(sum_i x[i] * m[i]) -> cb_mean_p
// Pass 2: single-acquire per tile:
//   DST0 = xn = (xc @ rt + tr) * m[i] + nz[i]   -> cb_xn (fp32)
//   DST1 = xnm = xn * m[i]                      -> cb_xnm (fp32)
//   DST2 = rl  = xnm * inv_s                    -> cb_rl (bf16)
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/reduce.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t tr_count = get_arg_val<uint32_t>(0);
    if (tr_count == 0) return;

    constexpr uint32_t cb_x      = tt::CBIndex::c_0;
    constexpr uint32_t cb_m      = tt::CBIndex::c_1;
    constexpr uint32_t cb_nz     = tt::CBIndex::c_2;
    constexpr uint32_t cb_rt     = tt::CBIndex::c_3;
    constexpr uint32_t cb_tr     = tt::CBIndex::c_4;
    constexpr uint32_t cb_invs   = tt::CBIndex::c_5;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_6;
    constexpr uint32_t cb_mean_p = tt::CBIndex::c_8;
    constexpr uint32_t cb_mean   = tt::CBIndex::c_9;
    constexpr uint32_t cb_xc     = tt::CBIndex::c_10;
    constexpr uint32_t cb_xn     = tt::CBIndex::c_11;
    constexpr uint32_t cb_xnm    = tt::CBIndex::c_12;
    constexpr uint32_t cb_rl     = tt::CBIndex::c_13;

    binary_op_init_common(cb_x, cb_m, cb_xc);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_x, tr_count);
    cb_wait_front(cb_m, tr_count);
    cb_wait_front(cb_nz, tr_count);
    cb_wait_front(cb_rt, 1);
    cb_wait_front(cb_tr, 1);
    cb_wait_front(cb_invs, 1);

    // Pass 1: accumulate x[i] * m[i] into cb_xc (1 tile fp32), then reduce_col -> cb_mean_p
    reconfig_data_format(cb_x, cb_m);
    pack_reconfig_data_format(cb_xc);
    cb_reserve_back(cb_xc, 1);
    tile_regs_acquire();
    mul_tiles_init(cb_x, cb_m);
    mul_tiles(cb_x, cb_m, 0, 0, 0);
    for (uint32_t i = 1; i < tr_count; ++i) {
        mul_tiles_init(cb_x, cb_m);
        mul_tiles(cb_x, cb_m, i, i, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_xc);
    tile_regs_release();
    cb_push_back(cb_xc, 1);

    cb_wait_front(cb_xc, 1);
    cb_reserve_back(cb_mean_p, 1);
    reconfig_data_format(cb_xc, cb_scaler);
    pack_reconfig_data_format(cb_mean_p);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_xc, cb_scaler, cb_mean_p);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_xc, cb_scaler, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_mean_p);
    tile_regs_release();
    reduce_uninit<true>();
    cb_push_back(cb_mean_p, 1);
    cb_pop_front(cb_xc, 1);

    // Pass 2: wait for broadcast mean tile, then compute (xn, xnm, rl) per tile
    cb_wait_front(cb_mean, 1);
    copy_dest_values_init();
    for (uint32_t i = 0; i < tr_count; ++i) {
        // xc = x[i] - mean
        reconfig_data_format(cb_x, cb_mean);
        pack_reconfig_data_format(cb_xc);
        cb_reserve_back(cb_xc, 1);
        sub_tiles_init(cb_x, cb_mean);
        tile_regs_acquire();
        sub_tiles(cb_x, cb_mean, i, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_xc);
        tile_regs_release();
        cb_push_back(cb_xc, 1);

        // Single-acquire: xn (DST 0), xnm (DST 1), rl (DST 2)
        cb_wait_front(cb_xc, 1);
        reconfig_data_format(cb_xc, cb_rt);
        cb_reserve_back(cb_xn, 1);
        cb_reserve_back(cb_xnm, 1);
        cb_reserve_back(cb_rl, 1);
        mm_init(cb_xc, cb_rt, cb_xn);
        tile_regs_acquire();
        matmul_tiles(cb_xc, cb_rt, 0, 0, 0);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_tr);
        binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_tr, 0, 0);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_m);
        binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_m, i, 0);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_nz);
        binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_nz, i, 0);
        copy_dest_values(0, 1);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_m);
        binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_m, i, 1);
        copy_dest_values(1, 2);
        binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_invs);
        binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_invs, 0, 2);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_xn);
        pack_tile(0, cb_xn);
        pack_tile(1, cb_xnm);
        pack_reconfig_data_format(cb_rl);
        pack_tile(2, cb_rl);
        tile_regs_release();
        cb_push_back(cb_xn, 1);
        cb_push_back(cb_xnm, 1);
        cb_push_back(cb_rl, 1);
        cb_pop_front(cb_xc, 1);
    }
    cb_pop_front(cb_x, tr_count);
    cb_pop_front(cb_m, tr_count);
    cb_pop_front(cb_nz, tr_count);
    cb_pop_front(cb_rt, 1);
    cb_pop_front(cb_tr, 1);
    cb_pop_front(cb_invs, 1);
    cb_pop_front(cb_mean, 1);
    cb_pop_front(cb_scaler, 1);
}
