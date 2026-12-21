// Fused Atom SWA QK-RMSNorm (no gamma) + 3D RoPE v3 (batched 4 fp32 DST tiles/acquire, 2 for RoPE).
// Cuts tile_regs sync barriers from 40 -> 12 per row block (320 -> 96 per core at Na=4608).
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t QK = 2 * H;
    const uint32_t r_count = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_x = 0, cb_rot = 1, cb_cos = 2, cb_sin = 3, cb_scaler = 5, cb_eps = 6;
    constexpr uint32_t cb_out = 16, cb_tmp = 17, cb_var = 18, cb_rstd = 19, cb_x2 = 20;
    if (r_count == 0) {
        return;
    }
    binary_op_init_common(cb_x, cb_x, cb_x2);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t i = 0; i < r_count; ++i) {
        cb_wait_front(cb_cos, 1);
        cb_wait_front(cb_sin, 1);
        cb_wait_front(cb_x, QK);
        cb_wait_front(cb_rot, QK);

        // 1. x^2 for all QK tiles -> cb_x2 (fp32), 4 tiles per DST sync
        reconfig_data_format(cb_x, cb_x);
        pack_reconfig_data_format(cb_x2);
        mul_tiles_init(cb_x, cb_x);
        cb_reserve_back(cb_x2, QK);
        for (uint32_t t = 0; t < QK; t += 4) {
            const uint32_t n = (QK - t < 4) ? (QK - t) : 4;
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) mul_tiles(cb_x, cb_x, t + k, t + k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k, cb_x2, t + k);
            tile_regs_release();
        }
        cb_push_back(cb_x2, QK);

        // 2. mean(x^2) for all QK tiles -> cb_var (fp32), 4 tiles per DST sync
        cb_wait_front(cb_x2, QK);
        reconfig_data_format(cb_x2, cb_scaler);
        pack_reconfig_data_format(cb_var);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2, cb_scaler, cb_var);
        cb_reserve_back(cb_var, QK);
        for (uint32_t t = 0; t < QK; t += 4) {
            const uint32_t n = (QK - t < 4) ? (QK - t) : 4;
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) reduce_tile(cb_x2, cb_scaler, t + k, 0, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k, cb_var, t + k);
            tile_regs_release();
        }
        cb_push_back(cb_var, QK);
        reduce_uninit();
        cb_pop_front(cb_x2, QK);

        // 3. rsqrt(var + eps) for all QK tiles -> cb_rstd (fp32), 4 tiles per DST sync
        cb_wait_front(cb_var, QK);
        reconfig_data_format(cb_var, cb_eps);
        pack_reconfig_data_format(cb_rstd);
        add_tiles_init(cb_var, cb_eps);
        rsqrt_tile_init();
        cb_reserve_back(cb_rstd, QK);
        for (uint32_t t = 0; t < QK; t += 4) {
            const uint32_t n = (QK - t < 4) ? (QK - t) : 4;
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) {
                add_tiles(cb_var, cb_eps, t + k, 0, k);
                rsqrt_tile(k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k, cb_rstd, t + k);
            tile_regs_release();
        }
        cb_push_back(cb_rstd, QK);
        cb_pop_front(cb_var, QK);

        // 4. rope(x) = x * cos + rot * sin -> cb_tmp (fp32), 2 tiles per DST sync (regs 0,1 and 2,3)
        reconfig_data_format(cb_x, cb_cos);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_x, cb_cos);
        add_binary_tile_init();
        cb_reserve_back(cb_tmp, QK);
        for (uint32_t t = 0; t < QK; t += 2) {
            const uint32_t n = (QK - t < 2) ? (QK - t) : 2;
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) {
                mul_tiles(cb_x, cb_cos, t + k, 0, k * 2);
                mul_tiles(cb_rot, cb_sin, t + k, 0, k * 2 + 1);
                add_binary_tile(k * 2, k * 2 + 1, k * 2);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k * 2, cb_tmp, t + k);
            tile_regs_release();
        }
        cb_push_back(cb_tmp, QK);
        cb_pop_front(cb_x, QK);
        cb_pop_front(cb_rot, QK);
        cb_pop_front(cb_cos, 1);
        cb_pop_front(cb_sin, 1);

        // 5. rope(x) * rstd -> cb_out (bf16), 4 tiles per DST sync
        cb_wait_front(cb_tmp, QK);
        cb_wait_front(cb_rstd, QK);
        reconfig_data_format(cb_tmp, cb_rstd);
        pack_reconfig_data_format(cb_out);
        mul_bcast_cols_init_short(cb_tmp, cb_rstd);
        cb_reserve_back(cb_out, QK);
        for (uint32_t t = 0; t < QK; t += 4) {
            const uint32_t n = (QK - t < 4) ? (QK - t) : 4;
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) mul_tiles_bcast_cols(cb_tmp, cb_rstd, t + k, t + k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) pack_tile(k, cb_out, t + k);
            tile_regs_release();
        }
        cb_push_back(cb_out, QK);
        cb_pop_front(cb_tmp, QK);
        cb_pop_front(cb_rstd, QK);
    }
}
