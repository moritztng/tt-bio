// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused rms_norm + addcmul_at compute:
//   an  = a * rsqrt(mean(a^2) + eps)          (rounded to bf16, matching ttnn.rms_norm)
//   out = x[.., x_off:x_off+W] + an * (SIG_Z ? sigmoid(z[.., z_off:z_off+W]) : z[.., z_off:z_off+W])
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#ifdef RMS_ADDCMUL_SIG_Z
#include "../dit_ew_f32/dit_ew_sfpu.hpp"
#endif

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t WT = get_compile_time_arg_val(1);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(2);

    constexpr uint32_t cb_a = 0, cb_scaler = 1, cb_tmp = 2, cb_rstd = 3, cb_an = 4;
    constexpr uint32_t cb_x = 5, cb_z = 6, cb_out = 16;

    binary_op_init_common(cb_a, cb_a, cb_tmp);
#ifdef RMS_ADDCMUL_SIG_Z
    MATH((ckernel::sfpu::_dit_ew_sfpu_init_()));
#endif

    cb_wait_front(cb_scaler, 1);

    for (uint32_t ri = 0; ri < num_rows; ++ri) {
        cb_wait_front(cb_a, WT);

        // Pass 1: sum_{i=0..WT-1} a[i]^2 into fp32 DEST 0, pack to cb_tmp.
        reconfig_data_format(cb_a, cb_a);
        pack_reconfig_data_format(cb_tmp);
        cb_reserve_back(cb_tmp, 1);
        tile_regs_acquire();
        mul_tiles_init(cb_a, cb_a);
        MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(cb_a, cb_a, false)));
        MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4, EltwiseBinaryReuseDestType::NONE>(cb_a, cb_a, 0, true)));
        UNPACK((llk_unpack_AB<BroadcastType::NONE>(cb_a, cb_a, 0, 0)));
        if constexpr (WT > 1) {
            MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(cb_a, cb_a, true)));
            for (uint32_t i = 1; i < WT; ++i) {
                MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4, EltwiseBinaryReuseDestType::NONE>(cb_a, cb_a, 0, true)));
                UNPACK((llk_unpack_AB<BroadcastType::NONE>(cb_a, cb_a, i, i)));
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_tmp);
        tile_regs_release();
        cb_push_back(cb_tmp, 1);

        // Pass 2: rstd = rsqrt(tmp @ scaler + eps) in fp32, every column holds the row rstd.
        reconfig_data_format(cb_scaler, cb_tmp);
        pack_reconfig_data_format(cb_rstd);
        cb_wait_front(cb_tmp, 1);
        cb_reserve_back(cb_rstd, 1);
        tile_regs_acquire();
        UNPACK((llk_unpack_AB_matmul_init(cb_tmp, cb_scaler, 0)));
        MATH((llk_math_matmul_init<MathFidelity::HiFi4, 0>(cb_tmp, cb_scaler, 0)));
        UNPACK((llk_unpack_AB_matmul(cb_tmp, cb_scaler, 0, 0)));
        MATH((llk_math_matmul<MathFidelity::HiFi4, 0>(0)));
        binop_with_scalar_tile_init();
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
#ifdef RMS_ADDCMUL_SIG_Z
        MATH((ckernel::sfpu::_dit_ew_sfpu_init_()));
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rstd);
        tile_regs_release();
        cb_push_back(cb_rstd, 1);
        cb_pop_front(cb_tmp, 1);

        // Pass 3: an = a * rstd (bf16), then out = x + an * (sig(z) or z).
        cb_wait_front(cb_rstd, 1);
        for (uint32_t c0 = 0; c0 < WT; c0 += GRAN) {
            const uint32_t n = (WT - c0 < GRAN) ? (WT - c0) : GRAN;

            reconfig_data_format(cb_a, cb_rstd);
            pack_reconfig_data_format(cb_an);
            cb_reserve_back(cb_an, n);
            tile_regs_acquire();
            mul_tiles_init(cb_a, cb_rstd);
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles(cb_a, cb_rstd, c0 + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_an);
            tile_regs_release();
            cb_push_back(cb_an, n);

            cb_wait_front(cb_an, n);
            cb_wait_front(cb_x, n);
            cb_wait_front(cb_z, n);
            cb_reserve_back(cb_out, n);
            tile_regs_acquire();
#ifdef RMS_ADDCMUL_SIG_Z
            reconfig_data_format_srca(cb_z);
            pack_reconfig_data_format(cb_out);
            copy_tile_to_dst_init_short(cb_z);
            for (uint32_t j = 0; j < n; ++j) copy_tile(cb_z, j, j);
            for (uint32_t j = 0; j < n; ++j) dit_ew_f32_tile<0, 0, 2>(j);
            reconfig_data_format_srcb(cb_an);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_an);
            for (uint32_t j = 0; j < n; ++j)
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_an, j, j);
#else
            reconfig_data_format(cb_an, cb_z);
            pack_reconfig_data_format(cb_out);
            mul_tiles_init(cb_an, cb_z);
            for (uint32_t j = 0; j < n; ++j) mul_tiles(cb_an, cb_z, j, j, j);
#endif
            reconfig_data_format_srcb(cb_x);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x);
            for (uint32_t j = 0; j < n; ++j)
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x, j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_out);
            tile_regs_release();

            cb_pop_front(cb_an, n);
            cb_pop_front(cb_x, n);
            cb_pop_front(cb_z, n);
            cb_push_back(cb_out, n);
        }

        cb_pop_front(cb_a, WT);
        cb_pop_front(cb_rstd, 1);
    }
}
