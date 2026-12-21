// SPDX-License-Identifier: Apache-2.0
// TRISC: fused single-pass LN+linear on cat([zij [1,N1,N2,128], relpos [1,N1,N2,139]]):
//   y = x @ wgc (pre-centered wgc = lnw*wz - mean_k(lnw*wz), fp32 DST acc)
//   rstd = rsqrt(max(sum(x^2)/267 - (sum(x)/267)^2, 0) + 1e-5) (fp32)
//   out = bf16(y * rstd)
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"

void kernel_main() {
    constexpr uint32_t NT_TOT     = get_compile_time_arg_val(0); // 9
    constexpr uint32_t NT_O       = get_compile_time_arg_val(1); // 4
    constexpr uint32_t N_ROWS     = get_compile_time_arg_val(2);
    constexpr uint32_t N_CORES    = get_compile_time_arg_val(3);
    constexpr uint32_t INV_K_BITS = get_compile_time_arg_val(4); // fp32 bits of 1/267.0
    constexpr uint32_t EPS_BITS   = get_compile_time_arg_val(5); // fp32 bits of 1e-5
    const uint32_t cid = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_x    = tt::CBIndex::c_0; // bf16, 2 * NT_TOT
    constexpr uint32_t cb_ones = tt::CBIndex::c_1; // bf16, 1 (all 1.0f)
    constexpr uint32_t cb_w    = tt::CBIndex::c_2; // bf16, NT_TOT * NT_O
    constexpr uint32_t cb_tmp  = tt::CBIndex::c_3; // fp32, 2 (sum, sumsq)
    constexpr uint32_t cb_y    = tt::CBIndex::c_4; // fp32, NT_O
    constexpr uint32_t cb_rstd = tt::CBIndex::c_5; // fp32, 1
    constexpr uint32_t cb_out  = tt::CBIndex::c_6; // bf16, 2 * NT_O

    const uint32_t rows_base = N_ROWS / N_CORES;
    const uint32_t rows_rem  = N_ROWS % N_CORES;
    const uint32_t my_rows   = rows_base + (cid < rows_rem ? 1 : 0);

    binary_op_init_common(cb_x, cb_ones, cb_tmp);
    cb_wait_front(cb_ones, 1);
    cb_wait_front(cb_w, NT_TOT * NT_O);

    for (uint32_t ri = 0; ri < my_rows; ++ri) {
        cb_wait_front(cb_x, NT_TOT);

        // Stage A: y[0..NT_O-1] = x[0..NT_TOT-1] @ wgc[0..NT_TOT-1, 0..NT_O-1] in fp32 DST.
        cb_reserve_back(cb_y, NT_O);
        reconfig_data_format(cb_w, cb_x);
        pack_reconfig_data_format(cb_y);
        tile_regs_acquire();
        mm_init_short(cb_x, cb_w, 0);
        for (uint32_t k = 0; k < NT_TOT; ++k) {
            for (uint32_t j = 0; j < NT_O; ++j) {
                matmul_tiles(cb_x, cb_w, k, k * NT_O + j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < NT_O; ++j) {
            pack_tile(j, cb_y);
        }
        tile_regs_release();
        cb_push_back(cb_y, NT_O);

        // Stage B: sum(x) and sum(x^2) into cb_tmp[0..1] (fp32), then release cb_x early.
        cb_reserve_back(cb_tmp, 2);
        reconfig_data_format(cb_x, cb_ones);
        pack_reconfig_data_format(cb_tmp);
        tile_regs_acquire();
        mul_tiles_init(cb_x, cb_ones);
        MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, MathFidelity::HiFi4>(cb_x, cb_ones, 1)));
        for (uint32_t k = 0; k < NT_TOT; ++k) {
            UNPACK((llk_unpack_AB<NONE>(cb_x, cb_ones, k, 0)));
            MATH((llk_math_eltwise_binary<ELWMUL, NONE, DST_ACCUM_MODE, MathFidelity::HiFi4, EltwiseBinaryReuseDestType::NONE>(cb_x, cb_ones, 0, k == 0)));
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_tmp);
        tile_regs_release();

        reconfig_data_format(cb_x, cb_x);
        tile_regs_acquire();
        mul_tiles_init(cb_x, cb_x);
        MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, MathFidelity::HiFi4>(cb_x, cb_x, 1)));
        for (uint32_t k = 0; k < NT_TOT; ++k) {
            UNPACK((llk_unpack_AB<NONE>(cb_x, cb_x, k, k)));
            MATH((llk_math_eltwise_binary<ELWMUL, NONE, DST_ACCUM_MODE, MathFidelity::HiFi4, EltwiseBinaryReuseDestType::NONE>(cb_x, cb_x, 0, k == 0)));
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_tmp);
        tile_regs_release();

        cb_push_back(cb_tmp, 2);
        cb_pop_front(cb_x, NT_TOT);

        // Stage C: reduce cols via matmul @ cb_ones and compute rstd in fp32.
        cb_wait_front(cb_tmp, 2);
        cb_reserve_back(cb_rstd, 1);
        reconfig_data_format(cb_ones, cb_tmp);
        pack_reconfig_data_format(cb_rstd);
        tile_regs_acquire();
        UNPACK((llk_unpack_AB_matmul_init(cb_tmp, cb_ones, 0)));
        MATH((llk_math_matmul_init<MathFidelity::HiFi4, 0>(cb_tmp, cb_ones, 0)));
        UNPACK((llk_unpack_AB_matmul(cb_tmp, cb_ones, 0, 0)));
        MATH((llk_math_matmul<MathFidelity::HiFi4, 0>(0)));
        UNPACK((llk_unpack_AB_matmul(cb_tmp, cb_ones, 1, 0)));
        MATH((llk_math_matmul<MathFidelity::HiFi4, 0>(1)));
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_K_BITS);
        mul_unary_tile(1, INV_K_BITS);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 0);
        sub_binary_tile_init();
        sub_binary_tile(1, 0, 1);
        relu_tile_init();
        relu_tile(1);
        binop_with_scalar_tile_init();
        add_unary_tile(1, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(1, cb_rstd);
        tile_regs_release();
        cb_push_back(cb_rstd, 1);
        cb_pop_front(cb_tmp, 2);

        // Stage D: out[0..NT_O-1] = bf16(cb_y[j] * cb_rstd[0]).
        cb_wait_front(cb_y, NT_O);
        cb_wait_front(cb_rstd, 1);
        cb_reserve_back(cb_out, NT_O);
        reconfig_data_format(cb_y, cb_rstd);
        pack_reconfig_data_format(cb_out);
        tile_regs_acquire();
        mul_tiles_init(cb_y, cb_rstd);
        for (uint32_t j = 0; j < NT_O; ++j) {
            mul_tiles(cb_y, cb_rstd, j, 0, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < NT_O; ++j) {
            pack_tile(j, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, NT_O);
        cb_pop_front(cb_y, NT_O);
        cb_pop_front(cb_rstd, 1);
    }
    cb_pop_front(cb_ones, 1);
    cb_pop_front(cb_w, NT_TOT * NT_O);
}
