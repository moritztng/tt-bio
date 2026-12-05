// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_opm forward compute:
//   OPM_ADD=0 (hadamard): z_out[b, i, j, c] = z[b, i, j, c] + pj[b, i, c] * pi[b, j, c]
//   OPM_ADD=1 (add):      z_out[b, i, j, c] = z[b, i, j, c] + pj[b, i, c] + pi[b, j, c]
// OPM_BF16=0: z is fp32 (UnpackToDestFp32), writes fp32 z_out (cb_out=16) and RNE bf16 zb (cb_lo=17).
// OPM_BF16=1: z is bf16, writes RNE bf16 z_out (cb_out=16) only.
#ifndef OPM_BF16
#define OPM_BF16 0
#endif
#ifndef OPM_ADD
#define OPM_ADD 0
#endif

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void popm_rne_bf16_in_place() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt v = sfpi::dst_reg[0];
        sfpi::vInt lsb = (v >> 16) & 1;
        v = v + 0x7fff + lsb;
        sfpi::dst_reg[0] = v & static_cast<int>(0xFFFF0000);
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
#endif

static_assert(DST_ACCUM_MODE == 1, "rfd4_pair_opm fwd needs 32-bit DEST (fp32_dest_acc_en)");

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(2);
    constexpr uint32_t GRAN = get_compile_time_arg_val(3);

    constexpr uint32_t cb_z = 0;
    constexpr uint32_t cb_pi = 1;
    constexpr uint32_t cb_pj = 2;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t cb_lo = 17;
    constexpr uint32_t ROW_TILES = NT * KT;

    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);

    binary_op_init_common(cb_pi, cb_pj, cb_out);
    uint32_t cur_b = 0xFFFFFFFF;

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t bi = row0 + r;
        const uint32_t b = bi / N;
        if (b != cur_b) {
            if (cur_b != 0xFFFFFFFF) {
                cb_pop_front(cb_pi, ROW_TILES);
            }
            cb_wait_front(cb_pi, ROW_TILES);
            cur_b = b;
        }
        cb_wait_front(cb_pj, KT);

        for (uint32_t t0 = 0; t0 < ROW_TILES; t0 += GRAN) {
            cb_wait_front(cb_z, GRAN);
            cb_reserve_back(cb_out, GRAN);
#if !OPM_BF16
            cb_reserve_back(cb_lo, GRAN);
#endif
            for (uint32_t k = 0; k < GRAN; ++k) {
                const uint32_t tile_idx = t0 + k;
                const uint32_t ct = tile_idx % KT;

                tile_regs_acquire();
                copy_tile_to_dst_init_short_with_dt(cb_pi, cb_z);
                copy_tile(cb_z, k, 0);
#if OPM_ADD
                copy_tile_to_dst_init_short_with_dt(cb_z, cb_pi);
                copy_tile(cb_pi, tile_idx, 1);
                copy_tile_to_dst_init_short_with_dt(cb_pi, cb_pj);
                copy_tile(cb_pj, ct, 2);
                add_binary_tile_init();
                add_binary_tile(1, 2, 1);
#else
                reconfig_data_format(cb_pi, cb_pj);
                mul_bcast_rows_init_short(cb_pi, cb_pj);
                mul_tiles_bcast_rows(cb_pi, cb_pj, tile_idx, ct, 1);
#endif
                add_binary_tile_init();
#if !OPM_BF16
                add_binary_tile(0, 1, 2);
#endif
                add_binary_tile(0, 1, 0);
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                    ckernel::sfpu::popm_rne_bf16_in_place<false>, 0,
                    static_cast<int>(VectorMode::RC))));

                tile_regs_commit();
                tile_regs_wait();
#if OPM_BF16
                pack_tile(0, cb_out);
#else
                pack_reconfig_data_format(cb_out);
                pack_tile(2, cb_out);
                pack_reconfig_data_format(cb_lo);
                pack_tile(0, cb_lo);
#endif
                tile_regs_release();
            }

            cb_pop_front(cb_z, GRAN);
            cb_push_back(cb_out, GRAN);
#if !OPM_BF16
            cb_push_back(cb_lo, GRAN);
#endif
        }

        cb_pop_front(cb_pj, KT);
    }

    if (cur_b != 0xFFFFFFFF) {
        cb_pop_front(cb_pi, ROW_TILES);
    }
}
