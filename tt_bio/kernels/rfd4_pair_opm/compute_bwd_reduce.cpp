// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_opm backward Stage 2 compute:
// - If DO_PI: sums c_count fp32 partial tiles from cb_dpi_in (c_0) in batches of RED_BATCH=3
//   into exact fp32 DST[0], optionally RNE-rounds to bf16 (PI_BF16=1), packs to cb_dpi_out (c_16).
// - If DO_PJ: copies fp32 tile from cb_dpj_in (c_1) to DEST, optionally RNE-rounds to bf16 (PJ_BF16=1),
//   packs to cb_dpj_out (c_17).
// Per-core runtime args: [cid, num_tiles, (tid, c_start, c_count) x num_tiles].
#ifndef DO_PI
#define DO_PI 1
#endif
#ifndef DO_PJ
#define DO_PJ 1
#endif
#ifndef PI_BF16
#define PI_BF16 1
#endif
#ifndef PJ_BF16
#define PJ_BF16 1
#endif

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

#if (DO_PI && PI_BF16) || (DO_PJ && PJ_BF16)
#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void popm_red_rne_bf16_in_place() {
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
#endif

static_assert(DST_ACCUM_MODE == 1, "rfd4_pair_opm bwd_reduce needs 32-bit DEST (fp32_dest_acc_en)");

void kernel_main() {
    constexpr uint32_t cb_dpi_in = 0;
    constexpr uint32_t cb_dpj_in = 1;
    constexpr uint32_t cb_dpi_out = 16;
    constexpr uint32_t cb_dpj_out = 17;
    constexpr uint32_t RED_BATCH = 3;

    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

#if DO_PI
    binary_op_init_common(cb_dpi_in, cb_dpi_in, cb_dpi_out);
    reconfig_data_format_srca(cb_dpi_in);
#else
    binary_op_init_common(cb_dpj_in, cb_dpj_in, cb_dpj_out);
    reconfig_data_format_srca(cb_dpj_in);
#endif

    for (uint32_t idx = 0; idx < num_tiles; ++idx) {
        const uint32_t c_count = get_arg_val<uint32_t>(2 + idx * 3 + 2);

#if DO_PI
        {
            cb_reserve_back(cb_dpi_out, 1);
            tile_regs_acquire();

            uint32_t c0 = 0;
            {
                const uint32_t cnt = (c_count < RED_BATCH) ? c_count : RED_BATCH;
                cb_wait_front(cb_dpi_in, RED_BATCH);
                copy_tile_to_dst_init_short(cb_dpi_in);
                for (uint32_t k = 0; k < cnt; ++k) {
                    copy_tile(cb_dpi_in, k, k);
                }
                cb_pop_front(cb_dpi_in, RED_BATCH);
                if (cnt > 1) {
                    add_binary_tile_init();
                    for (uint32_t k = 1; k < cnt; ++k) {
                        add_binary_tile(0, k, 0);
                    }
                }
                c0 = cnt;
            }

            while (c0 < c_count) {
                const uint32_t rem = c_count - c0;
                const uint32_t cnt = (rem < RED_BATCH) ? rem : RED_BATCH;
                cb_wait_front(cb_dpi_in, RED_BATCH);
                copy_tile_to_dst_init_short(cb_dpi_in);
                for (uint32_t k = 0; k < cnt; ++k) {
                    copy_tile(cb_dpi_in, k, 1 + k);
                }
                cb_pop_front(cb_dpi_in, RED_BATCH);
                add_binary_tile_init();
                for (uint32_t k = 0; k < cnt; ++k) {
                    add_binary_tile(0, 1 + k, 0);
                }
                c0 += cnt;
            }
#if PI_BF16
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                ckernel::sfpu::popm_red_rne_bf16_in_place<false>, 0,
                static_cast<int>(VectorMode::RC))));
#endif
            tile_regs_commit();
            tile_regs_wait();
#if DO_PJ && (PI_BF16 != PJ_BF16)
            pack_reconfig_data_format(cb_dpi_out);
#endif
            pack_tile(0, cb_dpi_out);
            tile_regs_release();
            cb_push_back(cb_dpi_out, 1);
        }
#endif

#if DO_PJ
        {
            cb_wait_front(cb_dpj_in, 1);
            cb_reserve_back(cb_dpj_out, 1);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_dpj_in);
            copy_tile(cb_dpj_in, 0, 0);
#if PJ_BF16
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                ckernel::sfpu::popm_red_rne_bf16_in_place<false>, 0,
                static_cast<int>(VectorMode::RC))));
#endif
            tile_regs_commit();
            tile_regs_wait();
#if DO_PI && (PI_BF16 != PJ_BF16)
            pack_reconfig_data_format(cb_dpj_out);
#endif
            pack_tile(0, cb_dpj_out);
            tile_regs_release();
            cb_pop_front(cb_dpj_in, 1);
            cb_push_back(cb_dpj_out, 1);
        }
#endif
    }
}
