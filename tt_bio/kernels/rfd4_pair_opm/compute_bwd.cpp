// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_opm backward Stage 1 compute:
// Single-pass over d[b, i, j, c] = g_out[b, i, j, c] + g_lo[b, i, j, c] (exact fp32 in DEST):
//   - Optional dz[b, i, j, c] = d (when WRITE_DZ=1)
//   - dpi partial accumulator in L1 fp32 (NT * KT tiles, ping-pong cb_dpi_a/b, emitted to cb_dpi_final on last row)
//   - dpj per-row accumulator in L1 fp32 (KT tiles, ping-pong cb_dpj_a/b -> cb_dpj_red -> REDUCE_COL -> cb_dpj_out)
// Per-core runtime args: [b, row0, nrows, cid].
#ifndef HAS_GOUT
#define HAS_GOUT 1
#endif
#ifndef HAS_GLO
#define HAS_GLO 1
#endif
#ifndef WRITE_DZ
#define WRITE_DZ 1
#endif
#ifndef DZ_BF16
#define DZ_BF16 0
#endif
#ifndef DO_PI
#define DO_PI 1
#endif
#ifndef DO_PJ
#define DO_PJ 1
#endif
#ifndef OPM_ADD
#define OPM_ADD 0
#endif

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

#if WRITE_DZ && DZ_BF16
#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void popm_bwd_rne_bf16_in_place() {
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

static_assert(DST_ACCUM_MODE == 1, "rfd4_pair_opm bwd needs 32-bit DEST (fp32_dest_acc_en)");

ALWI void copy_in(uint32_t cb, uint32_t tile_idx, uint32_t dst_idx) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile_idx, dst_idx);
}

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(2);
    constexpr uint32_t GRAN = get_compile_time_arg_val(3);
    constexpr uint32_t ROW_TILES = NT * KT;

    constexpr uint32_t cb_gout = 0;
    constexpr uint32_t cb_glo = 1;
    constexpr uint32_t cb_pi = 2;
    constexpr uint32_t cb_pj = 3;

    constexpr uint32_t cb_dz = 16;
    constexpr uint32_t cb_dpi_final = 17;
    constexpr uint32_t cb_dpj_out = 18;

    constexpr uint32_t cb_dpi_a = 24;
    constexpr uint32_t cb_dpi_b = 25;
    constexpr uint32_t cb_dpj_a = 26;
    constexpr uint32_t cb_dpj_b = 27;

    const uint32_t nrows = get_arg_val<uint32_t>(2);

#if HAS_GOUT
    constexpr uint32_t init_in0 = cb_gout;
#else
    constexpr uint32_t init_in0 = cb_glo;
#endif
#if HAS_GLO
    constexpr uint32_t init_in1 = cb_glo;
#else
    constexpr uint32_t init_in1 = init_in0;
#endif
#if WRITE_DZ
    constexpr uint32_t init_out = cb_dz;
#elif DO_PI
    constexpr uint32_t init_out = cb_dpi_final;
#else
    constexpr uint32_t init_out = cb_dpj_out;
#endif

    binary_op_init_common(init_in0, init_in1, init_out);

#if DO_PJ && !OPM_ADD
    cb_wait_front(cb_pi, ROW_TILES);
#endif

    for (uint32_t r = 0; r < nrows; ++r) {
        const bool first_row = (r == 0);
        const bool last_row = (r == nrows - 1);
#if DO_PI
        const uint32_t dpi_in = (r & 1) ? cb_dpi_a : cb_dpi_b;
        const uint32_t dpi_out = last_row ? cb_dpi_final : ((r & 1) ? cb_dpi_b : cb_dpi_a);
#if !OPM_ADD
        cb_wait_front(cb_pj, KT);
#endif
        if (!first_row) {
            cb_wait_front(dpi_in, ROW_TILES);
        }
        if (!last_row) {
            cb_reserve_back(dpi_out, ROW_TILES);
        }
#endif

        for (uint32_t jt = 0; jt < NT; ++jt) {
            const bool first_jt = (jt == 0);
            const bool last_jt = (jt == NT - 1);
#if DO_PJ
            const uint32_t dpj_in = (jt & 1) ? cb_dpj_a : cb_dpj_b;
            const uint32_t dpj_out = last_jt ? cb_dpj_out : ((jt & 1) ? cb_dpj_b : cb_dpj_a);
            if (!first_jt) {
                cb_wait_front(dpj_in, KT);
            }
            cb_reserve_back(dpj_out, KT);
#endif
            for (uint32_t ct0 = 0; ct0 < KT; ct0 += GRAN) {
#if HAS_GOUT
                cb_wait_front(cb_gout, GRAN);
#endif
#if HAS_GLO
                cb_wait_front(cb_glo, GRAN);
#endif
#if WRITE_DZ
                cb_reserve_back(cb_dz, GRAN);
#endif
#if DO_PI
                if (last_row) {
                    cb_reserve_back(cb_dpi_final, GRAN);
                }
#endif

                for (uint32_t k = 0; k < GRAN; ++k) {
                    const uint32_t ct = ct0 + k;
                    const uint32_t t = jt * KT + ct;

                    tile_regs_acquire();
                    // Slot 0 = exact fp32 d = g_out + g_lo
#if HAS_GOUT && HAS_GLO
                    copy_in(cb_gout, k, 0);
                    copy_in(cb_glo, k, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
#elif HAS_GOUT
                    copy_in(cb_gout, k, 0);
#else
                    copy_in(cb_glo, k, 0);
#endif

#if DO_PI
                    uint32_t slot_pi = 2;
#if !OPM_ADD
                    copy_in(cb_pj, ct, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 2);
                    if (!first_row) {
                        copy_in(dpi_in, t, 1);
                        add_binary_tile_init();
                        add_binary_tile(1, 2, 2);
                    }
#else
                    if (!first_row) {
                        copy_in(dpi_in, t, 1);
                        add_binary_tile_init();
                        add_binary_tile(1, 0, 2);
                    } else {
                        slot_pi = 0;
                    }
#endif
#endif

#if DO_PJ
                    uint32_t slot_pj = 3;
#if !OPM_ADD
                    copy_in(cb_pi, t, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 3);
                    if (!first_jt) {
                        copy_in(dpj_in, ct, 1);
                        add_binary_tile_init();
                        add_binary_tile(1, 3, 3);
                    }
#else
                    if (!first_jt) {
                        copy_in(dpj_in, ct, 1);
                        add_binary_tile_init();
                        add_binary_tile(1, 0, 3);
                    } else if (last_jt) {
                        // NT == 1 with OPM_ADD: materialize d into slot 3 so in-place sfpu_reduce
                        // does not clobber slot 0 (still needed by cb_dz / dpi_out).
#if HAS_GOUT && HAS_GLO
                        copy_in(cb_gout, k, 3);
                        copy_in(cb_glo, k, 1);
                        add_binary_tile_init();
                        add_binary_tile(3, 1, 3);
#elif HAS_GOUT
                        copy_in(cb_gout, k, 3);
#else
                        copy_in(cb_glo, k, 3);
#endif
                    } else {
                        slot_pj = 0;
                    }
#endif
                    if (last_jt) {
                        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
                        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(slot_pj);
                    }
#endif

#if WRITE_DZ && DZ_BF16
                    static_assert(!OPM_ADD, "WRITE_DZ with DZ_BF16 only applies to hadamard mode");
                    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
                    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                        ckernel::sfpu::popm_bwd_rne_bf16_in_place<false>, 0,
                        static_cast<int>(VectorMode::RC))));
#endif

                    tile_regs_commit();
                    tile_regs_wait();
#if WRITE_DZ
                    pack_reconfig_data_format(cb_dz);
                    pack_tile(0, cb_dz);
#endif
#if DO_PI
                    pack_reconfig_data_format(dpi_out);
                    pack_tile(slot_pi, dpi_out);
#endif
#if DO_PJ
                    pack_reconfig_data_format(dpj_out);
                    pack_tile(slot_pj, dpj_out);
#endif
                    tile_regs_release();
                }

#if HAS_GOUT
                cb_pop_front(cb_gout, GRAN);
#endif
#if HAS_GLO
                cb_pop_front(cb_glo, GRAN);
#endif
#if WRITE_DZ
                cb_push_back(cb_dz, GRAN);
#endif
#if DO_PI
                if (last_row) {
                    cb_push_back(cb_dpi_final, GRAN);
                }
#endif
            }

#if DO_PJ
            if (!first_jt) {
                cb_pop_front(dpj_in, KT);
            }
            cb_push_back(dpj_out, KT);
#endif
        }

#if DO_PI
        if (!first_row) {
            cb_pop_front(dpi_in, ROW_TILES);
        }
        if (!last_row) {
            cb_push_back(dpi_out, ROW_TILES);
        }
#if !OPM_ADD
        cb_pop_front(cb_pj, KT);
#endif
#endif
    }

#if DO_PJ && !OPM_ADD
    cb_pop_front(cb_pi, ROW_TILES);
#endif
}
