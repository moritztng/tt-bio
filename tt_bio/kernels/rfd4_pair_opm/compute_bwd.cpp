// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_opm backward Stage 1 compute:
// Single-pass over d[b, i, j, c] = g_out[b, i, j, c] + g_lo[b, i, j, c] (exact fp32 in DEST):
//   - Optional dz[b, i, j, c] = d (when WRITE_DZ=1)
//   - dpi partial accumulator in single-FIFO L1 fp32 ring (cb_dpi, ROW_TILES + GRAN tiles)
//   - dpj per-row accumulator in single-FIFO L1 fp32 ring (cb_dpj, KT + GRAN tiles -> sfpu_reduce)
// Groups bf16 unpacks and fp32 unpacks to minimize UNPACK/PACK format reconfigs per tile.
// Per-core runtime args: [b, row0, nrows, cid, jt_shift, ct_shift].
#ifndef HAS_GOUT
#define HAS_GOUT 1
#endif
#ifndef HAS_GLO
#define HAS_GLO 1
#endif
#ifndef GOUT_F32
#define GOUT_F32 1
#endif
#ifndef GLO_F32
#define GLO_F32 0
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

ALWI void ensure_srca_fmt(uint32_t cb, bool want_f32, int32_t& cur_f32) {
    const int32_t w = want_f32 ? 1 : 0;
    if (cur_f32 != w) {
        reconfig_data_format_srca(cb);
        cur_f32 = w;
    }
}

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t GRAN = get_compile_time_arg_val(3);
    constexpr uint32_t ROW_TILES = NT * KT;

    constexpr uint32_t cb_gout = 0;
    constexpr uint32_t cb_glo = 1;
    constexpr uint32_t cb_pi = 2;
    constexpr uint32_t cb_pj = 3;

    constexpr uint32_t cb_dz = 16;
    constexpr uint32_t cb_dpi_final = 17;
    constexpr uint32_t cb_dpj_out = 18;

    constexpr uint32_t cb_dpi = 24;
    constexpr uint32_t cb_dpj = 26;

    const uint32_t nrows = get_arg_val<uint32_t>(2);
    const uint32_t jt_shift = get_arg_val<uint32_t>(4);
    const uint32_t ct_shift = get_arg_val<uint32_t>(5);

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
#if WRITE_DZ && !DZ_BF16
    constexpr uint32_t init_out = cb_dz;
#elif DO_PI
    constexpr uint32_t init_out = cb_dpi_final;
#elif DO_PJ
    constexpr uint32_t init_out = cb_dpj_out;
#else
    constexpr uint32_t init_out = cb_dz;
#endif

    binary_op_init_common(init_in0, init_in1, init_out);
    // When !(WRITE_DZ && DZ_BF16), ALL output CBs are fp32 so pack format never changes.
    pack_reconfig_data_format(init_out);

    int32_t cur_f32 = -1;

#if DO_PJ && !OPM_ADD
    cb_wait_front(cb_pi, ROW_TILES);
#endif

    for (uint32_t r = 0; r < nrows; ++r) {
        const bool first_row = (r == 0);
        const bool last_row = (r == nrows - 1);
#if DO_PI
        const uint32_t dpi_out = last_row ? cb_dpi_final : cb_dpi;
#if !OPM_ADD
        cb_wait_front(cb_pj, KT);
#endif
#endif

        uint32_t jt = jt_shift;
        for (uint32_t jt_step = 0; jt_step < NT; ++jt_step) {
            const bool first_jt = (jt_step == 0);
            const bool last_jt = (jt_step == NT - 1);
#if DO_PJ
            const uint32_t dpj_out = last_jt ? cb_dpj_out : cb_dpj;
#endif
            const uint32_t jt_base = jt * KT;
            uint32_t ct = ct_shift;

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
                if (!first_row) {
                    cb_wait_front(cb_dpi, GRAN);
                }
                cb_reserve_back(dpi_out, GRAN);
#endif
#if DO_PJ
                if (!first_jt) {
                    cb_wait_front(cb_dpj, GRAN);
                }
                cb_reserve_back(dpj_out, GRAN);
#endif

                for (uint32_t k = 0; k < GRAN; ++k) {
                    const uint32_t cur_ct = ct;
                    const uint32_t t = jt_base + cur_ct;
                    if (++ct == KT) {
                        ct = 0;
                    }

                    tile_regs_acquire();

                    // Step 1: Slot 0 = exact fp32 d = g_out + g_lo
#if HAS_GOUT && HAS_GLO
                    ensure_srca_fmt(cb_gout, GOUT_F32 != 0, cur_f32);
                    copy_tile_to_dst_init_short(cb_gout);
                    copy_tile(cb_gout, k, 0);
                    ensure_srca_fmt(cb_glo, GLO_F32 != 0, cur_f32);
                    copy_tile_to_dst_init_short(cb_glo);
                    copy_tile(cb_glo, k, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
#elif HAS_GOUT
                    ensure_srca_fmt(cb_gout, GOUT_F32 != 0, cur_f32);
                    copy_tile_to_dst_init_short(cb_gout);
                    copy_tile(cb_gout, k, 0);
#else
                    ensure_srca_fmt(cb_glo, GLO_F32 != 0, cur_f32);
                    copy_tile_to_dst_init_short(cb_glo);
                    copy_tile(cb_glo, k, 0);
#endif

#if !OPM_ADD
                    // Step 2 (hadamard): batch bf16 unpacks (cb_pj, cb_pi) under ONE format + init!
#if DO_PI && DO_PJ
                    ensure_srca_fmt(cb_pj, false, cur_f32);
                    copy_tile_to_dst_init_short(cb_pj);
                    copy_tile(cb_pj, cur_ct, 1);
                    copy_tile(cb_pi, t, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 1);  // DST[1] = d * pj
                    mul_binary_tile(0, 2, 2);  // DST[2] = d * pi
                    const uint32_t slot_pi = 1;
                    const uint32_t slot_pj = 2;
                    if (!first_row || !first_jt) {
                        ensure_srca_fmt(cb_dpi, true, cur_f32);
                        if (!first_row) {
                            copy_tile_to_dst_init_short(cb_dpi);
                            copy_tile(cb_dpi, k, 3);
                            add_binary_tile_init();
                            add_binary_tile(1, 3, 1);
                        }
                        if (!first_jt) {
                            copy_tile_to_dst_init_short(cb_dpj);
                            copy_tile(cb_dpj, k, 3);
                            add_binary_tile_init();
                            add_binary_tile(2, 3, 2);
                        }
                    }
#elif DO_PI
                    ensure_srca_fmt(cb_pj, false, cur_f32);
                    copy_tile_to_dst_init_short(cb_pj);
                    copy_tile(cb_pj, cur_ct, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 1);
                    const uint32_t slot_pi = 1;
                    if (!first_row) {
                        ensure_srca_fmt(cb_dpi, true, cur_f32);
                        copy_tile_to_dst_init_short(cb_dpi);
                        copy_tile(cb_dpi, k, 2);
                        add_binary_tile_init();
                        add_binary_tile(1, 2, 1);
                    }
#elif DO_PJ
                    ensure_srca_fmt(cb_pi, false, cur_f32);
                    copy_tile_to_dst_init_short(cb_pi);
                    copy_tile(cb_pi, t, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 2, 2);
                    const uint32_t slot_pj = 2;
                    if (!first_jt) {
                        ensure_srca_fmt(cb_dpj, true, cur_f32);
                        copy_tile_to_dst_init_short(cb_dpj);
                        copy_tile(cb_dpj, k, 3);
                        add_binary_tile_init();
                        add_binary_tile(2, 3, 2);
                    }
#endif
#else
                    // Step 2 (add mode): pure fp32 accumulators
#if DO_PI
                    uint32_t slot_pi = 0;
                    if (!first_row) {
                        ensure_srca_fmt(cb_dpi, true, cur_f32);
                        copy_tile_to_dst_init_short(cb_dpi);
                        copy_tile(cb_dpi, k, 1);
                        add_binary_tile_init();
                        add_binary_tile(1, 0, 1);
                        slot_pi = 1;
                    }
#endif
#if DO_PJ
                    uint32_t slot_pj = 0;
                    if (!first_jt) {
                        ensure_srca_fmt(cb_dpj, true, cur_f32);
                        copy_tile_to_dst_init_short(cb_dpj);
                        copy_tile(cb_dpj, k, 2);
                        add_binary_tile_init();
                        add_binary_tile(2, 0, 2);
                        slot_pj = 2;
                    } else if (last_jt) {
                        // NT == 1 with OPM_ADD: materialize d into slot 2 so in-place sfpu_reduce
                        // does not clobber slot 0 (still needed by cb_dz / dpi_out).
#if HAS_GOUT && HAS_GLO
                        ensure_srca_fmt(cb_gout, GOUT_F32 != 0, cur_f32);
                        copy_tile_to_dst_init_short(cb_gout);
                        copy_tile(cb_gout, k, 2);
                        ensure_srca_fmt(cb_glo, GLO_F32 != 0, cur_f32);
                        copy_tile_to_dst_init_short(cb_glo);
                        copy_tile(cb_glo, k, 3);
                        add_binary_tile_init();
                        add_binary_tile(2, 3, 2);
#elif HAS_GOUT
                        ensure_srca_fmt(cb_gout, GOUT_F32 != 0, cur_f32);
                        copy_tile_to_dst_init_short(cb_gout);
                        copy_tile(cb_gout, k, 2);
#else
                        ensure_srca_fmt(cb_glo, GLO_F32 != 0, cur_f32);
                        copy_tile_to_dst_init_short(cb_glo);
                        copy_tile(cb_glo, k, 2);
#endif
                        slot_pj = 2;
                    }
#endif
#endif

#if DO_PJ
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
#if WRITE_DZ && DZ_BF16
                    pack_reconfig_data_format(cb_dz);
                    pack_tile(0, cb_dz);
#if DO_PI || DO_PJ
                    pack_reconfig_data_format(init_out);
#endif
#elif WRITE_DZ
                    pack_tile(0, cb_dz);
#endif
#if DO_PI
                    pack_tile(slot_pi, dpi_out);
#endif
#if DO_PJ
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
                if (!first_row) {
                    cb_pop_front(cb_dpi, GRAN);
                }
                cb_push_back(dpi_out, GRAN);
#endif
#if DO_PJ
                if (!first_jt) {
                    cb_pop_front(cb_dpj, GRAN);
                }
                cb_push_back(dpj_out, GRAN);
#endif
            }

            if (++jt == NT) {
                jt = 0;
            }
        }

#if DO_PI && !OPM_ADD
        cb_pop_front(cb_pj, KT);
#endif
    }

#if DO_PJ && !OPM_ADD
    cb_pop_front(cb_pi, ROW_TILES);
#endif
}
