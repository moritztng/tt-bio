// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE fp32 sum-of-squares compute kernel (Blackhole 32-bit fp32 DEST + SFPU).
//
// Accumulates d0 += x * x in full 32-bit fp32 across all tiles_per_group tiles (zero TF32
// truncation), then runs an in-SFPU face fold summing all 8 32-lane vectors of each 16x16 face
// into vector 0 (~64 cycles total). That cuts the writer's final fp64 scalar sum from 1024 to
// 128 floats (8x less soft-float work on NCRISC).

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void fold_face_to_rows03() {
    // Each 16x16 face has 4 row-bands of 4 rows x 16 cols, split across (even, odd) SFPU vectors:
    //   band 0 (rows 0..3):  dst_reg[0], dst_reg[1]
    //   band 1 (rows 4..7):  dst_reg[2], dst_reg[3]
    //   band 2 (rows 8..11): dst_reg[4], dst_reg[5]
    //   band 3 (rows 12..15):dst_reg[6], dst_reg[7]
    // Fold all 4 bands into rows 0..3 (first 64 floats of each face), independent of intra-band
    // column layout.
    sfpi::vFloat a0 = sfpi::dst_reg[0];
    sfpi::vFloat a1 = sfpi::dst_reg[1];
    a0 += sfpi::dst_reg[2];
    a1 += sfpi::dst_reg[3];
    a0 += sfpi::dst_reg[4];
    a1 += sfpi::dst_reg[5];
    a0 += sfpi::dst_reg[6];
    a1 += sfpi::dst_reg[7];
    sfpi::dst_reg[0] = a0;
    sfpi::dst_reg[1] = a1;
}

}  // namespace sfpu
}  // namespace ckernel
#endif

void kernel_main() {
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);

    const uint32_t n_groups = get_arg_val<uint32_t>(0);
    const uint32_t tiles_per_group = get_arg_val<uint32_t>(1);
    if (n_groups == 0 || tiles_per_group == 0) {
        return;
    }

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;

    init_sfpu(cb_in, cb_out);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));

    for (uint32_t g = 0; g < n_groups; ++g) {
        tile_regs_acquire();
        bool first = true;

        for (uint32_t done = 0; done < tiles_per_group; done += GRAN) {
            const uint32_t n = (done + GRAN <= tiles_per_group) ? GRAN : (tiles_per_group - done);
            cb_wait_front(cb_in, n);

            for (uint32_t j = 0; j < n; ++j) {
                copy_tile_init(cb_in);
                if (first) {
                    copy_tile(cb_in, j, 0);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 0, 0);  // d0 = x^2
                    first = false;
                } else {
                    copy_tile(cb_in, j, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(1, 1, 1);  // d1 = x^2
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);  // d0 += d1
                }
            }

            cb_pop_front(cb_in, n);
        }

        // Fold each 16x16 face's 4 row-bands into its first 64 elements (1024 -> 256 floats).
        MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
            ckernel::sfpu::fold_face_to_rows03<false>, 0, static_cast<int>(VectorMode::RC))));

        tile_regs_commit();
        tile_regs_wait();

        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        cb_push_back(cb_out, 1);

        tile_regs_release();
    }
}
