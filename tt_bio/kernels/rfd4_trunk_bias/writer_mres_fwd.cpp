// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// masked_residual_dual forward writer:
// Writes sequential pages of y (cb_y=16) and, when DUAL_OUT=1, lo (cb_lo=17).
// Common args: [y_addr, (lo_addr when DUAL_OUT=1)].
// Per-core args: [row0, nrows].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t GRAN = get_compile_time_arg_val(1);
    constexpr auto y_args = TensorAccessorArgs<2>();
    const auto sy = TensorAccessor(y_args, get_common_arg_val<uint32_t>(0));
#if DUAL_OUT
    constexpr auto l_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    const auto sl = TensorAccessor(l_args, get_common_arg_val<uint32_t>(1));
    constexpr uint32_t cb_lo = 17;
    const uint32_t ls = get_tile_size(cb_lo);
#endif

    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_y = 16;
    const uint32_t ys = get_tile_size(cb_y);

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t base = (row0 + r) * WT;
        for (uint32_t c = 0; c < WT; c += GRAN) {
            cb_wait_front(cb_y, GRAN);
            uint32_t ry = get_read_ptr(cb_y);
#if DUAL_OUT
            cb_wait_front(cb_lo, GRAN);
            uint32_t rl = get_read_ptr(cb_lo);
#endif
            for (uint32_t k = 0; k < GRAN; ++k, ry += ys) {
                const uint32_t p = base + c + k;
                noc_async_write_page(p, sy, ry);
#if DUAL_OUT
                noc_async_write_page(p, sl, rl);
                rl += ls;
#endif
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_y, GRAN);
#if DUAL_OUT
            cb_pop_front(cb_lo, GRAN);
#endif
        }
    }
    noc_async_write_barrier();
}
