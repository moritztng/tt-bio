// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// masked_residual_dual forward writer (v2):
// Writes y (cb_y=16) and, when DUAL_OUT=1, lo (cb_lo=17) using matching 8/8 GDDR6 bank stagger
// and batched per-tensor writes (all y then all lo) to avoid GDDR6 row-buffer bank conflicts.
// Common args: [y_addr, (lo_addr when DUAL_OUT=1)].
// Per-core args: [row0, nrows, cid].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t GRAN = get_compile_time_arg_val(1);
    constexpr uint32_t N_CHUNKS = WT / GRAN;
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
    const uint32_t cid = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_y = 16;
    const uint32_t ys = get_tile_size(cb_y);

    const uint32_t k_shift = cid % GRAN;
    const uint32_t c_shift = (N_CHUNKS > 1) ? ((cid / GRAN) % N_CHUNKS) : 0;

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t base = (row0 + r) * WT;
        uint32_t c_idx = c_shift;
        for (uint32_t ci = 0; ci < N_CHUNKS; ++ci) {
            const uint32_t c = c_idx * GRAN;
            if (++c_idx == N_CHUNKS) c_idx = 0;

            cb_wait_front(cb_y, GRAN);
            uint32_t ry = get_read_ptr(cb_y);
            uint32_t kr = k_shift;
            for (uint32_t k = 0; k < GRAN; ++k, ry += ys) {
                noc_async_write_page(base + c + kr, sy, ry);
                if (++kr == GRAN) kr = 0;
            }
#if DUAL_OUT
            cb_wait_front(cb_lo, GRAN);
            uint32_t rl = get_read_ptr(cb_lo);
            kr = k_shift;
            for (uint32_t k = 0; k < GRAN; ++k, rl += ls) {
                noc_async_write_page(base + c + kr, sl, rl);
                if (++kr == GRAN) kr = 0;
            }
#endif
            noc_async_writes_flushed();
            cb_pop_front(cb_y, GRAN);
#if DUAL_OUT
            cb_pop_front(cb_lo, GRAN);
#endif
        }
    }
    noc_async_write_barrier();
}
