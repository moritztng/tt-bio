// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// masked_residual_dual backward writer (v2):
// Writes du (cb_du=16) and, when WRITE_DX=1, dx (cb_dx=17) using matching 8/8 GDDR6 bank stagger
// and batched per-tensor writes to avoid GDDR6 row-buffer bank conflicts.
// Common args: [du_addr, (dx_addr when WRITE_DX=1)].
// Per-core args: [row0, nrows, cid].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t GRAN = get_compile_time_arg_val(1);
    constexpr uint32_t N_CHUNKS = WT / GRAN;
    constexpr auto du_args = TensorAccessorArgs<2>();
    const auto sdu = TensorAccessor(du_args, get_common_arg_val<uint32_t>(0));
#if WRITE_DX
    constexpr auto dx_args = TensorAccessorArgs<du_args.next_compile_time_args_offset()>();
    const auto sdx = TensorAccessor(dx_args, get_common_arg_val<uint32_t>(1));
    constexpr uint32_t cb_dx = 17;
    const uint32_t dxs = get_tile_size(cb_dx);
#endif

    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);
    const uint32_t cid = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_du = 16;
    const uint32_t dus = get_tile_size(cb_du);

    const uint32_t k_shift = cid % GRAN;
    const uint32_t c_shift = (N_CHUNKS > 1) ? ((cid / GRAN) % N_CHUNKS) : 0;

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t base = (row0 + r) * WT;
        uint32_t c_idx = c_shift;
        for (uint32_t ci = 0; ci < N_CHUNKS; ++ci) {
            const uint32_t c = c_idx * GRAN;
            if (++c_idx == N_CHUNKS) c_idx = 0;

            cb_wait_front(cb_du, GRAN);
            uint32_t rdu = get_read_ptr(cb_du);
            uint32_t kr = k_shift;
            for (uint32_t k = 0; k < GRAN; ++k, rdu += dus) {
                noc_async_write_page(base + c + kr, sdu, rdu);
                if (++kr == GRAN) kr = 0;
            }
#if WRITE_DX
            cb_wait_front(cb_dx, GRAN);
            uint32_t rdx = get_read_ptr(cb_dx);
            kr = k_shift;
            for (uint32_t k = 0; k < GRAN; ++k, rdx += dxs) {
                noc_async_write_page(base + c + kr, sdx, rdx);
                if (++kr == GRAN) kr = 0;
            }
#endif
            noc_async_writes_flushed();
            cb_pop_front(cb_du, GRAN);
#if WRITE_DX
            cb_pop_front(cb_dx, GRAN);
#endif
        }
    }
    noc_async_write_barrier();
}
