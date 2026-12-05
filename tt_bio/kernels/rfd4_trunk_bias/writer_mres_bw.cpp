// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// masked_residual_dual backward writer:
// Writes sequential pages of du (cb_du=16) and, when WRITE_DX=1, dx (cb_dx=17).
// Common args: [du_addr, (dx_addr when WRITE_DX=1)].
// Per-core args: [row0, nrows].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t GRAN = get_compile_time_arg_val(1);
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

    constexpr uint32_t cb_du = 16;
    const uint32_t dus = get_tile_size(cb_du);

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t base = (row0 + r) * WT;
        for (uint32_t c = 0; c < WT; c += GRAN) {
            cb_wait_front(cb_du, GRAN);
            uint32_t rdu = get_read_ptr(cb_du);
#if WRITE_DX
            cb_wait_front(cb_dx, GRAN);
            uint32_t rdx = get_read_ptr(cb_dx);
#endif
            for (uint32_t k = 0; k < GRAN; ++k, rdu += dus) {
                const uint32_t p = base + c + k;
                noc_async_write_page(p, sdu, rdu);
#if WRITE_DX
                noc_async_write_page(p, sdx, rdx);
                rdx += dxs;
#endif
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_du, GRAN);
#if WRITE_DX
            cb_pop_front(cb_dx, GRAN);
#endif
        }
    }
    noc_async_write_barrier();
}
