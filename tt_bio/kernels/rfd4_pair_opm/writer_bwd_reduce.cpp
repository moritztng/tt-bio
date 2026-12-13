// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_opm backward Stage 2 writer:
// Writes finished dpi (cb_dpi_out=16) and/or dpj (cb_dpj_out=17) tiles to [B, N, C] TILE DRAM.
// Common runtime args: [dpi_addr, dpj_addr].
// Per-core runtime args: [cid, num_tiles, (tid, c_start, c_count) x num_tiles].
#ifndef DO_PI
#define DO_PI 1
#endif
#ifndef DO_PJ
#define DO_PJ 1
#endif

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();

#if DO_PI
    const auto sdpi = TensorAccessor(a0, get_common_arg_val<uint32_t>(0));
    constexpr uint32_t cb_dpi_out = 16;
#endif
#if DO_PJ
    const auto sdpj = TensorAccessor(a1, get_common_arg_val<uint32_t>(1));
    constexpr uint32_t cb_dpj_out = 17;
#endif

    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    for (uint32_t idx = 0; idx < num_tiles; ++idx) {
        const uint32_t tid = get_arg_val<uint32_t>(2 + idx * 3);
#if DO_PI
        cb_wait_front(cb_dpi_out, 1);
        noc_async_write_page(tid, sdpi, get_read_ptr(cb_dpi_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_dpi_out, 1);
#endif
#if DO_PJ
        cb_wait_front(cb_dpj_out, 1);
        noc_async_write_page(tid, sdpj, get_read_ptr(cb_dpj_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_dpj_out, 1);
#endif
    }
    noc_async_write_barrier();
}
