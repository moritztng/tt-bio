// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Post-SDPA Head-Merge (+ optional typecast + optional sigmoid-gate) forward writer (v2).
// Uses noc_async_writes_flushed() inside the loop + single noc_async_write_barrier() at exit.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = 16;

    constexpr auto out_args = TensorAccessorArgs<1>();
    const auto sout = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0));
    const uint32_t to = get_tile_size(cb_out);

    uint32_t p = first_tile;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_out, n);
        uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < n; ++j, ++p, rd += to) {
            noc_async_write_page(p, sout, rd);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, n);
    }
    noc_async_write_barrier();
}
