// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// TriangleMultiplication fused output-gate writer: writes out [B, N, N, C] contiguously.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_out = 16;
    constexpr uint32_t GRAN = 4;

    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);

    uint32_t t = first_tile;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_out, n);
        uint32_t lout = get_read_ptr(cb_out);
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_write_page(t + k, out, lout);
            lout += tile_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, n);
        t += n;
    }
    noc_async_write_barrier();
}
