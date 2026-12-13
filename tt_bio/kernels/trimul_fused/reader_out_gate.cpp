// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// TriangleMultiplication fused output-gate reader (dual-NOC split):
// NOC0 reads p_out [B, N, N, C] contiguously into cb_p (c_0) while NOC1 (writer)
// full-duplex prefetches g_out from xw [B, N, N, Cw] into cb_g (c_1) and writes out.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t p_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_p = 0;
    constexpr uint32_t GRAN = 8;

    constexpr auto p_args = TensorAccessorArgs<0>();
    const auto p = TensorAccessor(p_args, p_addr);
    const uint32_t tile_bytes = get_tile_size(cb_p);

    uint32_t t = first_tile;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_reserve_back(cb_p, n);
        uint32_t lp = get_write_ptr(cb_p);
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_read_page(t, p, lp);
            lp += tile_bytes;
            ++t;
        }
        noc_async_read_barrier();
        cb_push_back(cb_p, n);
    }
}
