// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Unpack db [K, 4H + Cz] (fp32/bf16) -> (dp_in [K, 2H], dg_in [K, 2H], dg_out [K, Cz]) reader.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_id = 0;
    constexpr uint32_t GRAN = 4;
    constexpr auto s_args = TensorAccessorArgs<0>();
    const auto ss = TensorAccessor(s_args, src_addr);
    const uint32_t tile_bytes = get_tile_size(cb_id);

    uint32_t t = first_tile;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_reserve_back(cb_id, n);
        uint32_t dst = get_write_ptr(cb_id);
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_read_page(t, ss, dst);
            dst += tile_bytes;
            ++t;
        }
        noc_async_read_barrier();
        cb_push_back(cb_id, n);
    }
}
