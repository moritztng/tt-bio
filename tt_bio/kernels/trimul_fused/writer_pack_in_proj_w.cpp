// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Pack (p_in, g_in, g_out) -> w_cat writer: streams c_0 contiguously to w_cat.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_id = 0;
    constexpr uint32_t GRAN = 4;
    constexpr auto d_args = TensorAccessorArgs<0>();
    const auto sd = TensorAccessor(d_args, dst_addr);
    const uint32_t tile_bytes = get_tile_size(cb_id);

    uint32_t t = first_tile;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_id, n);
        uint32_t src = get_read_ptr(cb_id);
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_write_page(t, sd, src);
            src += tile_bytes;
            ++t;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_id, n);
    }
    noc_async_write_barrier();
}
