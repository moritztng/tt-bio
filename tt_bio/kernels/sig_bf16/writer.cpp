// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sig_bf16 writer: drains c_16 to this core's contiguous page range of the output.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr auto dst_args = TensorAccessorArgs<1>();
    const auto d = TensorAccessor(dst_args, dst_addr);
    constexpr uint32_t cb_out = 16;
    const uint32_t tile = get_tile_size(cb_out);

    uint32_t page = first;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_out, n);
        uint32_t rp = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < n; ++j) {
            noc_async_write_page(page + j, d, rp);
            rp += tile;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, n);
        page += n;
    }
    noc_async_write_barrier();
}
