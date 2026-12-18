// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sig_bf16 reader: this core's contiguous page range of the input into c_0, GRAN pages a block.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr auto src_args = TensorAccessorArgs<1>();
    const auto s = TensorAccessor(src_args, src_addr);
    constexpr uint32_t cb_in = 0;
    const uint32_t tile = get_tile_size(cb_in);

    uint32_t page = first;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_reserve_back(cb_in, n);
        uint32_t wp = get_write_ptr(cb_in);
        for (uint32_t j = 0; j < n; ++j) {
            noc_async_read_page(page + j, s, wp);
            wp += tile;
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, n);
        page += n;
    }
}
