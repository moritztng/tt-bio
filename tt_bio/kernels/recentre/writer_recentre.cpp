// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// recentre writer: each unit's PT output tiles from c_16 to pages r * OW + h * PT + t, the o layout.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    constexpr uint32_t PT = get_compile_time_arg_val(0);
    constexpr auto dst_args = TensorAccessorArgs<1>();
    const auto sd = TensorAccessor(dst_args, dst_addr);
    constexpr uint32_t cb_out = 16;
    const uint32_t tile = get_tile_size(cb_out);

    // Units are numbered r * H + h and a head is PT adjacent tiles of its row, so unit u's tiles are pages u * PT + t.
    for (uint32_t u = first_unit; u < first_unit + num_units; ++u) {
        cb_wait_front(cb_out, PT);
        uint32_t rp = get_read_ptr(cb_out);
        for (uint32_t t = 0; t < PT; ++t, rp += tile) noc_async_write(rp, sd.get_noc_addr(u * PT + t), tile);
        noc_async_write_barrier();
        cb_pop_front(cb_out, PT);
    }
}
