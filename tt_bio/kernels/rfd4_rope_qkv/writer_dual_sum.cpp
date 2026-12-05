// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Dual leading-axis reduction writer: writes reduced tiles into dq_g [1, C] and dk_g [1, C].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = 16;

    constexpr auto dq_args = TensorAccessorArgs<1>();
    constexpr auto dk_args = TensorAccessorArgs<dq_args.next_compile_time_args_offset()>();
    const auto sdq = TensorAccessor(dq_args, get_common_arg_val<uint32_t>(0));
    const auto sdk = TensorAccessor(dk_args, get_common_arg_val<uint32_t>(1));

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t u = first_tile + i;
        const bool is_k = u >= Kt;
        const uint32_t col = is_k ? (u - Kt) : u;
        cb_wait_front(cb_out, 1);
        const uint32_t rd = get_read_ptr(cb_out);
        if (!is_k) {
            noc_async_write_page(col, sdq, rd);
        } else {
            noc_async_write_page(col, sdk, rd);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
}
