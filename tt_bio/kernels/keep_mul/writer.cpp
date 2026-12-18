// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// keep_mul writer: drains c_16 in the reader's order, pair tile q of rows g, g + W, ... for each unit (g, q).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t num = get_arg_val<uint32_t>(1);
    constexpr uint32_t TP = get_compile_time_arg_val(0);
    constexpr uint32_t W = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(3);
    constexpr auto dst_args = TensorAccessorArgs<4>();
    const auto d = TensorAccessor(dst_args, dst_addr);
    constexpr uint32_t cb_out = 16;

    for (uint32_t u = first; u < first + num; ++u) {
        const uint32_t g = u / TP, q = u - (u / TP) * TP;
        for (uint32_t r = g; r < N; r += W) {
            cb_wait_front(cb_out, 1);
            noc_async_write_page(r * TP + q, d, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    noc_async_write_barrier();
}
