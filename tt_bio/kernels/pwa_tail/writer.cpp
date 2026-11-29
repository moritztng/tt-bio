// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pwa_tail writer (tt_bio/pwa_tail.py): unit u = r*TT + t leaves c_16 as KM tiles, pages (r*KM + c)*TT + t of the
// [rows, KM*32, T] output.
//
// Common runtime args: out address. Per-core runtime args: first unit, unit count.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    constexpr uint32_t TT = get_compile_time_arg_val(0);
    constexpr uint32_t KM = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = 16;
    constexpr auto o_args = TensorAccessorArgs<2>();
    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
    const uint32_t tile = get_tile_size(cb_out);
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t r = u / TT, t = u % TT;
        cb_wait_front(cb_out, KM);
        uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < KM; ++c, rd += tile) {
            noc_async_write_page((r * KM + c) * TT + t, so, rd);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, KM);
    }
}
