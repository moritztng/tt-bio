// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_recycle writer: the KT output tiles of each unit to the pages the reader took z's from.
// Common runtime arg: the output address. Per-core runtime args: first unit, unit count.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr auto o_args = TensorAccessorArgs<1>();
    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nunits = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_out = 16;
    const uint32_t ts = get_tile_size(cb_out);
    for (uint32_t u = u0; u < u0 + nunits; ++u) {
        cb_wait_front(cb_out, KT);
        uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < KT; ++c, rd += ts) {
            noc_async_write_page(u * KT + c, so, rd);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, KT);
    }
    noc_async_write_barrier();
}
