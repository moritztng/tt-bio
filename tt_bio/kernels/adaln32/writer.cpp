// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// adaln32 writer: each of this core's row tiles' KT output tiles from c_16 to pages r * KT + t.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr auto o_args = TensorAccessorArgs<1>();
    const auto o = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
    const uint32_t r0 = get_arg_val<uint32_t>(0), nr = get_arg_val<uint32_t>(1);
    constexpr uint32_t out_cb = 16;
    for (uint32_t r = r0; r < r0 + nr; ++r)
        for (uint32_t t = 0; t < KT; ++t) {
            cb_wait_front(out_cb, 1);
            noc_async_write_page(r * KT + t, o, get_read_ptr(out_cb));
            noc_async_writes_flushed();
            cb_pop_front(out_cb, 1);
        }
    noc_async_write_barrier();
}
