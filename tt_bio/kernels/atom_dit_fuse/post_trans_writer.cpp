// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();

    const auto oout = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0));
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t TB = 2048;

    for (uint32_t r = r0; r < r0 + nr; ++r) {
        cb_wait_front(cb_out, KT);
        uint32_t p = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < KT; ++c, p += TB) {
            noc_async_write_page(r * KT + c, oout, p);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, KT);
    }
    noc_async_write_barrier();
}
