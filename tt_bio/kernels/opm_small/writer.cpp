// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// opm_small writer (tt_bio/opm_small.py): streams KT output tiles per (i, jt) unit to z_out on NOC 1.
// Safe for in-place z_out == z_in because each core owns disjoint units and reads z_in before compute writes cb_out.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    const uint32_t rot = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t TB = 2048;

    if (nu == 0) {
        return;
    }
    const auto oz = TensorAccessor(out_args, out_addr);
    for (uint32_t k = 0; k < nu; ++k) {
        const uint32_t kr = k + rot;
        const uint32_t u = u0 + (kr >= nu ? kr - nu : kr);
        const uint32_t page_base = u * KT;
        cb_wait_front(cb_out, KT);
        uint32_t src = get_read_ptr(cb_out);
        for (uint32_t kt = 0; kt < KT; ++kt, src += TB) {
            noc_async_write_page(page_base + kt, oz, src);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, KT);
    }
    noc_async_write_barrier();
}
