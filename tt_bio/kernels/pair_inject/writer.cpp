// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused parcae pair injection writer: reads zt of block b+1 into c_7 while writing c_2 of block b in place to zt.

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t Mb = get_compile_time_arg_val(1);
    constexpr auto z_args = TensorAccessorArgs<2>();
    const auto sz = TensorAccessor(z_args, get_common_arg_val<uint32_t>(0));

    const uint32_t m0 = get_arg_val<uint32_t>(0);
    const uint32_t nblocks = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_out = tt::CBIndex::c_2;
    constexpr uint32_t cb_z = tt::CBIndex::c_7;
    constexpr uint32_t MN = Mb * Nt;
    const uint32_t tb = get_tile_size(cb_out);

    auto read_z = [&](uint32_t m) {
        cb_reserve_back(cb_z, MN);
        uint32_t w = get_write_ptr(cb_z);
        const uint32_t p0 = m * Nt;
        for (uint32_t t = 0; t < MN; ++t, w += tb) noc_async_read_page(p0 + t, sz, w);
    };

    if (nblocks) {
        read_z(m0);
        noc_async_read_barrier();
        cb_push_back(cb_z, MN);
    }
    for (uint32_t b = 0; b < nblocks; ++b) {
        const uint32_t m = m0 + b * Mb;
        const bool more = b + 1 < nblocks;
        if (more) read_z(m + Mb);
        cb_wait_front(cb_out, MN);
        uint32_t r = get_read_ptr(cb_out);
        const uint32_t p0 = m * Nt;
        for (uint32_t t = 0; t < MN; ++t, r += tb) noc_async_write_page(p0 + t, sz, r);
        if (more) {
            noc_async_read_barrier();
            cb_push_back(cb_z, MN);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, MN);
    }
    noc_async_write_barrier();
}
