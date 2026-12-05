// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE-754 fp32 dim-1 sum of [K, M, N] -> [K, 1, N] TILE_LAYOUT writer
// (tt_bio/rfd4/nontrunk_fused.py):
//   Zeroes rows 1..31 of each output tile (clean TILE_LAYOUT [K, 1, N] hygiene) and writes to DRAM.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_out = get_arg_val<uint32_t>(0);
    const uint32_t num_out = get_arg_val<uint32_t>(1);

    if (num_out == 0) {
        return;
    }

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr auto dst_args = TensorAccessorArgs<0>();
    const auto sdst = TensorAccessor(dst_args, dst_addr);

    for (uint32_t t = 0; t < num_out; ++t) {
        cb_wait_front(cb_out, 1);
        const uint32_t rd = get_read_ptr(cb_out);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rd);
        for (uint32_t i = 16; i < 256; ++i) p[i] = 0;
        for (uint32_t i = 272; i < 1024; ++i) p[i] = 0;
        noc_async_write_page(first_out + t, sdst, rd);
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
