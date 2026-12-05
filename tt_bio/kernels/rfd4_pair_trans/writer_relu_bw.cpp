// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused ReLU backward writer (tt_bio/rfd4/pair_trans_fused.py):
// Writes GRAN tiles of dh to DRAM with flushed pipelining.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    constexpr auto out_args = TensorAccessorArgs<1>();
    const auto sout = TensorAccessor(out_args, out_addr);
    const uint32_t tb = get_tile_size(cb_out);

    uint32_t t = first_tile;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_out, n);
        uint32_t rp = get_read_ptr(cb_out);
        for (uint32_t k = 0; k < n; ++k, rp += tb) {
            noc_async_write_page(t + k, sout, rp);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, n);
        t += n;
    }
    noc_async_write_barrier();
}
