// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Bit-exact IEEE-754 float32 2-D / batched 3-D TILE transpose writer
// (tt_bio/rfd4/nontrunk_fused.py).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr auto dst_args = TensorAccessorArgs<0>();
    const auto sdst = TensorAccessor(dst_args, dst_addr);

    for (uint32_t k = 0; k < num_tiles; ++k) {
        cb_wait_front(cb_out, 1);
        noc_async_write_page(first_tile + k, sdst, get_read_ptr(cb_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
